"""V2 ACLGraph lifecycle. All graph owners must be quiesced by the caller."""

from collections import Counter
from datetime import timedelta
from contextlib import contextmanager
import gc
import inspect
from time import perf_counter_ns

from .graph_runtime import GraphInventory, lifecycle


def _recapture_group(parallel, tp, world, dist):
    """Determine the group before a write, without entering a collective.

    Independent DP cores report DP=1 inside each process. A shared DP/EP
    model reports its complete world. In both cases all members of that
    model's actual communications group must enter each recording fence.
    """
    size = getattr(parallel, "tensor_parallel_size", tp.world_size)
    if size != tp.world_size:
        raise ValueError("unexpected tensor parallel group")
    width = (size * getattr(parallel, "prefill_context_parallel_size", 1)
             * getattr(parallel, "pipeline_parallel_size", 1)
             * getattr(parallel, "data_parallel_size", 1))
    group = world() if width != size else tp
    if group.world_size != width:
        raise ValueError("graph rendezvous does not include the complete model group")
    if width > 1:
        cpu = getattr(group, "cpu_group", None)
        if cpu is None or dist.get_backend(cpu) != "gloo" or dist.get_world_size(cpu) != width:
            raise ValueError("multi-rank recapture needs a complete Gloo CPU group")
    return group


def _retire_graphs(old, *, compact):
    """The postcondition is release of every old program before pool renewal.

    Generational collection suffices for an already empty weakref set. Full
    collection is still mandatory on a live reference, at maintenance intervals
    and for managers outside the single-owner full graph protocol.
    """
    start = perf_counter_ns()
    pending = sum(ref() is not None for ref in old)
    full = bool(pending or not old or not compact)
    if full:
        gc.collect()
    else:
        gc.collect(0)
    if any(ref() is not None for ref in old):
        raise RuntimeError("retired full graph still referenced")
    return {"graph_gc": perf_counter_ns()-start, "graphs_pending": pending, "full_gc": full}


class Graphs:
    _light_retire = False

    def __init__(self, runner, worker=None):
        self.runner = runner
        self.worker = worker
        self.inventory = GraphInventory(runner)
        self.manager = m = self.inventory.owners.get("target")
        self.rebuilds = self.destroyed = 0
        self._rebuilding = False
        self._retiring = {}
        self.replays = Counter()
        self.program_replays = Counter()
        self.members = {}
        self.breakable = self.inventory.wrappers.get("target")
        # The framework owns the capture inputs. Keeping live descriptors here
        # could pin non-comparing fields (e.g. auxiliary execution handles).
        self.plan = frozenset(self.inventory.descriptors)
        if m is not None and m.needs_capture() and "target" not in self.inventory.active():
            raise ValueError("incomplete capture at admission")

    def snapshot(self):
        inventory = self.inventory
        programs = {}
        rows = inventory.scan(programs)
        modes = {r["kind"] for r in rows.values()}
        kind = "mixed" if len(modes) > 1 else next(iter(modes), "eager")
        return {"shapes": sorted({r["num_tokens"] for r in rows.values()}),
                "kind": kind, "descriptors": inventory.descriptors,
                "owners": sorted(inventory.owners), "unverified_owners": inventory.unverified(),
                "ready": not self._rebuilding and not self.replays.get("unexpected")
                and rows == inventory.rows and inventory.pool_tokens() == inventory.pools
                and inventory.capture_schedule() == inventory.schedule and inventory.same_programs(programs) and all(
                    inventory.owners[name]._graphs_captured for name in inventory.active()),
                "pending_retirements": sum(ref() is not None for ref in self._retiring.values()),
                "opaque_graph_handles": sum(type(ref) is int for ref in programs.values()),
                "segment_graphs": sum(len(k) == 4 and type(k[3]) is int for k in programs),
                "replays": dict(self.replays), "terminal_replays": dict(self.program_replays),
                "entries": inventory.entries() if rows == inventory.rows else {},
                "rebuilds": self.rebuilds, "destroyed_full_graphs": self.destroyed}

    @property
    def labels(self):
        if hasattr(self, "inventory"):
            return self.plan
        return {str(d.num_tokens) for d in self.plan}

    @contextmanager
    def _observe(self, recording, factory):
        # Keep temporary observers separate from the graph objects they observe.
        # A failed installation must restore every earlier hook.
        from .bindings import Slots
        inventory = getattr(self, "inventory", None)
        paths = list(inventory.hooks(recording)) if inventory else []
        if not paths and recording and hasattr(self.manager, "_capture_stream"):
            paths = [("target", "full", self.manager, "_capture_stream")]
        hooks = Slots()
        for role, kind, obj, attr in paths:
            def label(entry, role=role, kind=kind):
                # Defer reporting local descriptor errors until every rank
                # has finished its collectives. Keep only the scalar label.
                try:
                    if inventory and inventory.rows:
                        return inventory.key(role, kind, entry)
                    desc = entry.batch_descriptor if kind == "segmented" else entry
                    return str(desc.num_tokens)
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                    return "unexpected"
            hooks.add(obj, attr, factory(getattr(obj, attr), label, kind))
        try:
            hooks.write(True)
            yield
        finally:
            hooks.write(False)

    @contextmanager
    def replay_probe(self):
        """Observe actual replays only during a fenced verification wave."""
        from .bindings import Slots
        self.replays.clear()
        self.program_replays = Counter()
        inventory = getattr(self, "inventory", None)
        expected = inventory.entries() if inventory else None
        generation = self.rebuilds

        # A successful run_fullgraph() can hide a fallback or a stale result.
        # Verify the terminal program the manager actually called in that dispatch.
        slots = Slots()
        programs = set()
        terminal = self.program_replays

        def recorded(original, key):
            def replay(*args, **kwargs):
                result = original(*args, **kwargs)
                terminal[key] += 1
                return result
            return replay

        if inventory:
            for role, manager in inventory.owners.items():
                for desc, program in getattr(manager, "graphs", {}).items():
                    if not hasattr(desc, "num_tokens"):
                        continue
                    key = inventory.key(role, "full", desc)
                    if not callable(getattr(program, "replay", None)) or id(program) in programs:
                        raise ValueError("unobservable or shared graph program")
                    programs.add(id(program))
                    slots.add(program, "replay", recorded(program.replay, key))

        def probe(original, label, kind):
            def observe(entry, *args, **kwargs):
                full = kind == "full" and inventory is not None
                before = terminal.copy() if full else None
                result = original(entry, *args, **kwargs)
                # Never raise a local observer error in a distributed forward.
                try:
                    key = label(entry)
                    if (self.rebuilds != generation or expected is not None
                            and inventory.entries().get(key) != expected.get(key)
                            or full and terminal - before != {key: 1}):
                        key = "unexpected"
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                    key = "unexpected"
                self.replays[key] += 1
                return result
            return observe

        try:
            slots.write(True)
            with self._observe(False, probe):
                yield
        finally:
            slots.write(False)
            if not slots.owned():
                raise RuntimeError("could not restore a graph program entry")
            if any(self.replays[key] != count for key, count in terminal.items()):
                self.replays["unexpected"] += 1

    @contextmanager
    def route_probe(self):
        """Optional root-entry witness alongside replay_probe, scoped to this window."""
        import sys
        model = getattr(self.runner, "model", None)
        install = getattr(model, "register_forward_pre_hook", None)
        hooks = getattr(model, "_forward_pre_hooks", None)
        route = dict(root_observable=False, eager=0, unknown=0, fallback=0, other=0)
        if not callable(install) or hooks is None:
            yield route
            return
        dispatch = []
        context = getattr(sys.modules.get("vllm.forward_context"), "get_forward_context", None)

        def wrap(original, label, kind):
            def in_dispatch(entry, *args, **kwargs):
                dispatch.append(kind)
                try:
                    return original(entry, *args, **kwargs)
                finally:
                    dispatch.pop()
            return in_dispatch

        def entered(module, args):
            # Forward context is thread-local. Do not retain its tensor-bearing fields.
            try:
                mode = getattr(context(), "cudagraph_runtime_mode", None) if context else None
                name = getattr(mode, "name", mode)
                if module is not model:
                    route["unknown"] += 1
                elif (type(name) is str and name == "NONE") or (name is None and not self.plan):
                    route["eager"] += 1
                    # An ordinary eager prefill is not evidence of fallback.
                    if dispatch and dispatch[-1] == "full":
                        route["fallback"] += 1
                elif type(name) is str and name in ("FULL", "PIECEWISE"):
                    route["other"] += 1
                else:
                    route["unknown"] += 1
            except Exception:
                # A rank-local sampling failure must not abort a collective forward.
                route["unknown"] += 1

        handle = install(entered)
        try:
            route["root_observable"] = True
            with self._observe(False, wrap):
                yield route
        finally:
            if hooks.get(handle.id) is not entered or hooks is not model._forward_pre_hooks:
                raise RuntimeError("route observer ownership changed")
            handle.remove()
            if handle.id in hooks:
                raise RuntimeError("route observer was not removed")

    def recording_labels(self, candidate):
        owners = getattr(candidate, "capture_owners", ())
        if not owners:
            return self.labels
        if owners != self.inventory.capture_owners(m.target.owner for m in candidate.capture_members
                                                    if m.target is not None):
            raise RuntimeError("graph receiver ownership changed")
        return {k for k, row in self.inventory.descriptors.items() if row["owner"] in owners}

    @contextmanager
    def recordings(self, candidate, *, light=False):
        """Record per-descriptor on-stream calls. Never credit eager warmups."""
        self.members = {}
        if candidate is None:
            yield None
            return
        spans, counts = [], {}
        required = self.recording_labels(candidate) if getattr(candidate, "capture_owners", ()) else None
        seen = set()
        joint = getattr(candidate, "joint", None)

        def counters():
            roots = getattr(candidate, "capture_vector", (candidate.capture_calls,))
            return roots, joint.capture_vector() if joint else ()

        def probe(original, label, kind):
            def observe(entry, *args, **kwargs):
                # A retained exception frame must not pin an entry, capture
                # or static buffer while the previous version is restored.
                if kind == "segmented":
                    start = counters()
                    result = original(entry, *args, **kwargs)
                    spans.append((label(entry), start, counters()))
                else:
                    result = original(entry, *args, **kwargs)
                    spans.append((label(entry), counters(), None))
                return result
            return observe

        with self._observe(True, probe):
            self._light_retire = light
            try:
                yield counts
            finally:
                self._light_retire = False
        ends = [s[1] for s in spans[1:]] + [counters()]
        for (size, (start, first), stop), fallback in zip(spans, ends):
            if size == "unexpected":
                raise RuntimeError("unexpected graph descriptor during capture")
            end, last = stop or fallback
            if size in seen:
                raise RuntimeError("duplicate graph capture descriptor")
            seen.add(size)
            deltas = [b - a for a, b in zip(start, end)]
            if required is not None and size not in required:
                if any(deltas) or first != last:
                    raise ValueError("candidate reached an unexpected graph owner: " + size)
                continue
            if joint:
                joint.record(size, first, last)
            members = getattr(candidate, "capture_members", getattr(candidate, "members", ()))
            if members:
                if len(deltas) != len(members):
                    raise ValueError("incomplete recording evidence for the model group")
                missed = [m.site for m, n in zip(members, deltas) if n <= 0]
                if missed:
                    raise ValueError(f"missing recording evidence: shape={size}, "
                                     f"missed={len(missed)}, first={missed[0]}")
                self.members[size] = {member.site: delta for member, delta in zip(members, deltas)}
            counts[size] = sum(deltas) if all(n > 0 for n in deltas) else 0
        if required is not None and seen != self.labels:
            raise ValueError("incomplete multi-owner graph recording")

    def rendezvous(self):
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group, get_world_group
        return _recapture_group(self.runner.vllm_config.parallel_config, get_tp_group(), get_world_group, dist)

    def fence(self):
        import torch.distributed as dist
        group = self.rendezvous()
        if group.world_size > 1:
            dist.monitored_barrier(group=group.cpu_group, timeout=timedelta(seconds=60),
                                   wait_all_ranks=True)

    def validate_hooks(self):
        for recording in (True, False):
            for _, _, obj, method in self.inventory.hooks(recording):
                if not callable(getattr(obj, method, None)):
                    raise ValueError("missing descriptor observation hook: " + method)

    def prepare_recapture(self):
        """Fail before mutation if the manager set cannot be retired as a unit."""
        inventory = self.inventory
        # A failed capture can leave a subset of programs. Abort must still be
        # able to retire those, but only from these same manager instances.
        programs = {}
        current = inventory.scan(programs)
        if inventory.capture_schedule() != inventory.schedule:
            raise RuntimeError("capture schedule changed before recapture")
        if current != inventory.rows and not (
                self._rebuilding and current.keys() <= inventory.rows.keys()):
            raise RuntimeError("graph descriptors changed before recapture")
        if not self._rebuilding and not inventory.same_programs(programs):
            raise RuntimeError("graph program changed before recapture")
        if not self._rebuilding and inventory.pool_tokens() != inventory.pools:
            raise RuntimeError("graph pool changed before recapture")
        if any(type(ref) is int for ref in programs.values()):
            raise ValueError("cannot verify retirement of opaque graph objects")
        inventory.require_known_scope()
        active = inventory.active()
        if "target" not in active:
            raise ValueError("no active target graph manager")
        self.validate_hooks()
        releases = []
        managers = []
        for name, manager in inventory.owners.items():
            if name not in active:
                continue
            managers.append(manager)
            if manager is not self.manager:
                release = getattr(manager, "release_graphs", None)
                if not callable(release) or not hasattr(manager, "pool"):
                    raise ValueError("missing graph release or pool capability on " + name)
                inspect.signature(release).bind()
                releases.append(release)
        release, renew, capture = lifecycle(self.runner, self.manager, segmented=any(inventory.wrappers.values()))
        if release:
            releases.append(release)
        elif len(managers) > 1:
            raise ValueError("multiple graph owners require a common release protocol")
        return managers, releases, inventory.prepare_pool_renewal(renew), capture, programs

    def recapture(self):
        if not self.plan:
            return
        import torch
        from vllm.config import set_current_vllm_config
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

        r = self.runner
        managers, releases, renew, capture, old = self.prepare_recapture()
        with set_current_vllm_config(r.vllm_config):
            torch.npu.synchronize()
            self.fence()
            self.replays.clear()
            self.program_replays.clear()
            sleeper = AclGraphSleepWakeupManager(r.vllm_config, lambda: r)
            # Keep only weak handles across a failed release. An empty table on
            # retry is not proof that a previously detached program has died.
            for key, ref in old.items():
                self._retiring[key, id(ref())] = ref
            self._rebuilding = True
            if releases:
                for release in releases:
                    release()
            else:
                for program in self.manager.graphs.values():
                    program.reset()
                if self.manager.graphs:
                    del program
            sleeper.sleep()
            if self.inventory.scan():
                raise RuntimeError("retired graph still active")
            for m in managers:
                for name, value in (("hidden_states", None), ("intermediate_tensors", None), ("aux_hidden_states", [])):
                    if hasattr(m, name):
                        setattr(m, name, value)
            compact = (self._light_retire and len(managers) == 1 and not any(self.inventory.wrappers.values())
                       and len(old) == len(self.plan) and (self.rebuilds + 1) % 32 != 0)
            self.retirement = _retire_graphs(tuple(self._retiring.values()), compact=compact)
            self.destroyed += sum(key[1] == "full" for key, _ in self._retiring)
            self._retiring.clear()
            renew()
            torch.npu.synchronize()
            self.fence()
            from contextlib import nullcontext
            from .lifecycle import observe
            with (nullcontext() if getattr(self, "_atomic_rebuild", False) else observe(self.worker, "capture_model")):
                capture()
            torch.npu.synchronize()
            self.fence()
            self._finish_capture()

    def _finish_capture(self):
        programs = {}
        if (self._retiring or self.inventory.scan(programs) != self.inventory.rows
                or any(type(ref) is int for ref in programs.values())
                or self.inventory.pool_tokens() != self.inventory.pools
                or self.inventory.capture_schedule() != self.inventory.schedule or not all(
                self.inventory.owners[name]._graphs_captured for name in self.inventory.active())):
            raise RuntimeError("capture plan changed")
        self.inventory.programs = programs
        self._rebuilding = False
        self.rebuilds += 1

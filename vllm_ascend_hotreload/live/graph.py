"""V2 ACLGraph lifecycle. All graph owners must be quiesced by the caller."""

from collections import Counter
from datetime import timedelta
from contextlib import contextmanager
import gc
import inspect
import os
from time import perf_counter_ns

from .graph_runtime import GraphInventory, lifecycle, member_coverage, _signature


def _capture_only_dispatch(candidate, matrix, warmups, symbols, paths):
    """Eager warmup can bypass a dispatcher that every real graph records.

    Empty kernel rows give no launch credit. Require actual selection probes
    on the sole receiver and leave launch verification to the transaction.
    """
    if (not matrix or not symbols or matrix.keys() != warmups.keys()
            or any(len(row) != 1 or row[0] <= 0 for row in matrix.values())
            or any(row != [0] for row in warmups.values())):
        return False
    empty = dict.fromkeys(matrix, {})
    if paths.get("capture") != empty or paths.get("warmup") != empty or paths.get("capture_baseline"):
        return False
    probes = list(getattr(candidate, "probes", {}).values())
    return len(probes) == 1 and symbols <= probes[0].branch_reads.keys()


class PartialRecording(ValueError):
    """At least one receiver ran during capture, but coverage is incomplete."""


def _isolated_dispatch(candidate, members, matrix, warmups, symbols, paths):
    """Project a multi-definition update onto its one direct dispatcher.

    The separate layer instances must still pass the normal peer, ownership
    and warmup proof. Never drop columns or alter their real counts.
    """
    if len(members) < 2 or not matrix or matrix.keys() != warmups.keys():
        return None
    if any(len(r) != len(members) for rows in (warmups, matrix) for r in rows.values()):
        return None
    if not symbols or paths.get("capture_baseline") or any(
            paths.get(k) != dict.fromkeys(matrix, {}) for k in ("warmup", "capture")):
        return None
    eligible = [p for p in getattr(candidate, "probes", {}).values() if symbols <= p.branch_reads.keys()]
    if len(eligible) != 1 or len(eligible[0].members) != 1:
        return None
    member = next(iter(eligible[0].members.values()))
    for i, m in enumerate(members):
        if m is member and all(warmups[k][i] == 0 and row[i] > 0 for k, row in matrix.items()):
            return m.site
    return None


def queue_mode(npu):
    """The effective backend mode can differ from the launch environment."""
    read = getattr(npu, "get_task_queue_enable", None)
    if not callable(read):
        if os.getenv("TASK_QUEUE_ENABLE") == "0":
            return 0
        raise ValueError("backend cannot inspect the task queue; graph rebuild requires TASK_QUEUE_ENABLE=0")
    mode = read()
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError("unknown effective NPU task queue mode")
    if mode and not callable(getattr(npu, "set_task_queue_enable", None)):
        raise ValueError("backend cannot switch the task queue; graph rebuild requires TASK_QUEUE_ENABLE=0")
    return mode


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
        self.checkpoint = self.last_restored = None
        self.queue = None
        self._rebuilding = False
        self._retiring = {}
        self._failed_programs = None
        self._driver_target = self._driver_baseline = None
        self._dispatch_stamp = self.plan_change = None
        self._member_stamp = None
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
        config = getattr(self.runner, "compilation_config", None)
        mode = getattr(getattr(config, "cudagraph_mode", None), "name", None)
        return {"shapes": sorted({r["num_tokens"] for r in rows.values()}),
                **({"effective_mode": mode} if type(mode) is str else {}),
                "kind": kind, "descriptors": inventory.descriptors,
                "owners": sorted(inventory.owners), "unverified_owners": inventory.unverified(),
                **({"capture_queue": self.queue.copy()} if self.queue is not None else {}),
                **({"retained_baseline": self.checkpoint.key} if self.checkpoint else {}),
                **({"restored_baseline": self.last_restored} if self.last_restored else {}),
                **({"plan_change": self.plan_change} if self.plan_change else {}),
                **({"member_stamp": self._member_stamp} if self._member_stamp else {}),
                "ready": not self._rebuilding and (self.queue is None or self.queue["restored"])
                and not self.replays.get("unexpected")
                and self._dispatch_current()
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
    def _observe(self, recording, factory, *, pending_plan=False):
        # Keep temporary observers separate from the graph objects they observe.
        # A failed installation must restore every earlier hook.
        from .bindings import Slots
        inventory = getattr(self, "inventory", None)
        paths = list(inventory.hooks(recording)) if inventory else []
        if not paths and recording and hasattr(self.manager, "_capture_stream"):
            paths = [("target", "full", self.manager, "_capture_stream")]
        hooks = Slots()
        if not recording and inventory and inventory.piece_keys:
            from .piecewise import observe
            observe(hooks, inventory, self.replays)
        for role, kind, obj, attr in paths:
            def label(entry, role=role, kind=kind):
                # Defer reporting local descriptor errors until every rank
                # has finished its collectives. Keep only the scalar label.
                try:
                    if inventory and inventory.rows:
                        if pending_plan:
                            return inventory._add({}, role, kind, entry)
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

    def _member_roles(self, members):
        roles = self.inventory.receiver_roles(m.target.owner for m in members)
        return {m.site: roles[id(m.target.owner)] for m in members if id(m.target.owner) in roles}

    @contextmanager
    def recordings(self, candidate, *, light=False):
        """Record per-descriptor on-stream calls. Never credit eager warmups."""
        self.members = {}
        if candidate is None:
            self._driver_target = getattr(self, "_driver_baseline", None)
            try:
                yield None
            finally:
                self._driver_target = None
            return
        spans, counts = [], {}
        required = self.recording_labels(candidate) if getattr(candidate, "capture_owners", ()) else None
        seen = set()
        joint = getattr(candidate, "joint", None)
        members = getattr(candidate, "capture_members", getattr(candidate, "members", ()))
        observed = bool(getattr(candidate, "jit_observers", None) and joint
                        and len(members) == len(candidate.members)
                        and set(joint.in_graph) == joint.launches.keys())
        per_member = (hasattr(self, "inventory") and getattr(candidate, "capture_members", ())
                      and (len(self.labels) > 1 or len(members) > 1 or observed)
                      and all(hasattr(m, "capture_calls") for m in members))
        if getattr(candidate, "member_recordings", None):
            candidate.member_recordings = None
        roles = self._member_roles(members) if per_member and not required else {}
        driver = getattr(candidate, "capture_driver", None)
        if driver:
            if driver.target.owner is not self.runner:
                raise ValueError("unverified capture driver owner")
            candidate.driver_calls = 0
            driver_start = driver.calls
            controls = {k: joint.helpers[k] for k in getattr(joint, "driver_helpers", ())}

        def counters():
            roots = getattr(candidate, "capture_vector", (candidate.capture_calls,))
            return roots, joint.capture_vector() if joint else ()

        def probe(original, label, kind):
            def observe(entry, *args, **kwargs):
                # A retained exception frame must not pin an entry, capture
                # or static buffer while the previous version is restored.
                if kind == "segmented":
                    start = counters()
                    if trace:
                        trace.begin(label(entry))
                    try:
                        result = original(entry, *args, **kwargs)
                    finally:
                        if trace:
                            trace.current = None
                    spans.append((label(entry), start, counters()))
                else:
                    result = original(entry, *args, **kwargs)
                    key = label(entry)
                    if trace:
                        trace.begin(key)
                    spans.append((key, counters(), None))
                return result
            return observe

        from .paths import observe_paths
        planning = bool(driver and not required and not self.checkpoint
                        and all(k[1] == "full" for k in self.inventory.rows))
        with observe_paths(joint, getattr(self, "inventory", None), required or self.labels,
                           members, candidate) as trace, \
                self._observe(True, probe, pending_plan=planning):
            self._light_retire = light
            self._driver_target = candidate if planning else None
            try:
                if planning and trace:
                    # The driver may add buckets or introduce a same-size
                    # collision. Observe the body by full descriptor until
                    # _finish_capture has verified the new dispatch tables.
                    trace.labels = None
                yield counts
                if planning and trace:
                    trace.labels = self.inventory.labels.keys()
            finally:
                self._light_retire = False
                self._driver_target = None
        if planning:
            # The new plan can contain descriptors unknown when the hooks
            # were installed, including new collisions at an old token count.
            spans = [(self.inventory.labels.get(key, "unexpected"), start, stop)
                     for key, start, stop in spans]
            if trace:
                trace.bind_descriptors(self.inventory.labels)
        if trace and trace.symbols:
            joint.paths = trace.finish(self.rebuilds)
        if driver:
            # Compiled pieces are produced by the backend, not Python model
            # invocations. At this point recapture has verified retirement and
            # exact replacement. Only the outer driver can use this evidence.
            if self.inventory.piece_keys:
                if members or self._rebuilding:
                    raise ValueError("ACL piece capture does not prove model body execution")
                point = counters()
                spans.extend((self.inventory.labels[k], point, point) for k in self.inventory.piece_keys)
            if (driver.calls - driver_start != 1 or driver.capture_calls
                    or {row[0] for row in spans} != self.labels):
                raise ValueError("capture driver did not rebuild the full plan exactly once")
            candidate.driver_calls = 1
            for name, start in controls.items():
                hits = joint.helpers[name] - start
                if hits <= 0 or joint.captures[name]:
                    raise ValueError("unverified capture driver helper: " + name)
                joint.driver_helpers[name] = hits
        ends = [s[1] for s in spans[1:]] + [counters()]
        matrix = {}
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
            if members:
                if len(deltas) != len(members):
                    raise ValueError("incomplete recording evidence for the model group")
                missed = [m.site for m, n in zip(members, deltas) if n <= 0]
                if missed and not per_member:
                    raise ValueError(f"missing recording evidence: shape={size}, "
                                     f"missed={len(missed)}, first={missed[0]}")
                self.members[size] = {m.site: n for m, n in zip(members, deltas)}
                matrix[size] = deltas
            counts[size] = sum(deltas)
        if (required is not None or per_member) and seen != self.labels:
            raise ValueError("incomplete multi-owner graph recording")
        warmups = trace.member_warmup if trace and not trace.error else None
        isolated = None
        if (not observed and warmups and trace.symbols and joint.paths and "warmup" in joint.paths
                and any(not all(row) for row in warmups.values()) and warmups != matrix
                and not _capture_only_dispatch(candidate, matrix, warmups, trace.symbols, joint.paths)):
            if per_member and not (roles or driver or required):
                isolated = _isolated_dispatch(candidate, members, matrix, warmups, trace.symbols, joint.paths)
            if not isolated:
                raise ValueError("warmup did not run the same graph receivers")
        if per_member and (isolated or roles or any(not all(row) for row in matrix.values())):
            if (required and required != self.recording_labels(candidate)
                    or not required and roles != self._member_roles(members)):
                raise RuntimeError("graph receiver ownership changed")
            sites = [m.site for m in members]
            descriptors = self.inventory.descriptors
            proof = {"generation": self.rebuilds, "inventory": _signature(descriptors),
                     "sites": sites, "roles": roles, "capture": matrix}
            if isolated:
                proof["capture_only"] = isolated
            # A joint plan can also contain plain shared methods. Preserve
            # the raw columns. member_coverage rejects every mismatch except
            # a proven inactive peer or an independently attested dispatch.
            if warmups and (isolated or observed or warmups == matrix or not driver):
                proof["warmup"] = warmups
                if inactive := getattr(candidate, "inactive_receivers", lambda: {})():
                    proof["inactive"] = inactive
                    if warmups != matrix:
                        # A manager may warm up in eager mode, then fuse away
                        # some calls to the exact same Python definition.
                        proof["warmup_only"] = [s for i, s in enumerate(sites) if s in inactive
                                                and all(row[i] > 0 for row in warmups.values())]
            if not member_coverage(proof, descriptors, self.rebuilds, sites, counts,
                                   [m.capture_calls for m in members], [m.calls for m in members], observed=observed):
                active = sum(m.capture_calls > 0 for m in members)
                reason = str(getattr(trace, "error", "") or "")[:80]
                error = PartialRecording if 0 < active < len(members) else ValueError
                missing = next((m.site[-96:] for m in members if not m.capture_calls), "")
                raise error("missing recording evidence for a graph receiver or descriptor: "
                                 f"active={active}/{len(members)}, "
                                 + (f"first_uncaptured={missing}, " if missing else "")
                                 + f"warmup={len(warmups or {})}/{len(matrix)}, "
                                 f"matched={warmups == matrix}, inactive={len(proof.get('inactive', {}))}, "
                                 f"warmup_only={len(proof.get('warmup_only', []))}"
                                 + (f", {reason}" if reason else ""))
            candidate.member_recordings = proof
            self._member_stamp = _signature(proof)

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
        if inventory.capture_schedule() != inventory.schedule or not self._dispatch_current():
            raise RuntimeError("capture schedule changed before recapture")
        if self._rebuilding and self._failed_programs is not None:
            # A failed capture driver may already have built *new* shapes.
            # Only the exact programs left by that attempt can be retired.
            if not inventory.same_programs(programs, self._failed_programs):
                raise RuntimeError("failed candidate graph program changed before recovery")
        elif current != inventory.rows and not (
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
        release, renew, capture = lifecycle(self.runner, self.manager,
                                           segmented=bool(inventory.pieces) or any(inventory.wrappers.values()))
        if release:
            releases.append(release)
        elif len(managers) > 1:
            raise ValueError("multiple graph owners require a common release protocol")
        return managers, releases, inventory.prepare_pool_renewal(renew), capture, programs

    @contextmanager
    def _sync_capture(self, npu):
        """Switch only inside the drained Worker RPC. Never change os.environ.

        torch_npu drains its queues on a mode change. A failed restore must
        survive until abort: the next rebuild cannot adopt a leaked mode 0
        as the new baseline.
        """
        mode = queue_mode(npu)
        if self.queue is not None and not self.queue["restored"]:
            mode = self.queue["before"]
        self.queue = {"before": mode, "during": None, "after": None, "restored": False}
        try:
            if mode:
                npu.synchronize()
                npu.set_task_queue_enable(0)
            self.queue["during"] = queue_mode(npu)
            if self.queue["during"] != 0:
                raise RuntimeError("NPU task queue was not drained for graph capture")
            yield
        finally:
            if mode:
                try:
                    npu.synchronize()
                finally:
                    npu.set_task_queue_enable(mode)
            self.queue["after"] = queue_mode(npu)
            if self.queue["after"] != mode:
                raise RuntimeError("NPU task queue restoration failed")
            self.queue["restored"] = True

    def save_trial(self, key):
        from vllm.platforms import current_platform
        from .graph_checkpoint import Baseline
        if self.checkpoint:
            raise RuntimeError("an earlier trial still owns the baseline")
        self.checkpoint = Baseline(self, key, type(current_platform))

    def restore_trial(self):
        import torch
        from vllm.config import set_current_vllm_config
        with set_current_vllm_config(self.runner.vllm_config), self._sync_capture(torch.npu):
            torch.npu.synchronize()
            self.fence()
            try:
                self.checkpoint.restore(self)
                self._failed_programs = None
                self._member_stamp = None
            finally:
                torch.npu.synchronize()
                self.fence()

    def recapture(self, *, switch_pieces=False):
        if not self.plan:
            return
        import torch
        from vllm.config import set_current_vllm_config
        from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

        r = self.runner
        managers, releases, renew, capture, old = self.prepare_recapture()
        with set_current_vllm_config(r.vllm_config), self._sync_capture(torch.npu):
            torch.npu.synchronize()
            self.fence()
            self.replays.clear()
            self.program_replays.clear()
            sleeper = AclGraphSleepWakeupManager(r.vllm_config, lambda: r)
            # V2 sleep() calls reset_graph() plus release_graphs() on the
            # target and each draft field, including aliases. We already
            # release all active owners exactly once by identity below.
            reset = getattr(sleeper, "reset_graph", None) if releases else None
            if not callable(reset):
                reset = sleeper.sleep
            inspect.signature(reset).bind()
            # Keep only weak handles across a failed release. An empty table on
            # retry is not proof that a previously detached program has died.
            self.last_restored = None
            if self.checkpoint is not None:
                self.checkpoint.before_capture(self, old)
            else:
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
            reset()
            if self.inventory.scan():
                raise RuntimeError("retired graph still active")
            self._failed_programs = None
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
            if self.checkpoint and (self.manager.pool is self.checkpoint.pool
                                    or self.checkpoint.platform._global_graph_pool is not self.manager.pool):
                raise RuntimeError("candidate graph pool is not isolated")
            torch.npu.synchronize()
            self.fence()
            from contextlib import nullcontext
            from .lifecycle import observe
            with self._capture_attempt() as tables:
                try:
                    with (nullcontext() if getattr(self, "_atomic_rebuild", False) else observe(self.worker, "capture_model")):
                        capture()
                finally:
                    if switch_pieces and self.inventory.pieces:
                        from .piecewise import refresh
                        refresh(self.inventory)
                torch.npu.synchronize()
                self.fence()
                self._finish_capture(tables)

    def _dispatch_current(self):
        if not self._dispatch_stamp:
            return True
        from .graph_checkpoint import DispatchTables
        return DispatchTables(self.inventory).full_plan(self.inventory) == self._dispatch_stamp

    @contextmanager
    def _capture_attempt(self):
        from .graph_checkpoint import DispatchTables
        inventory = self.inventory
        tables = DispatchTables(inventory)
        self._failed_programs = None
        try:
            if self._driver_baseline is not None:
                # Even a model-body successor reruns the installed driver.
                # Start from its original inputs, never its last output.
                self._driver_baseline[0].restore()
            yield tables
        except BaseException:
            tables.restore()
            programs = {}
            failed = inventory.scan(programs)
            kinds = {k[:2] for k in inventory.rows}
            if (not inventory.pieces and not failed.keys() <= inventory.rows.keys()
                    and all(k[:2] in kinds for k in failed)):
                self._failed_programs = programs
            raise

    def _finish_capture(self, tables=None):
        from .graph_checkpoint import DispatchTables
        old = self.inventory
        programs = {}
        rows = old.scan(programs)
        if (self._retiring or old.unverified()
                or any(type(ref) is int for ref in programs.values())
                or old.pool_tokens() != old.pools or not all(old.owners[name]._graphs_captured for name in old.active())):
            raise RuntimeError("capture plan changed")
        target = self._driver_target
        previous = tables.full_plan(old) if target is not None and tables else None
        change = None
        if previous:
            new = GraphInventory(self.runner)
            stamp = DispatchTables(new).full_plan(new)
            baseline = self._driver_baseline or (tables, previous)
            restoring = target is self._driver_baseline
            expected = baseline[1] if restoring else getattr(target, "_dispatch_stamp", None)
            if (not stamp or new.active() != old.active() or new.rows != rows
                    or expected and expected != stamp):
                raise RuntimeError("incomplete or inconsistent graph dispatch plan")
            if previous != stamp:
                change = {"generation": self.rebuilds + 1, "before": _signature(old.descriptors),
                          "after": _signature(new.descriptors), "dispatch": stamp, "prior_dispatch": previous}
            if not restoring:
                target._dispatch_stamp = stamp
            retain = not restoring and (change or self._driver_baseline)
            self._driver_baseline = baseline if retain else None
            self._dispatch_stamp = stamp if retain else None
            self.inventory, self.plan = new, frozenset(new.descriptors)
        else:
            if rows != old.rows or old.capture_schedule() != old.schedule or not self._dispatch_current():
                raise RuntimeError("capture plan changed")
            old.programs = programs
        self.plan_change = change
        self._member_stamp = None
        self._rebuilding = False
        self.rebuilds += 1

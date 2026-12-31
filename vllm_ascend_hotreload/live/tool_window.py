"""Short, scoped management windows on sealed bindings, including a staged install."""
from contextlib import ExitStack
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from .active_window import _Entries, _retired, describe, programs
from .restored import Restored
from .definitions import Definitions


def _entries(owner, data, gaps=None):
    pending = data.get("pending_tx")
    if owner.replay or owner.observer or owner.parent_probe or owner.recovery_tx:
        raise RuntimeError("another observation owns this participant")
    if pending is not None:
        if (not pending or pending != owner.tx or owner.stage != "built"
                or not (owner.light or getattr(owner, "_atomic_tx", None) == pending)
                or not owner.collected or owner.pending is not owner.active or not owner.active.sealed):
            raise RuntimeError("not a sealed candidate")
        return [(owner.active, owner.plan)]
    if owner.tx or owner.stage != "clean" or owner.pending:
        raise RuntimeError("no stable view")
    if data.get("atomic") and data.get("base_observation"):
        from ..atomic.base import entries
        return entries(owner, data["base_observation"], gaps)
    return programs(owner)


def memory(owner, row):
    import torch
    data = dict(row.get("memory", {}))
    try:
        pss = Path("/proc/self/smaps_rollup").read_text()
        data["pss_bytes"] = int(pss.split("\nPss:")[1].split()[0]) * 1024
    except (OSError, IndexError, ValueError):
        data["pss_bytes"] = None
    if owner.role == "worker":
        getter = getattr(torch.npu, "mem_get_info", None)
        if callable(getter):
            free, total = getter()
            data.update(device_bytes=total-free, total_bytes=total)
        graph = row["graph"]
        data.update(active_graphs=len(graph.get("entries", {})),
                    retired_graphs=graph.get("pending_retirements"),
                    generation=graph["rebuilds"])
        if owner.stage == "clean" and all(isinstance(p, Definitions) for p, _ in programs(owner)):
            from .definition_history import inspect_chain
            try:
                data["history"] = inspect_chain(owner)
            except (ValueError, RuntimeError, AttributeError, KeyError) as exc:
                data["history_error"] = type(exc).__name__
    data.update(probe_active=row["probe_active"], resident_layers=len(owner.layers))
    return data


def inspect(owner, data):
    gaps = {}
    rows = _entries(owner, data, gaps)
    row = owner.status()
    guard = getattr(getattr(owner, "active", None), "_scratch", None)
    if guard and not data.get("pending_tx") and not getattr(owner, "trial_buffers", None):
        row["checkpoint_binding"] = guard.inspect(owner)
    if data.get("resources"):
        row["measurement"] = memory(owner, row)
    if data.get("atomic") and data.get("base_observation"):
        from ..atomic.base import describe as describe_base
        return dict(row, active_slots=[describe_base(p) for p, _ in rows], base_gaps=gaps)
    if data.get("atomic") and not rows and data.get("objects"):
        from ..atomic.base import available
        row["base_available"] = sorted(set(data["objects"]).intersection(available(owner)))
    slots = [describe(p, plan) for p, plan in rows]
    if data.get("atomic") and data.get("selection") and (
            "binding" in data["selection"] or "kernel" in data.get("checks", ())):
        from ..atomic.base import cold_links
        for slot, (patch, _) in zip(slots, rows):
            links = cold_links(owner, patch, data.get("objects"))
            if links:
                slot["cold_bindings"] = links
    return dict(row, active_slots=slots)


def select(slot, checks, objects):
    names = set(slot["scope"]["required"])
    if objects:
        names &= set(objects)
    if "execution" in checks:
        return names
    return names.intersection(slot["scope"]["parameters"]) if "kernel" in checks else set()


def _credit(patch, observer, proof):
    """Attribute actual direct observations to the pending install's existing journal.

    Capture counters are immutable. This path never runs on a stable version.
    There are no live callbacks in the resulting metadata.
    """
    if any(proof[k] for k in ("errors", "parameter_misses", "retired_calls", "unidentified", "probes")):
        return
    counts = proof["calls"]
    joint = getattr(patch, "joint", None)
    if observer.plan.kind == "triton":
        for name, hits in counts.items():
            patch._calls[name] += hits
        for e in proof["observations"]:
            patch._binaries[e["binary"]] += e["count"]
        patch._proof["observations"] = [*patch._proof.get("observations", ()), *proof["observations"]]
        return
    for member in getattr(patch, "members", (patch,)):
        if hasattr(member, "python_calls"):
            member.python_calls += counts.get(member.site, 0)
        else:
            member.calls += counts.get(member.site, 0)
    if joint:
        for container in (joint.helpers, joint.launches):
            for name in container:
                container[name] += counts.get(name, 0)
        for key, hits in observer.kernels.events.events.items():
            journal = joint.observations.events
            journal[key] = journal.get(key, 0) + hits
        for event in proof["observations"]:
            joint.binaries[event["binary"]] += event["count"]
            wanted = proof["expected_parameters"].get(event["symbol"])
            if wanted:
                joint.parameters[event["symbol"]] = {k: event["parameters"][k] for k in wanted}


class Window:
    def __init__(self, data):
        self.key = data["window_id"]
        self.pending_tx = data.get("pending_tx")
        self.credit = self.pending_tx is not None and data.get("credit") is True
        self.stack = ExitStack()
        self.probes = {}
        self.previous_graph = None

    def start(self, owner, data, slots):
        entries = _entries(owner, data)
        self.numeric = None
        if data.get("numeric") and owner.role == "worker":
            from ..atomic.numeric import Sample
            self.numeric = Sample(data["numeric"])
            self.numeric.start(self.stack, owner)
        if data.get("ranks") and owner.worker.rank not in data["ranks"]:
            return
        selected = [select(s, data["checks"], data.get("objects")) for s in slots]
        if data.get("atomic") and "kernel" not in data["checks"]:
            for names, slot in zip(selected, slots):
                names.difference_update(slot["scope"]["parameters"])
        if owner.role == "worker" and data.get("watch_graph"):
            self.previous_graph = (Counter(owner.graphs.replays), Counter(owner.graphs.program_replays))
            self.stack.enter_context(owner.graphs.replay_probe())
            if "route" in data.get("selection", {}).get("graph", ()):
                self.routes = self.stack.enter_context(owner.graphs.route_probe())
        shared = _Entries(self.stack) if sum(bool(n) and p.kind != "triton"
                                              for n, (_, p) in zip(selected, entries)) > 1 else None
        for index, ((patch, plan), names) in enumerate(zip(entries, selected)):
            if not names:
                continue
            probe = Restored(patch, plan, reverting=False)
            self.stack.callback(probe.close)
            if data.get("watch_retired", True):
                _retired(probe.kernels, patch, plan, names)
            probe.retired_paths = len(probe.kernels.terminals)
            if data.get("selection"):
                probe.kernels.events.selected = data["selection"].get("parameters", [])
                if data.get("atomic") and "kernel" in data["checks"]:
                    from ..atomic.base import call_linker
                    probe.kernels.events.link = call_linker()
            probe.start(patch, entries=shared, only=names,
                        observe_body=bool(data.get("atomic") and data.get("selection")))
            if data.get("selection") and plan.kind != "triton":
                probe.window.select(probe, data["selection"], names)
            self.probes[index] = probe
        if shared:
            shared.arm()

    def finish(self):
        self.stack.close()
        proofs = {}
        for i, probe in self.probes.items():
            proof = probe.snapshot()
            if probe.window.selected:
                proof["python"] = probe.window.details(probe.expected, proof)
            if probe.retired_paths:
                proof["retired_paths"] = probe.retired_paths
            if self.credit and not any(proof["captures"].values()):
                _credit(probe.patch, probe, proof)
            proofs[str(i)] = dict(proof, fallback=bool(probe.fallback or probe.executor_probe))
            if probe.window.argument_shapes is not None:
                proofs[str(i)]["audit"] = dict(argument_shapes=probe.window.argument_shapes,
                                                return_keys=probe.window.return_keys)
        return proofs

    def close_graph(self, owner):
        if self.previous_graph is None:
            return
        # Snapshot this call's deltas before restoring the enclosing transaction's
        # counters. Never let an experiment outside the pinned recipe earn credit.
        dispatch, terminal = self.previous_graph
        if self.credit:
            dispatch.update(owner.graphs.replays)
            terminal.update(owner.graphs.program_replays)
        owner.graphs.replays = dispatch
        owner.graphs.program_replays = terminal


def observe(owner, phase, data):
    if not owner.managed or not data.get("window_id"):
        raise RuntimeError("missing management window")
    win = getattr(owner, "_active_window", None)
    if phase == "tool-open":
        if win is not None:
            raise RuntimeError("nested observation")
        before = inspect(owner, data)
        win = Window(data)
        started = perf_counter_ns()
        try:
            win.start(owner, data, before["active_slots"])
        except BaseException:
            try:
                win.stack.close()
            finally:
                win.close_graph(owner)
            raise
        owner._active_window = win
        return dict(before, observed_tx=win.key, entered=True,
                    local_spans={"probe_install": perf_counter_ns() - started})
    if win is None or win.key != data["window_id"] or win.pending_tx != data.get("pending_tx"):
        raise RuntimeError("stale observation")
    started = perf_counter_ns()
    try:
        proofs = win.finish()
        elapsed = perf_counter_ns() - started
        del owner._active_window
        spans = {"probe_clean": elapsed}
        if len(proofs) == 1:
            spans.update(next(iter(proofs.values())).get("audit", {}))
        answer = dict(inspect(owner, data), observed_tx=win.key, live_proofs=proofs, synced=True, local_spans=spans)
        if win.numeric is not None:
            answer["numeric"] = win.numeric.result()
        if hasattr(win, "routes"):
            answer["routes"] = win.routes
        return answer
    finally:
        win.close_graph(owner)

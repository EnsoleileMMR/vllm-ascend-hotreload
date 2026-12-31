"""Rank-local V3 writes. The only entry to capture observation is an explicit arm ticket."""
import os
from time import perf_counter_ns

from ..live.definitions import Definitions
from ..live.sites import Binding
from ..contracts.identity import digest


def _bind(owner, patch):
    if isinstance(patch, Definitions):
        owner._check_binding(patch)
        patch.install_plain()
    elif isinstance(patch, Binding):
        patch.fn, patch.sealed = patch.published, True
        patch.install()
    else:
        raise ValueError("use a complete managed Python/Triton worktree for atomic installation")


def _recapture(graphs, elapsed):
    start = perf_counter_ns()
    graphs.recapture()
    elapsed["recapture_ns"] = perf_counter_ns() - start


def _record(owner, arm, reverting, elapsed):
    """Read boundary deltas only. A missing hit cannot alter graph construction."""
    from ..live.restored import Restored, requirements
    graphs, patch = owner.graphs, owner.pending or owner.before
    scope = requirements(patch, owner.plan, reverting=reverting)
    names = set(scope["required"])
    if "graph.capture" not in arm["checks"]:
        names.intersection_update(scope["parameters"])
    if arm.get("objects"):
        names.intersection_update(arm["objects"])
    if not names:
        _recapture(graphs, elapsed)
        return {"window": arm["id"], "captures": {}, "result": "NOT_INSTALLED"}
    probe = Restored(patch, owner.plan, reverting=reverting)
    fields = arm.get("selection", {}).get("parameters")
    if fields:
        probe.kernels.events.selected = fields
    boundaries = []
    with_kernels = any(check.startswith("triton.") for check in arm["checks"])

    def counters():
        events = probe.kernels.events.events.copy() if with_kernels else {}
        return probe._counts(True), events

    def observe(original, label, kind):
        def entry(desc, *args, **kwargs):
            start = counters() if kind == "segmented" else None
            value = original(desc, *args, **kwargs)
            counts = counters()
            boundaries.append((label(desc), start if start is not None else counts,
                               counts if start is not None else None))
            return value
        return entry

    try:
        probe.start(owner.active, only=names)
        with graphs._observe(True, observe):
            _recapture(graphs, elapsed)
    finally:
        probe.close()
    proof = probe.snapshot()
    if proof.get("probes") or proof.get("errors"):
        raise RuntimeError("capture observation cleanup unconfirmed")
    from ..verifier.adapters.triton import Launches
    stops = [item[1] for item in boundaries[1:]] + [counters()]
    rows, events = {}, {}
    for (desc, start, stop), fallback in zip(boundaries, stops):
        end = stop if stop is not None else fallback
        if desc in rows or desc == "unexpected":
            return {"window": arm["id"], "captures": {}, "result": "NOT_OBSERVED"}
        if not arm.get("descriptors") or desc in arm["descriptors"]:
            rows[desc] = {name: end[0][name] - n for name, n in start[0].items()}
            if with_kernels:
                delta = Launches()
                delta.events = {k: n-start[1].get(k, 0) for k, n in end[1].items() if n > start[1].get(k, 0)}
                events[desc] = [e for e in delta.export() if e["capture"]]
    selected = {k: proof[k] for k in ("expected_parameters", "unidentified")} if with_kernels else {}
    return {"window": arm["id"], "captures": rows, "proof": selected, "checks": arm["checks"],
            "events": events, "fields": fields, "targets": sorted(names)}


def rebuild(owner, data, *, reverting=False):
    # Even an unobserved V3 rebuild must update the dev program ledger.
    # The old graph stays pinned if capture or retirement fails.
    return owner._switch_graph(restoring=reverting, build=lambda: _build(owner, data, reverting))


def _build(owner, data, reverting):
    graphs = owner.graphs
    arm = data.get("capture")
    elapsed = data.get("_elapsed", {})
    owner.capture_hits, owner.recordings = 0, None
    graphs.members = {}
    graphs._atomic_rebuild = True
    graphs._light_retire = True
    try:
        if arm and (not arm.get("ranks") or owner.worker.rank in arm["ranks"]):
            event = _record(owner, arm, reverting, elapsed)
            # Scalar attribution only. No executable, graph or pool references.
            event["origin"] = dict(instance=arm.get("instance"), tx_id=owner.tx,
                                   rank=owner.worker.rank, pid=os.getpid(), epoch=owner.epoch,
                                   binding=owner.active.digest if owner.active is not None else "base",
                                   generation=graphs.rebuilds, programs=digest(graphs.inventory.entries()),
                                   descriptors=digest(graphs.inventory.descriptors),
                                   recovery=data.get("_recovering", False))
            event["checksum"] = digest(event)
            return event
        _recapture(graphs, elapsed)
    finally:
        graphs._atomic_rebuild = False
        graphs._light_retire = False


def transition(owner, action, data):
    if getattr(owner, "_active_window", None) is not None:
        raise RuntimeError("observation still owns the worker")
    if action == "abort" and owner.tx is None:
        return owner.status()
    if owner.tx != data["tx"] or owner.epoch != data["epoch"]:
        raise RuntimeError("different transaction or epoch")
    if action == "install":
        if owner.stage != "prepared" or owner.light:
            raise RuntimeError("not an atomic preparation")
        owner.stage = "installing"
        owner._atomic_tx = owner.tx
        if owner.pending is None:
            owner.before.restore()
            owner.active = owner.layers[-1][0] if owner.layers else None
        else:
            if owner.before is None and getattr(owner.pending, "joint", None):
                from .base import enroll
                enroll(owner, owner.pending)
            _bind(owner, owner.pending)
            owner.active = owner.pending
        owner.stage = "installed"
        return {"installed_tx": owner.tx}
    if action == "rebuild":
        if owner.stage != "installed":
            raise RuntimeError("transaction out of order")
        owner.stage = "building"
        elapsed = {}
        event = rebuild(owner, dict(data, _elapsed=elapsed),
                        reverting=owner.pending is None) if owner.plan.recapture else None
        owner.collected = True
        owner.stage = "built"
        row = owner.status()
        row.update(elapsed)
        if event is not None:
            row["capture_event"] = dict(event, graph_id=digest(row["graph"]["entries"]),
                                        generation=row["graph"]["rebuilds"])
        return row
    elapsed = {}
    result = owner._switch(action, dict(data, _elapsed=elapsed, _recovering=action == "abort"))
    result.update(elapsed)
    owner._atomic_tx = None
    return result

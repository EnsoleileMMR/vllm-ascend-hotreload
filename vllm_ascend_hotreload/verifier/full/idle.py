"""Explicit management-plane audit. This is never a model callback."""
import sys

from ..model import PASS, digest


def _local_tool():
    api = getattr(sys, "monitoring", None)
    if not api:
        return []
    return [tool for tool in (3, 4) if (api.get_tool(tool) or "").startswith("ascend.reload.")]


def _our_hook(fn):
    return str(getattr(fn, "__module__", "")) in {
        "vllm_ascend_hotreload.live.graph", "vllm_ascend_hotreload.live.gdn_route",
        "vllm_ascend_hotreload.live.kernel_window"}


def inspect_worker(worker):
    snapshot = worker.status()
    active = snapshot["active"]
    stats = (active or {}).get("stats", {})
    pending = any(p is not None for p in (worker.pending, worker.tx, worker.recovery_tx, worker.parent_probe,
                                           worker.replay, worker.observer, getattr(worker, "_numeric_reference", None),
                                           getattr(worker, "_explore", None), getattr(worker, "_compile_timer", None)))
    problems = []
    if (pending or snapshot["stage"] != "clean" or snapshot["probe_active"] or _local_tool()
            or not snapshot["graph"]["ready"]):
        problems.append("open verification window")
    if active and (not stats.get("current") or not stats.get("sealed") or stats.get("errors")
                   or stats.get("probes") or stats.get("joint", {}).get("probes")):
        problems.append("binding drift or registered observer")
    gdn = sys.modules.get("vllm_ascend.attention.gdn")
    if gdn and _our_hook(getattr(gdn, "recurrent_gated_delta_rule", None)):
        problems.append("fused decode observer still attached")
    for role, manager in worker.graphs.inventory.owners.items():
        if (_our_hook(getattr(manager, "run_fullgraph", None)) or _our_hook(getattr(manager, "_capture_stream", None))
                or any(_our_hook(getattr(g, "replay", None)) for g in getattr(manager, "graphs", {}).values())):
            problems.append("graph callback on " + role)
    graph = snapshot["graph"]
    return {"pid": snapshot["pid"], "epoch": snapshot["epoch"], "lineage": snapshot["lineage"],
            "active": (active or {}).get("digest", "base"), "problems": problems,
            "generation": graph["rebuilds"], "kind": graph["kind"], "shapes": graph["shapes"],
            "entries": digest(graph["entries"]), "layout": digest(graph["descriptors"]),
            "bindings": digest(active), "resources": digest(snapshot["resources"]),
            "counters": digest([graph["replays"], graph.get("terminal_replays"), stats.get("calls")])}


async def snapshot(c):
    from ...live.transaction import ranks
    if c.quarantined or c.lock.locked() or not c.gate.open or c.gate.requests:
        return {"code": "BUSY"}
    async with c.lock:
        if c.client.get_num_unfinished_requests():
            return {"code": "BUSY"}
        rows = await ranks(c, "verification-state")
        if c.gate.requests or c.client.get_num_unfinished_requests():
            return {"code": "BUSY"}
        return {"code": "OK", "instance": c.instance, "revision": c.epoch,
                "target": c.history[-1][0] if c.history else None,
                "workers": [{k: v for k, v in row.items() if k not in ("ok", "ms", "local_spans")} for row in rows]}


def evaluate(state, *, tp, revision, mode):
    ranks = state["workers"]
    if (state.get("code") != "OK" or not state.get("instance") or state["revision"] != revision
            or [r["rank"] for r in ranks] != list(range(tp)) or len({r["pid"] for r in ranks}) != tp
            or len({r["layout"] for r in ranks}) != 1 or len({r["active"] for r in ranks}) != 1):
        raise ValueError("unconfirmed service version or topology")
    for r in ranks:
        if (r["problems"] or r["pid"] <= 0 or r["kind"] != ("full" if mode == "graph" else "eager")
                or bool(r["shapes"]) != (mode == "graph") or
                (r["lineage"][-1] if r["lineage"] else "base") != r["active"]):
            raise ValueError("unclean or wrong graph/Worker state: " + str(r["problems"]))
    return {"status": PASS, "fingerprint": digest(state)}


def compare(before, after, **expected):
    a, b = (evaluate(snapshot, **expected) for snapshot in (before, after))
    if a != b:
        raise ValueError("Worker identity, publication or observer counters changed during ordinary inference")
    return a


def audit_weights(target):
    """Explicit lab stage only. This holds the admission gate and copies all parameter bytes."""
    import asyncio
    from ...managed.cli import request
    result = asyncio.run(request(target, "verification-weights", timeout=360))
    if result.get("code") != "AUDITED":
        raise ValueError("parameter byte audit not confirmed: " + str(result.get("code")))
    return result


def weight_signature(result, state):
    import re
    if (result["code"] != "AUDITED" or result["instance"] != state["instance"] or
            result["epoch"] != state["revision"] or len(result["weights"]) != len(state["workers"])):
        raise ValueError("wrong full audit deployment")
    rows = []
    for rank, row in enumerate(result["weights"]):
        item = row["content"]
        if (row["ok"] is not True or row["rank"] != rank or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
                or any(type(item[k]) is not int or item[k] <= 0 for k in ("parameters", "bytes"))):
            raise ValueError("invalid parameter byte audit")
        rows.append(item)
    return rows

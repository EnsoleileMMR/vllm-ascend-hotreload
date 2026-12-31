"""Advance and validate the retained parent only on a published decision.

The runtime owns physical bindings and retirement. This module never loads code
or calls an inference or observation tool.
"""
import os

from ..contracts.identity import digest, rollback_target as target


def configured():
    policy = os.getenv("ASCEND_HOTRELOAD_HISTORY", "single")
    if policy not in ("single", "multi"):
        raise ValueError("ASCEND_HOTRELOAD_HISTORY must be single or multi")
    return policy


def _require(condition, reason):
    if not condition:
        raise RuntimeError("publication retention: " + reason)


def whole(spec):
    return str(spec.get("site", "")).startswith("definitions.")


def snapshot(c, source_owner):
    """The running revision can be resolvable even after consuming its undo."""
    status = {"rollback_target": target(c)}
    if c and getattr(c, "history_policy", None) == "single":
        status["history_policy"] = "single"
        status["rollback_depth"] = int(status["rollback_target"] is not None)
        if c.history and whole(c.history[-1][1]):
            entry, spec = c.history[-1]
            program = c.engine_code if source_owner(spec) == "engine" else c
            status.update(active_definition=entry, active_lineage=list(program.code_stack))
    return status


def protect(c, source_owner, model_key):
    """Check the existing recovery right using only local state, before staging."""
    if getattr(c, "history_policy", None) != "single" or not c.history or not whole(c.history[-1][1]):
        return

    rid, spec = c.history[-1]
    owner = source_owner(spec)
    parent = c.snapshot_parent[1]["variant"] if c.snapshot_parent else "base"
    chain = ([parent] if c.snapshot_parent else []) + [spec["variant"]]
    programs = [c, c.engine_code] if owner == "mixed" else [c.engine_code if owner == "engine" else c]
    _require(
        len(c.history) == 1 and all(p.active_digest == chain[-1] and p.code_stack == chain for p in programs),
        "running definition or its parent has drifted",
    )
    book = getattr(c, "light_references", None)
    pins = book.pins if book is not None else {}
    if c.rollback_consumed:
        _require(not c.snapshot_parent and not pins and not c.light_points, "expired recovery right")
        return
    entry = c.receipts.get(rid)
    _require(
        entry and entry[1] == 200 and entry[2].get("code") == "COMMITTED" and entry[2].get("request_id") == rid,
        "missing stable publication receipt",
    )
    receipt = entry[2]
    if receipt.get("verification", {}).get("mode") != "LIGHT":
        _require(not pins and not c.light_points, "inconsistent verification mode")
        return
    key = digest(spec)
    _require(c.light_points.keys() == pins.keys() == {key}, "incomplete protected reference")
    point = book.parent(spec, chain[-1], parent, model_key(c))
    _require(
        point.tx == receipt["verification"]["plan"]["tx"]
        and point.spec == key
        and point.record()["id"] == c.light_points[key] == receipt["light"]["reference_id"],
        "invalid protected reference",
    )


def advance(c, spec, out, undo):
    """Advance the public recovery right only for a completed official update."""
    single = getattr(c, "history_policy", None) == "single"
    if undo:
        c.history.pop()
        if single:
            if whole(spec) and c.snapshot_parent:
                c.history.append(c.snapshot_parent)
            c.snapshot_parent = None
            c.rollback_consumed = True
    else:
        if single:
            if whole(spec):
                c.snapshot_parent = c.history[-1] if c.history else None
                c.history.clear()
            c.rollback_consumed = False
        c.history.append((out["request_id"], spec))
    c.committed_tx = None
    return single

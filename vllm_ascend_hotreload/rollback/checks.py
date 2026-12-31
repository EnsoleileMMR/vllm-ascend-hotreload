"""Read-only rollback preflight. The adapter supplies already authenticated inventory."""
from ..contracts.messages import require, v3_result as result
from .evidence import impact
from .point import IntegrityError


def graph_room(row):
    limit, used = row["graph_limit"], row["graph"]["rebuilds"]
    if type(limit) is not int or type(used) is not int or min(limit, used) < 0:
        raise IntegrityError("invalid graph budget")
    return limit - used


def check(info, data):
    require(info["depth"] == 1, "no direct parent", "NO_HISTORY")
    require(info["available"], "service is busy", "TX_BUSY")
    for key in ("point_id", "parent_id"):
        require(data.get(key, info[key]) == info[key], "recovery point changed", "STALE_PARENT")


def assess(status, rows, *, describe=True, credential=None, inventory=()):
    if not rows or any(row.get("rank") != i for i, row in enumerate(rows)):
        raise IntegrityError("missing or duplicate preflight rank")
    info = dict(status)
    if describe:
        # Project the existing preflight status replies before the admission fence.
        info.update(impact(info, rows))
        base = info["parent_id"] == "base"
        names = sorted(set.intersection(*(set(r.get("base_available", [])) for r in rows))) if base else []
        info["observable"] = dict(source="base" if base else "direct", base_kernels=names,
                                  affected_base_kernels=sorted(set(names).intersection(info["affected_objects"])),
                                  capture_requires_arm=bool(info["recapture"]),
                                  capture=["graph.capture", "parameters"] if info["recapture"] else [],
                                  inference="explicit_only", guaranteed_hit=False)
    blockers = []
    for row in rows:
        if info["recapture"] and graph_room(row) < 2:
            blockers.append(f"GRAPH_BUDGET_RANK_{row['rank']}")
        if row.get("rss_limit_kb") and row["memory"]["rss_kb"] >= row["rss_limit_kb"]:
            blockers.append(f"RSS_LIMIT_RANK_{row['rank']}")
    if credential and (len(inventory) != len(rows) or any(
            r.get("checkpoint_binding") != credential or r.get("rank") != row["rank"]
            for r, row in zip(inventory, rows))):
        blockers.append("CHECKPOINT_BINDING_CHANGED")
    info.update(available=not blockers, blockers=blockers, cost={"requests": 0})
    return result("rollback.preflight", "RECOVERY_BLOCKED" if blockers else "PREFLIGHT", **info)

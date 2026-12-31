"""Diagnostic evidence for the two closed-gate windows of a definition trial."""

from .family import evidence_groups, local_targets

MODES = ("phases", "diff")
UNKNOWN = {"status": "UNKNOWN"}


def eligible(plan):
    return (plan.get("kind") == "python" and plan.get("site", "").startswith("definitions.")
            and list(plan.get("levels", ())) == ["L0"] and not plan.get("recapture")
            and "link_revision" not in plan.get("actions", ()))


def _require(value):
    if not value:
        raise ValueError("inconsistent coverage evidence")


def deltas(cuts, size):
    """Subtract cumulative counters, including points reached in BOTH windows."""
    _require(type(cuts) is list and len(cuts) == 3)
    for counts in cuts:
        _require(type(counts) is list and len(counts) == size and
                 all(type(x) is int and 0 <= x < 2**63 for x in counts))
    canary, workload = [], []
    for a, b, c in zip(*cuts):
        _require(a <= b <= c)
        canary.append(b - a)
        workload.append(c - b)
    return canary, workload


def collect(out, spec, *windows):
    """Called after the transaction's own RPC, owner and version checks."""
    try:
        rows = []
        for role, owners in windows[0].items():
            targets = list(local_targets(spec["targets"], role == "engine"))
            _require(targets and owners and all(len(w[role]) == len(owners) for w in windows))
            for rank, first in enumerate(owners):
                cuts = []
                for window in windows:
                    row = window[role][rank]
                    active = row["active"]
                    stats = active["stats"]
                    _require(row["role"] == role and type(row["rank"]) is int and row["rank"] == rank
                             and type(row["pid"]) is int and row["pid"] == first["pid"] > 0
                             and type(row["epoch"]) is int and row["epoch"] == first["epoch"] >= 0
                             and row["stage"] == "built" and row["receivers"] == targets
                             and active["digest"] == active["variant"] == spec["variant"]
                             and active["site"] == spec["site"] and stats["strategy"] == "swap_definition"
                             and stats["installed"] is True and stats["current"] is True
                             and stats["sealed"] is False and stats["errors"] == 0
                             and type(stats["calls"]) is int and stats["calls"] == sum(stats["member_calls"]))
                    cuts.append(stats["member_calls"][:])
                deltas(cuts, len(targets))
                rows.append(dict(role=role, rank=rank, pid=first["pid"], epoch=first["epoch"],
                                 receivers=targets, counts=cuts))
        return dict(status="COMPLETE", request_id=out["request_id"], variant=spec["variant"],
                    workload_id=out["workload"]["id"], rows=rows)
    except (IndexError, KeyError, TypeError, ValueError):
        return dict(UNKNOWN)


def summary(report):
    if report["status"] != "COMPLETE":
        return {"status": report["status"]}
    parts = {}
    for row in report["rows"]:
        fixed, requested = deltas(row["counts"], len(row["receivers"]))
        for receiver, a, b in zip(row["receivers"], fixed, requested):
            counts = parts.setdefault(receiver, {"canary": 0, "workload": 0})
            counts["canary"] += a
            counts["workload"] += b
    result = {k: sum(v[k] for v in parts.values()) for k in ("canary", "workload")}
    if len(parts) > 1:
        result["by_receiver"] = parts
    return {"status": "COMPLETE", **result}


def checked(engine, plan):
    """Recheck against the frozen plan and sealed receipt, never authorize a trial."""
    from ..managed.planner import digest

    try:
        report = engine["phase_coverage"]
        if report["status"] == "NOT_RUN" and engine["code"] == "REJECTED":
            return {"status": "NOT_RUN"}
        spec = plan["spec"]
        _require(report["status"] == "COMPLETE" and report["request_id"] == engine["request_id"]
                 and report["variant"] == spec["variant"]
                 and report["workload_id"] == engine["workload"]["id"] == digest(plan["workload"])
                 and engine["workload"]["instrumented"]["matched"] is True)
        groups = evidence_groups(plan)
        expected = {(group[:-1], rank) for group, (n, _) in groups.items() for rank in range(n)}
        for row in report["rows"]:
            role, rank = row["role"], row["rank"]
            _require(type(rank) is int and (role, rank) in expected)
            expected.remove((role, rank))
            targets = list(local_targets(spec["targets"], role == "engine"))
            _require(row["receivers"] == targets and type(row["pid"]) is int and row["pid"] > 0
                     and type(row["epoch"]) is int and row["epoch"] >= 0)
            deltas(row["counts"], len(targets))
            if engine["code"] == "TRIAL_RESTORED":
                sealed = engine[role + "s"][rank]
                _require(sealed["pid"] == row["pid"] and sealed["epoch"] == row["epoch"] + 1
                         and sealed["active"]["stats"]["member_calls"] == row["counts"][2])
            else:
                _require(engine["code"] == "REJECTED")
        _require(not expected and report["rows"])
        return report
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return dict(UNKNOWN)

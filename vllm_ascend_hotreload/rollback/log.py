"""Rollback Log: describe only the historical recovery verified by this operation."""
from ..contracts.projection import pick
from ..contracts.messages import require
from .receipts import recovery


def linked(row, observed):
    """A revision alone cannot identify a recovered program after a second rebuild."""
    ref = observed.get("reference") or {}
    restored = ref.get("kind") == "restored_parent"
    if restored:
        require(row.get("receipt_id") and ref.get("receipt_id") == row["receipt_id"]
                and ref.get("restored_revision") == row.get("revision")
                and ref.get("publication_id")
                and ref.get("publication_id") == (row.get("impact") or {}).get("publication_id"),
                "different rollback receipt", "EVIDENCE_MISMATCH")
    after = (row.get("transaction") or {}).get("after")
    if "facts" in observed:
        require(after and after == observed["facts"], "different restored participants", "EVIDENCE_MISMATCH")
    graph = (observed.get("summary") or {}).get("graph") or {}
    ranks = {p["rank"]: p for p in after or ()}
    inventory = {}
    for entry in graph.get("inventory", ()):
        rank = ranks.get(entry["rank"])
        key = entry["rank"], entry["descriptor"]
        require(key not in inventory and rank and entry.get("binding") == row.get("resident")
                and all(entry.get(k) == rank[k] for k in ("pid", "epoch", "generation")),
                "different graph participants", "EVIDENCE_MISMATCH")
        inventory[key] = entry
        if entry.get("replay") == "HIT":
            require(entry.get("ready") is True and entry.get("program")
                    and type(entry.get("terminal")) is int and entry["terminal"] > 0
                    and type(entry.get("dispatch")) is int and entry["dispatch"] == entry["terminal"],
                    "unconfirmed graph replay", "EVIDENCE_MISMATCH")
    for answer in observed.get("answers", ()):
        if answer["check"] == "graph.replay" and answer.get("hit") == "HIT":
            scope = answer.get("ranks", ())
            require(scope and len(set(scope)) == len(scope) == answer.get("expected") == answer.get("measured")
                    == answer.get("hits") and all(
                        inventory.get((i, answer.get("descriptor")), {}).get("replay") == "HIT" for i in scope),
                    "unconfirmed replay summary", "EVIDENCE_MISMATCH")
    for join in graph.get("joins", ()):
        if join["result"] == "HIT":
            entry = inventory.get((join.get("rank"), join.get("descriptor")), {})
            require(join.get("binding") == row["resident"] and join.get("tx_id") == row.get("tx_id")
                    and join.get("capture_window") and join.get("count", 0) > 0
                    and entry.get("replay") == "HIT" and all(join.get(k) == entry.get(k) for k in
                        ("program", "descriptor_id", "generation", "epoch", "pid", "terminal"))
                    and ("captures" not in entry or any(
                        c.get("object") == join["object"] and c.get("count") == join["count"]
                        and c.get("result") == "HIT" for c in entry["captures"])),
                    "graph was not attributed to this rollback", "EVIDENCE_MISMATCH")


def replay_summary(observations):
    """Only explicit replay answers have standing. No join across separate windows."""
    answers = [a for v in observations for a in v["answers"] if a["check"] == "graph.replay"]
    if not answers:
        return "NOT_OBSERVED"
    outcomes = {a.get("hit", a.get("result")) for a in answers}
    if any(a.get("gap_count") or a.get("truncated") or a.get("hit") == "HIT" and (
            not a.get("expected_count") or a.get("hits") != a["expected_count"])
            or "hit" not in a and a.get("result") == "HIT" and (
                not a.get("terminal") or a.get("terminal") != a.get("dispatch")) for a in answers):
        return "INCOMPLETE"
    return outcomes.pop() if len(outcomes) == 1 else "MIXED"


def restoration(row, released):
    code = row["code"]
    result = dict(restoration="UNCONFIRMED", recheck="NOT_LINKED",
                  **pick(row, "restored_objects", "checkpoint_id", "content_id",
                         "running_content_id", "workspace_diverged", "rollback"))
    if row.get("workspace"):
        result["workspace"] = pick(row["workspace"], "action", "checked", "inspect", "status", "affected_paths")
    impact = row.get("impact") or {}
    result["impact"] = pick(impact, "affected_objects", "scope_complete", "parameter_changes",
                            "parameter_source", "publication_id", "point_id")
    if not released:
        return result
    checks = recovery(row, ("binding", "state", "graph"))
    result["checks"] = {k: v["result"] for k, v in checks.items()}
    # A restored graph binding does not establish execution of that graph.
    result["graph_replay"] = "NOT_OBSERVED"
    scope = (row.get("integrity") or {}).get("graph_scope") or {}
    if scope.get("mode"):
        result["graph_mode"] = scope["mode"]
    result["ranks"] = [pick(r, "rank", "binding", "epoch") for r in checks["binding"].get("participants", [])]
    if (all(v in ("OBSERVED", "NOT_APPLICABLE") for v in result["checks"].values())
            and (code != "ROLLED_BACK" or (row.get("rollback") or {}).get("depth") == 0)):
        result["restoration"] = "CONFIRMED"
    return result

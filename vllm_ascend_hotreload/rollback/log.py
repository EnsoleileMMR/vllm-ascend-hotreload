"""Rollback Log: describe only the historical recovery verified by this operation."""
from ..contracts.projection import pick
from .receipts import recovery


def restoration(row, released):
    code = row["code"]
    result = dict(restoration="UNCONFIRMED", **pick(row, "restored_objects", "checkpoint_id", "content_id",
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
    result["ranks"] = [pick(r, "rank", "binding", "epoch") for r in checks["binding"].get("participants", [])]
    if (all(v in ("OBSERVED", "NOT_APPLICABLE") for v in result["checks"].values())
            and (code != "ROLLED_BACK" or (row.get("rollback") or {}).get("depth") == 0)):
        result["restoration"] = "CONFIRMED"
    return result

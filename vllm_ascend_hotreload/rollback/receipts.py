"""Proof from a released recovery receipt. Never query a live participant."""
from ..contracts.projection import pick as _get


def recovery(saved, fields):
    """Use the authenticated decision at release, not present-day service state."""
    integrity = saved.get("integrity") or {}
    decision = saved.get("transaction") or {}
    participants = integrity.get("participants") or decision.get("after", [])
    count = saved.get("participant_count", len(decision.get("before", participants)))
    ok = (count and len(participants) == count and integrity.get("managed_state_restored") is True
          and integrity.get("cleanup_confirmed") is True and all(
              r.get("rank") == i and r.get("role") == "worker" and r.get("stage") == "clean"
              and r.get("probe_active") is False and r.get("binding") == saved["published"]
              and r.get("graph_ready") is True and r.get("pid") for i, r in enumerate(participants)))
    if saved["code"] == "CHECKPOINT_RESTORED":
        ok = (ok and integrity.get("ranks_confirmed") == list(range(count))
              and saved.get("content_id") and saved["content_id"] == saved.get("running_content_id"))
    else:
        ok = ok and integrity.get("restored") is True
    view = {}
    for key in fields:
        if not ok:
            view[key] = dict(result="INCOMPLETE")
        elif key == "state":
            data = saved.get("data_recovery")
            if data:
                stage = "rollback_final" if saved["code"] == "ROLLED_BACK" else "abort_final"
                valid = (data.get("confirmed") is True and data.get("released") is True and len(participants) == 1
                         and data.get("stage") == stage
                         and data.get("pid") == participants[0]["pid"] and data.get("fields")
                         and data.get("checkpoint_id") and data.get("rank") == 0
                         and (not decision or decision.get("checkpoint_id") == data["checkpoint_id"])
                         and all("saved" in f and "post" in f and f["saved"] == f["post"] for f in data["fields"]))
                view[key] = dict(result="OBSERVED" if valid else "INCOMPLETE", proof=data)
            else:
                # Missing attestation is not proof of absence. V3 abort/rollback
                # explicitly store checkpoint=None for an unprotected scope.
                excluded = ("checkpoint_id" not in decision and (
                    "checkpoint" in integrity and integrity["checkpoint"] is None
                    or saved["code"] == "CHECKPOINT_RESTORED" and integrity.get("data") == "NOT_APPLICABLE"))
                view[key] = dict(result="NOT_APPLICABLE" if excluded else "NOT_RECORDED")
        else:
            names = ("binding", "epoch", "storage") if key == "binding" else ("graph", "generation", "graph_ready")
            rows = [_get(r, "rank", "pid", *names) for r in participants]
            complete = all(all(r.get(k) is not None for k in names) for r in rows)
            view[key] = dict(result="OBSERVED" if complete else "INCOMPLETE", participants=rows)
            if key == "graph":
                view[key].update(_get(integrity.get("graph_scope", {}), "mode", "by_rank", "scope"))
                view[key]["replay"] = "NOT_OBSERVED"
            elif key == "binding" and saved["code"] == "ROLLED_BACK":
                impact = saved.get("impact", {})
                view[key]["impact"] = impact
                if (impact.get("scope_complete") is True and impact.get("affected_objects")
                        and saved.get("restored_objects") == impact["affected_objects"]):
                    view[key]["restored_objects"] = impact["affected_objects"]
    return view

"""Read-side JSON views. No loading, observation, scoring or state changes."""
from ..contracts.projection import pick


def _priority(a):
    # Preserve differences and gaps ahead of routine facts when a window is large.
    if (a.get("gap_count") or a.get("by_rank") or a.get("truncated") or a.get("values_truncated")
            or a.get("result") not in ("MATCH", "OBSERVED", "HIT") or a.get("comparison") == "DIFFERENT"):
        return 0
    if a.get("check") in ("python.coverage", "triton.launch", "graph.provenance", "parameters"):
        return 1
    return 2


def _summary(v):
    result = pick(v, "code", "request_id", "evidence_id", "tested", "revision", "source", "baseline_id",
                  "input_digest", "output", "cleanup", "scope", "instrumented", "reason", "errors", "progress",
                  "instance", "tx_id", "objects", "reference")
    graph = v.get("graph")
    if graph:
        result["graph"] = {k: pick(graph[k], "covered", "expected") for k in ("selected", "rebuilt")
                           if graph.get(k)}
        result["graph"]["complete"] = graph.get("complete")
    answers = v["answers"]
    selected = answers if len(answers) <= 16 else sorted(answers, key=_priority)[:16]
    result["answers"] = [pick(a, "check", "object", "result", "hit", "hits", "measured", "expected_count",
                              "source", "ranks", "rank", "by_rank", "field", "descriptor", "generation",
                              "actual", "scalar", "reference", "reason", "comparison", "truncated", "count",
                              "entry", "value_source", "expected_source", "compiled", "argument_differs_from_compiled",
                              "distinct_values", "values_truncated", "value_counts", "mapped", "omitted",
                              "hit_points", "missed_points", "unmapped_reasons", "gap_count", "device_completion",
                              "route", "actual_descriptors", "attribution", "terminal", "dispatch",
                              "launches") for a in selected]
    result["omitted_answers"] = len(answers) - len(selected)
    result["omitted_exceptions"] = sum(_priority(a) == 0 for a in answers) - sum(
        _priority(a) == 0 for a in selected)
    return result


def compact(row):
    """Keep the original scope and report display omissions independently of scope completion."""
    if row.get("code") not in ("LOG", "LOG_RECORDED"):
        return row
    out = pick(row, "schema", "kind", "code", "session", "request_id", "log_id", "link", "live_now",
               "source", "candidate_request_id", "association", "following_truncated")
    out["view"] = "compact"
    if "operation" in row:
        op = row["operation"]
        out["operation"] = pick(op, "code", "state", "instance", "revision", "resident", "before", "tx_id",
                                "receipt_id", "request_id", "ranks", "missing", "cleanup_confirmed",
                                "isolated", "reason", "progress", "errors", "admission_closed_ns",
                                "verification", "gate_open", "released", "release_pending")
    if row["kind"] == "optimization":
        out.update(pick(row, "case_id", "measurement_source", "verification_link", "decision", "change",
                        "metrics", "restoration", "verification"))
        out["case"] = pick(row["case"], "name", "tool", "model", "mode", "tp", "input_tokens",
                           "output_tokens", "concurrency", "requests", "warmup", "instrumented")
        out["artifacts"] = {k: pick(v, "samples", "failures", "version") for k, v in row["artifacts"].items()}
        return out
    if "rollback" in row:
        r = row["rollback"]
        out["rollback"] = pick(r, "restoration", "checks", "graph_mode", "graph_replay", "rollback",
                               "recheck")
        out["rollback"]["impact"] = pick(r["impact"], "publication_id", "parameter_changes", "parameter_source",
                                         "scope_complete", "affected_objects")
    if "verifications" in row:
        out["verifications"] = [_summary(v) for v in row["verifications"]]
    elif "verification" in row:
        out["verification"] = _summary(row["verification"])
    return out

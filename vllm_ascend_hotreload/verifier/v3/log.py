"""Verifier Log: project a V3 receipt without reopening an observation window."""
from ...contracts.projection import pick


def observation(row):
    out = pick(row, "request_id", "evidence_id", "instance", "revision", "tested", "tx_id", "plan_id",
               "source", "baseline_id", "input_digest", "token_digest", "instrumented", "time_ns",
               "selectors", "objects", "requested_scope", "receipt_mtime_ns")
    out["code"] = row["code"]
    out["scope"] = pick(row.get("requested") or {}, "measured", "expected", "complete", "missing_count",
                        "missing", "truncated", "not_applicable")
    if not out["scope"]:
        out["scope"] = pick(row, "complete", "selection")
    out["cleanup"] = pick(row.get("cleanup") or {}, "confirmed", "confirmed_ranks", "open_windows")
    out["cost"] = pick(row.get("cost") or {}, "requests", "input_tokens", "generated_tokens", "waves_submitted",
                       "inference_ns", "admission_closed_ns", "elapsed_ns")
    out["answers"] = []
    # Named answers and legacy observations differ: raw token observations include
    # expected/actual token vectors, so those keys cannot be copied generically.
    for a in row.get("answers") or row.get("observations") or ():
        fields = ("check", "result", "reason", "rank", "ranks", "object", "field", "source",
                    "count", "hits", "hit", "descriptor", "generation", "program", "unit", "measured",
                    "route", "actual_descriptors", "finite", "max_abs", "max_rel_nonzero", "truncated",
                    "mapped", "entry", "hit_points", "missed_points", "omitted", "against", "comparison",
                    "gap_count", "applicable", "available_source", "origin")
        if a["check"] == "parameters" and not a.get("field", "").startswith("arg."):
            fields += ("reference", "actual", "compiled", "value_source", "argument_differs_from_compiled",
                       "value_counts", "distinct_values", "values_truncated")
        item = pick(a, *fields)
        if "by_rank" in a:
            item["by_rank"] = [pick(r, *fields) for r in a["by_rank"]]
        if "measured" in a and type(a.get("expected")) is int:
            item["expected_count"] = a["expected"]
        if a["check"] == "triton.launch":
            item.update(attribution="HOST_DISPATCH", device_completion="NOT_OBSERVED")
        if a["check"] == "triton.params":
            item["launches"] = [pick(t, "parameters", "grid", "count") for t in a.get("launches", [])]
        out["answers"].append(item)
    summary = row.get("summary") or {}
    if summary.get("output"):
        out["output"] = pick(summary["output"], "tokens", "requests", "first_diff_index", "wave")
    graph = summary.get("graph") or {}
    if graph:
        out["graph"] = dict(pick(graph, "selected", "rebuilt", "complete"), joins=[
            pick(a, "rank", "object", "descriptor", "generation", "program", "capture_window",
                 "binding", "result", "reason") for a in graph.get("joins", ())])
    wave = (summary.get("performance") or {}).get("wave")
    if not wave:
        wave = next((a for a in row.get("observations", ()) if a["check"] == "timing"), None)
    if wave:
        out["wave"] = pick(wave, "wave_ns", "instrumented", "scope", "synchronization", "compilation")
    return out

"""Verifier Log: project a V3 receipt without reopening an observation window."""
from ...contracts.projection import pick


def _detail(row, summary):
    # Keep the evidence actually retained by the controller. Never reopen a
    # Worker window, copy engine internals or return prompt/output vectors.
    evidence = pick(row, "facts", "reference", "requested", "selection", "missing", "cleanup", "cost",
                    "token_digest", "requested_scope", "window_id")
    retained = pick(summary, "binding", "execution", "graph", "performance", "resources", "parameters")
    if "output" in summary:
        retained["output"] = pick(summary["output"], "tokens", "requests", "first_diff_index", "wave", "length",
                                  "finish_reason", "logits")
    evidence["summary"] = retained
    evidence["events_retained"] = bool(row.get("observations"))
    if evidence["events_retained"]:
        evidence["observations"] = [
            pick(a, "check", "result", "wave", "length", "first_diff_index", "finish_reason", "token_digest",
                 "max_abs", "max_rel_nonzero", "zero_reference_mismatches", "finite", "digest", "bytes")
            if a["check"].startswith("output.") else a for a in row["observations"]]
    return evidence


def observation(row, *, detail=False):
    out = pick(row, "request_id", "evidence_id", "instance", "revision", "tested", "tx_id", "plan_id",
               "source", "baseline_id", "input_digest", "token_digest", "instrumented", "time_ns",
               "selectors", "objects", "requested_scope", "receipt_mtime_ns", "reason", "progress", "errors")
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
                    "gap_count", "gaps", "applicable", "available_source", "origin", "unmapped_reasons",
                    "expected_source", "attribution", "fallback", "device_completion", "dispatch", "terminal")
        if a["check"] == "parameters" and not a.get("field", "").startswith("arg."):
            fields += ("reference", "actual", "compiled", "value_source", "argument_differs_from_compiled",
                       "value_counts", "distinct_values", "values_truncated")
        item = pick(a, *fields)
        if "by_rank" in a:
            item["by_rank"] = [pick(r, *fields) for r in a["by_rank"]]
        if a["check"] == "parameters" and a.get("field", "").startswith("arg."):
            for src, dst in [(a, item), *zip(a.get("by_rank", ()), item.get("by_rank", ()))]:
                if "scalar" in src and (src["scalar"] is None or type(src["scalar"]) in (bool, int, float)):
                    dst["scalar"] = src["scalar"]
        if "measured" in a and type(a.get("expected")) is int:
            item["expected_count"] = a["expected"]
        if a["check"] == "triton.launch":
            item.update(attribution="HOST_DISPATCH", device_completion="NOT_OBSERVED")
        if a["check"] == "triton.params":
            item["launches"] = [pick(t, "parameters", "grid", "count") for t in a.get("launches", [])]
        out["answers"].append(item)
    summary = row.get("summary") or {}
    if detail:
        out["evidence"] = _detail(row, summary)
    if row.get("reference"):
        out["reference"] = pick(row["reference"], "id", "kind", "receipt_id", "publication_id", "restored_revision")
    if summary.get("output"):
        out["output"] = pick(summary["output"], "tokens", "requests", "first_diff_index", "wave", "length")
    graph = summary.get("graph") or {}
    if graph:
        out["graph"] = dict(pick(graph, "selected", "rebuilt", "complete"), joins=[
            pick(a, "rank", "object", "descriptor", "generation", "program", "capture_window",
                 "binding", "result", "reason", "tx_id", "terminal", "count", "pid", "epoch", "descriptor_id")
            for a in graph.get("joins", ())])
    wave = (summary.get("performance") or {}).get("wave")
    if not wave:
        wave = next((a for a in row.get("observations", ()) if a["check"] == "timing"), None)
    if wave:
        out["wave"] = pick(wave, "wave_ns", "instrumented", "scope", "synchronization", "compilation")
    return out

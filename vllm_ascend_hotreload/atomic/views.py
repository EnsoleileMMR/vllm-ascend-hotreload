"""Small, policy-free summaries over the very same rows stored for V3 replay."""
from ..managed.ipc import encode
from .selection import parameters, VIEW

_KEYS = ("object", "rank", "descriptor", "generation", "program", "source", "site")
_MEASURED = {"HIT", "NOT_HIT", "MATCH", "OBSERVED", "PARAMETER_MISMATCH", "OUTPUT_MISMATCH",
             "DIFFERENT", "RETIRED_EXECUTION", "NONFINITE"}


def _pick(row, *fields):
    return {k: row[k] for k in fields if k in row}


def compact(report):
    # The sealed original is retained by the engine. Do not duplicate all events
    # in the durable controller receipts for ordinary named queries.
    return {k: v for k, v in report.items()
            if k not in ("observations", "facts", "raw", "terminations", "active")}


def sample(event, field):
    """One uncollapsed, typed dispatch value. Do not promote a declaration to a sample."""
    key = field.removeprefix("triton.")
    item = dict(path=event.get("path", "host_dispatch"), count=event.get("count", 1), site=event.get("site"))
    if field == "grid":
        actual, source = event.get("grid"), "resolved_grid"
    elif field == "artifact":
        from ..verifier.archive import specialization
        actual, source = event.get("binary"), "compiled_handle_digest"
        if actual and "parameters" in event:
            item["specialization"] = specialization(event)
    else:
        actual = event.get("parameters", {}).get(key)
        source = event.get("parameter_sources", {}).get(key, "terminal_argument")
        compiled = event.get("compiled_options", {}).get(key)
        if item["path"] == "compiled_cache":
            actual, source = compiled, "compiled_metadata"
        if key in ("num_warps", "num_stages"):
            item["compiled"] = compiled
            if actual is None and compiled is not None:
                actual, source = compiled, "compiled_metadata"
            elif compiled is not None and compiled != actual:
                item["argument_differs_from_compiled"] = True
    return dict(item, actual=actual, value_source=source if actual is not None else None)


def value_counts(samples):
    """A distribution is useful even when per-invocation pairing is impossible."""
    counts = {}
    for sample_value in samples:
        value = _pick(sample_value, "actual", "compiled")
        entry = counts.setdefault(encode(value), dict(value, count=0))
        entry["count"] += sample_value["count"]
    return dict(value_counts=list(counts.values())[:8], distinct_values=len(counts),
                values_truncated=len(counts) > 8)


def _field(row, field):
    """Host dispatch, compiled options and actual device execution stay distinct."""
    key = field.removeprefix("triton.")
    name = "artifact" if field == "artifact" else "grid" if field == "grid" else None
    recorded = row.get("recorded_fields")
    result = row["result"]
    item = dict(_pick(row, *_KEYS, "count", "capture_window", "available_source"), field=field,
                result=result, device_completion="NOT_OBSERVED")
    if recorded and field not in [x.removeprefix("capture.") for x in recorded]:
        return dict(item, result="NOT_RECORDED")
    # The legacy check compares every declared integer. An unrelated missing
    # integer must not hide a resolved grid or another explicitly requested key.
    # expected_source is emitted only after a positive, fully attributed launch.
    attributed = (result == "NOT_OBSERVED" and row.get("expected_source") == "installation"
                  and row.get("count", 0) > 0 and row["count"] == row.get("intercepted"))
    if result == "NOT_HIT" or (result not in _MEASURED and not attributed) or not row.get("launches"):
        return item
    expected = row.get("expected", {}).get(key) if not name else None
    if expected is not None:
        item.update(expected=expected, expected_source="installation")
    samples = []
    missing = False
    mismatch = False
    for e in row["launches"]:
        item_sample = sample(e, field)
        actual = item_sample["actual"]
        missing |= actual is None
        mismatch |= (expected is not None and actual is not None
                     and (type(actual) is not type(expected) or expected != actual))
        samples.append(item_sample)
    item["result"] = ("NOT_OBSERVED" if missing else "PARAMETER_MISMATCH" if mismatch
                      else "MATCH" if expected is not None else "OBSERVED")
    if len(samples) == 1:
        item.update(samples[0])
    else:
        # No single representative value may hide a conflicting invocation.
        item.update(samples=samples[:8], variants=len(samples), truncated=len(samples) > 8,
                    **value_counts(samples))
        for k in ("actual", "value_source", "compiled"):
            if k in samples[0] and all(encode(s.get(k)) == encode(samples[0][k]) for s in samples):
                item[k] = samples[0][k]
    return item


def _collapse(items):
    """Combine identical rank facts only, keeping rank-specific hit counts."""
    from ..verifier.model import digest
    index, merged = {}, []
    for item in items:
        if "rank" not in item:
            merged.append(item)
            continue
        base = {k: v for k, v in item.items() if k not in ("rank", "count")}
        key = digest(base)
        target = index.get(key)
        if target is None:
            target = dict(base, ranks=[], count_by_rank=[])
            index[key] = target
            merged.append(target)
        target["ranks"].append(item["rank"])
        target["count_by_rank"].append(item.get("count"))
    return merged


def _scope(rows, selection):
    # entry expands to both backends. A Python-only target does not owe a
    # Triton dispatch. Preserve explicit missing targets instead of dropping them.
    if selection.get("execution") != "entry":
        return
    entry = {"python.execution", "triton.launch"}
    seen = {(r["rank"], r.get("object")) for r in rows if r["check"] in entry and r.get("kind")
            and r["result"] != "NOT_APPLICABLE"}
    ranks = {rank for rank, _ in seen}
    rows[:] = [r for r in rows if not (r["check"] in entry and r["result"] == "NOT_APPLICABLE"
               and ((r["rank"], r.get("object")) in seen or "object" not in r and r["rank"] in ranks))]


def project(data, rows, graph=None):
    s = data["selection"]
    direct, captured, args = parameters(s, data.get("source"))
    _scope(rows, s)
    facts, summary = [], {}
    if graph is not None:
        summary["graph"] = graph
    tokens, logits, params = [], [], []

    def count(check, row, *, value=False):
        observed = row["result"] in _MEASURED and not (value and row["result"] == "NOT_HIT")
        facts.append((observed, dict(_pick(row, *_KEYS, "field", "wave", "prompt", "result"), check=check)))

    for r in rows:
        key = r["check"]
        head = _pick(r, *_KEYS, "result", "count")
        if key == "python.execution":
            if s.get("execution") in ("entry", "coverage"):
                summary.setdefault("execution", []).append(dict(head, **_pick(
                    r, "identity", "attribution", "fallback")))
                count(key, r)
            if s.get("execution") == "coverage":
                cov = r.get("coverage", dict(result="NOT_OBSERVED", points=[], omitted=[]))
                summary["execution"][-1]["coverage"] = dict(
                    result=cov["result"], points=len(cov["points"]), coordinate=cov.get("coordinate"),
                    hit=cov.get("hit_points"), mapped=len(cov["points"]), missed=cov.get("missed_points"),
                    unmapped=len(cov["omitted"]),
                    omitted=cov["omitted"][:6], sample=cov["points"][:8])
                count("python.coverage", dict(head, result=cov["result"]))
            for arg in args:
                field = r.get("arguments", {}).get(arg, {"result": r["result"] if r["result"] not in
                                                        _MEASURED else "NOT_OBSERVED"})
                item = dict(head, field="arg."+arg, **field)
                params.append(item)
                count("python.arguments", item, value=True)
        elif key in ("triton.params", "triton.artifact"):
            fields = captured if r.get("source") == "capture" else direct
            for field in fields:
                if (field == "artifact") != (key == "triton.artifact"):
                    continue
                item = _field(r, field)
                params.append(item)
                count(key, item, value=True)
        else:
            count(key, r)
            if key == "binding":
                summary.setdefault("binding", []).append(dict(head, **_pick(r, "kind", "identity", "digest",
                                                                             "declared", "origin")))
            elif key in ("triton.launch", "triton.retired"):
                summary.setdefault("execution", []).append(dict(head, check=key, **_pick(
                    r, "watched_paths", "attribution", "device_completion", "identity"),
                    paths=sorted({e.get("path", "host_dispatch") for e in r.get("launches", ())})))
            elif key == "resources":
                summary.setdefault("resources", []).append(r)
            elif key == "timing":
                summary["performance"] = {"wave": r}
            elif key == "output.tokens":
                tokens.append(r)
            elif key == "output.logits":
                logits.append(dict(head, **_pick(r, "max_abs", "max_rel_nonzero",
                                                "zero_reference_mismatches", "finite", "digest", "bytes")))
    if tokens:
        first = next((t for t in tokens if t["result"] == "OUTPUT_MISMATCH"), tokens[0])
        summary["output"] = dict(tokens=first["result"], requests=len(tokens),
                                 first_diff_index=first["first_diff_index"], wave=first["wave"],
                                 prompt=first["prompt"], actual=first["actual"][:16],
                                 length=len(first["actual"]), **_pick(first, "finish_reason", "stop_reason"))
    if logits:
        summary.setdefault("output", {})["logits"] = logits
    if params:
        summary["parameters"] = _collapse(params)
    missing = [fact for ok, fact in facts if not ok]
    absent = [dict(check=name, result="NOT_OBSERVED") for name in sorted(s.keys() - summary.keys())]
    missing.extend(absent)
    total = sum(ok for ok, _ in facts) + len(missing)
    from . import answers
    items = answers.project(rows, s, data.get("ranks"), source=data.get("source"))
    # A graph gap can concern a missing descriptor with no corresponding row.
    if graph and not graph["complete"]:
        known = {(r.get("rank"), r.get("descriptor"), r["result"]) for r in missing}
        absent.extend(dict(gap, check=gap.get("check", "graph")) for gap in graph["missing"]
                      if (gap.get("rank"), gap.get("descriptor"), gap["result"]) not in known)
    return dict(view_version=VIEW, answer_version=1, selectors=s, summary=summary,
                answers=items, requested=answers.coverage(items, "observation", extra=absent), evidence=dict(
        scope="selected", complete=bool(total and not missing and (graph is None or graph["complete"])),
        expected=total, measured=total-len(missing), missing=missing))

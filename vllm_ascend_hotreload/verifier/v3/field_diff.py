"""Compare only enrolled fields in two uncollapsed terminal observations."""
from collections import defaultdict

from ...contracts.wire import encode
from .views import _field, _pick, sample, value_counts


def _values(row, key):
    if key.startswith("arg."):
        arg = row.get("arguments", {}).get(key[4:], {})
        if arg.get("result") != "OBSERVED" or not arg.get("samples") or arg.get("reason"):
            return None
        return {"argument": [s["value"] for s in arg["samples"]]}
    if (_field(row, key)["result"] not in ("MATCH", "PARAMETER_MISMATCH", "OBSERVED")
            or "intercepted" in row and (row["intercepted"] != row.get("count")
                or row.get("count") != sum(e.get("count", 0) for e in row.get("launches", ())))):
        return None
    values = defaultdict(dict)
    for e in row["launches"]:
        item = sample(e, key)
        if (not item["site"] or item["actual"] is None or item["count"] <= 0
                or e.get("warmup") or e.get("capture", False) != (row.get("source") == "capture")):
            return None
        route = item["site"], item["path"], e.get("capture", False)
        value = _pick(item, "actual", "compiled")
        values[route][encode(value)] = value
    return {k: list(v.values()) for k, v in values.items()} or None


def _context(row, key):
    """Track changes to provenance separately, without altering value equality."""
    fields = ("grid", "binary", "count", "compiled_options", "parameter_sources")
    groups = defaultdict(list)
    for e in row.get("launches", ()):
        for field in fields:
            if field != {"artifact": "binary"}.get(key, key):
                groups[field].append(encode(e.get(field)))
        groups["other_parameters"].append(encode({k: v for k, v in e.get("parameters", {}).items()
                                                  if k != key.removeprefix("triton.")}))
    return {k: sorted(v) for k, v in groups.items()}


def compare(row, a, b, key, reason):
    answer = dict(_pick(row, "object", "source", "descriptor", "rank", "paired_by", "callsite"),
                  check="parameters", field=key,
                  result="NOT_COMPARABLE")
    if reason:
        return dict(answer, reason=reason)
    left, right = _values(a, key), _values(b, key)
    if not left or not right:
        return dict(answer, reason="FIELD_NOT_RECORDED")
    if left.keys() != right.keys():
        return dict(answer, reason="UNPAIRED_LAUNCH")
    # Distinct values on the same path have no stable per-call correspondence.
    # A shuffled set must never conceal a changed argument at a specific call.
    if any(len(v) != 1 for table in (left, right) for v in table.values()):
        if not key.startswith("arg."):
            for label, record in (("current_values", a), ("reference_values", b)):
                answer[label] = value_counts(sample(event, key) for event in record["launches"])
        return dict(answer, reason="AMBIGUOUS_VARIANTS")
    if key.startswith("arg."):
        new, old = left["argument"][0], right["argument"][0]
        answer.update(actual=new, reference=old)
    else:
        new, old = _context(a, key), _context(b, key)
        answer["context_changed"] = sorted(k for k in new.keys() | old.keys() if new.get(k) != old.get(k))
        for table, label in ((left, "actual"), (right, "reference")):
            unique = {encode(v[0]): v[0] for v in table.values()}
            if len(unique) == 1:
                only = next(iter(unique.values()))
                answer[label] = only["actual"]
                if "compiled" in only:
                    answer[label+"_compiled"] = only["compiled"]
        if any(("compiled" in left[k][0]) and
               ((left[k][0]["compiled"] is None) != (right[k][0]["compiled"] is None)) for k in left):
            return dict(answer, reason="COMPILED_EVIDENCE_CHANGED")
    same = all(encode(left[k]) == encode(right[k]) for k in left)
    return dict(answer, result="MATCH" if same else "DIFFERENT")

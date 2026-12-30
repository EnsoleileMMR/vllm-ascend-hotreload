"""Version 1 short answers. No execution, re-selection or acceptance policy."""
from collections import defaultdict

from ..managed.ipc import encode
from .selection import parameters
from .views import _field, _MEASURED, _pick

_AXES = ("check", "object", "source", "descriptor", "field")
_HIT = {"triton.launch", "python.execution", "graph.replay", "graph.capture", "graph.provenance"}
_DIFFERENT = {"OUTPUT_MISMATCH", "PARAMETER_MISMATCH", "DIFFERENT"}


def _facts(rows, selected, source):
    direct, capture, args = parameters(selected, source)
    routes = {r["rank"]: r for r in rows if r["check"] == "graph.route"}
    for row in rows:
        check = row["check"]
        head = _pick(row, "object", "rank", "source", "descriptor")
        if check in ("triton.params", "triton.artifact"):
            fields = capture if row.get("source") == "capture" else direct
            for key in fields:
                if (key == "artifact") != (check == "triton.artifact"):
                    continue
                item = _field(row, key)
                details = _pick(item, "actual", "compiled", "value_source", "available_source",
                                "argument_differs_from_compiled", "variants", "expected_source")
                if "expected" in item:
                    details.update(reference=item["expected"], against="installation")
                yield dict(head, check="parameters", field=key, result=item["result"], **details)
            continue
        if check == "python.execution":
            if selected.get("execution") in ("entry", "coverage"):
                yield dict(head, check=check, result=row["result"], count=row.get("count"))
            if selected.get("execution") == "coverage":
                cov = row.get("coverage", {})
                points = cov.get("points", [])
                yield dict(head, check="python.coverage", result=cov.get("result", "NOT_OBSERVED"),
                           entry=row["result"], mapped=len(points), hit_points=cov.get("hit_points"),
                           missed_points=sum(p.get("result") == "NOT_HIT" for p in points),
                           omitted=len(cov.get("omitted", ())))
            for arg in args:
                item = row.get("arguments", {}).get(arg, {})
                yield dict(head, check="parameters", field="arg."+arg,
                           result=item.get("result", "NOT_OBSERVED"), **_pick(item, "count", "reason"))
            continue
        item = dict(head, check=check, result=row["result"])
        if check == "graph.replay":
            route = routes.get(row["rank"], {})
            item.update(actual_descriptors=row.get("observed_descriptors", []))
            if route:
                item["route"] = route["paths"]
            if row["result"] == "NOT_HIT" and item["actual_descriptors"]:
                item["reason"] = "OTHER_DESCRIPTOR_REPLAYED"
        elif check == "graph.route":
            item.update(route=row["paths"], actual_descriptors=sorted(row["replay"]))
        elif check == "triton.launch":
            item.update(attribution="HOST_DISPATCH", device_completion="NOT_OBSERVED", count=row.get("count"))
        elif check.startswith("output.") and row["result"] in _DIFFERENT | {"MATCH"}:
            item["against"] = "baseline"
        elif check == "timing":
            item.update(check="performance.wave", unit="window", scope="request_wave",
                        instrumented=row["instrumented"])
        elif check == "binding" and row.get("origin"):
            item["origin"] = row["origin"]
        if row.get("available_source"):
            item["available_source"] = row["available_source"]
        yield item


def _merge(head, items, ranks, comparing):
    """Count the requested cells, including absent ranks and duplicate identities."""
    check = head["check"]
    is_rank = any("rank" in r for r in items)
    unit = "rank_descriptor" if "descriptor" in head else "rank"
    if is_rank:
        by_rank = defaultdict(list)
        for r in items:
            by_rank[r["rank"]].append(r)
        scope = sorted(set(ranks if ranks is not None else by_rank))
        if not scope:
            scope = sorted(by_rank)
        items = [by_rank[i][0] if len(by_rank[i]) == 1 else
                 dict(rank=i, result="UNKNOWN", reason="AMBIGUOUS" if by_rank[i] else "MISSING_RANK")
                 for i in scope]
        head["ranks"] = scope
    else:
        unit = items[0].get("unit", "request")
    ok = {"MATCH", "DIFFERENT"} if comparing else _MEASURED
    if check == "parameters" and not comparing:
        ok = ok - {"NOT_HIT"}
    if check in _HIT and not comparing:
        ok = {"HIT", "NOT_HIT"}
    measured = [r for r in items if r["result"] in ok]
    gaps = [dict(_pick(r, "rank", "result"), reason=r.get("reason", r["result"]))
            for r in items if r["result"] not in ok]
    head.update(unit=unit, measured=len(measured), expected=len(items))
    if gaps:
        head.update(gaps=gaps[:8], reason=gaps[0]["reason"], gap_count=len(gaps))
    if check in _HIT and not comparing:
        hits = sum(r["result"] == "HIT" for r in measured)
        head.update(hits=hits, hit="UNKNOWN" if gaps else "NOT_HIT" if not hits else
                    "HIT" if hits == len(items) else "PARTIAL_HIT")
    if comparing or any(r.get("against") for r in items):
        head["comparison"] = ("NOT_COMPARABLE" if gaps or not comparing and not all(
            r.get("against") for r in items) else "DIFFERENT" if any(
                r["result"] in _DIFFERENT for r in measured) else "MATCH")
        if comparing:
            head["against"] = "recorded"
    keys = set().union(*(r.keys() for r in items)) - set(_AXES) - {"rank", "unit", "wave", "prompt"}
    common = {k for k in keys if all(k in r for r in items) and
              all(encode(r[k]) == encode(items[0][k]) for r in items[1:])}
    head.update(_pick(items[0], *sorted(common)))
    if is_rank and keys - common:
        head["by_rank"] = [_pick(r, "rank", *sorted(keys - common)) for r in items[:16]]
        if len(items) > 16:
            head["truncated"] = True
    return head


def aggregate(facts, ranks=None, *, comparing=False):
    groups = defaultdict(list)
    for row in facts:
        groups[tuple(row.get(k) for k in _AXES)].append(row)
    return [_merge({k: v for k, v in zip(_AXES, key) if v is not None}, items, ranks, comparing)
            for key, items in groups.items()]


def project(rows, selected, ranks=None, *, source=None):
    if ranks is None:
        ranks = sorted({r["rank"] for r in rows if "rank" in r})
    return aggregate(_facts(rows, selected, source), ranks)


def receipt(summary):
    for group, entries in summary.items():
        for key, item in entries.items():
            observed = item["result"] == "OBSERVED"
            row = dict(check=group+"."+key, unit="receipt", measured=int(observed), expected=1, result=item["result"])
            if not observed:
                row["reason"] = item["result"]
            if key == "reload":
                row["fields"] = {k: "OBSERVED" if item.get(k) is not None else "NOT_RECORDED"
                                 for k in ("transaction_phases_ns", "rank_recapture_ns", "triton_compile_ns")}
            yield row

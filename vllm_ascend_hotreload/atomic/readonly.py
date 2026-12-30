"""Read-only projections of V3 evidence. Never invoke a Worker or infer an Agent decision."""
from collections import OrderedDict
from itertools import product
from math import prod
from time import monotonic

from ..managed.ipc import decode, encode, MAX_OUT
from ..managed.planner import digest
from . import pairing
from .protocol import require, result


def _cost():
    return dict(requests=0, extra_requests=0, admission_closed_ns=0)


def _get(row, *keys):
    return {key: row[key] for key in keys if key in row}


def _recovery(saved, fields):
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
                from .recovery import graph_scope
                before = decision.get("before")
                if before and len(before) == len(participants) and all(
                        "generation" in r and "graph_entries" in r for r in before + participants):
                    view[key].update(graph_scope(before, participants))
                elif not decision:
                    view[key].update(integrity.get("graph_scope", {}))
                view[key]["replay"] = "NOT_OBSERVED"
            elif key == "binding" and saved["code"] in ("ROLLED_BACK", "ABORTED"):
                impact = decision.get("impact", saved.get("impact", {}))
                view[key].update(impact=impact, restored_objects=impact.get("affected_objects", []))
    return view


def receipt(ctl, data):
    rid = data["from_request"]
    entry = ctl.atomic.records.get(rid)
    require(entry, "unknown request", "UNKNOWN_REQUEST")
    s = entry["result"]
    action, code = s.get("action"), s["code"]
    require(s.get("request_id") == rid and s.get("session") == ctl.folder.name
            and s.get("instance") and s["instance"] == data.get("instance", s["instance"])
            and data.get("expected_revision", s.get("revision")) == s.get("revision"),
            "different source receipt", "STALE_EVIDENCE")
    info = dict(original_request_id=rid, source_action=action, source_code=code,
                **_get(s, "tx_id", "session", "revision", "instance", "receipt_id", "checkpoint_id"),
                cost=_cost(), view_version=1)
    if code in ("COMMIT_UNKNOWN", "RECOVERY_REQUIRED", "QUARANTINED", "IN_PROGRESS"):
        return result("receipt", code, isolated=s.get("isolated"), **info)
    allowed = {"rollback.execute": {"ROLLED_BACK", "RESTORED_AFTER_ERROR"},
               "abort": {"ABORTED"}, "commit": {"COMMITTED", "RESTORED_AFTER_ERROR"},
               "checkpoint.restore": {"CHECKPOINT_RESTORED", "RESTORED_AFTER_ERROR"}}
    require(code in allowed.get(action, ()), "not a completed decision", "NOT_APPLICABLE")
    require(s.get("gate_open") is True and s.get("published") and s["published"] == s.get("resident")
            and (s.get("cleanup") or {}).get("confirmed") is True, "unconfirmed release", "STALE_EVIDENCE")
    if action != "abort":
        d = s.get("transaction") or {}
        require(s.get("released") is True and s.get("release_pending") is False
                and s.get("receipt_id") == digest(d) and d.get("version") == s["published"]
                and all(d.get(k) == s[k] for k in ("tx_id", "instance", "revision"))
                and d.get("code") == ("COMMITTED" if code == "CHECKPOINT_RESTORED" else code)
                and (s.get("integrity") or {}).get("participants", d.get("after")) == d.get("after"),
                "unconfirmed decision", "STALE_EVIDENCE")
    summary = {}
    selection = data["selection"]
    if "recovery" in selection:
        require(action != "commit" or code == "RESTORED_AFTER_ERROR", "not a recovery", "NOT_APPLICABLE")
        summary["recovery"] = _recovery(s, selection["recovery"])
    if "performance" in selection:
        perf = summary["performance"] = {}
        if "pause" in selection["performance"]:
            pause = s.get("admission_closed_ns")
            perf["pause"] = dict(admission_closed_ns=pause, result="OBSERVED" if type(pause) is int
                                 and pause >= 0 else "NOT_RECORDED")
        if "reload" in selection["performance"]:
            # Phase times are cumulative. Never add overlapping rank spans to a transaction total.
            cost = _get(s.get("cost", {}), "transaction_phases_ns", "rank_recapture_ns",
                        "management_ns", "triton_compile_ns", "triton_compilation")
            perf["reload"] = dict(result="OBSERVED" if cost.get("transaction_phases_ns")
                                  else "NOT_RECORDED", **cost)
    from . import answers
    items = list(answers.receipt(summary))
    requested = answers.coverage(items, "receipt")
    missing = [_get(item, "check", "result") for item in items if item["measured"] < item["expected"]]
    total = requested["expected"]
    return result("receipt", "RECEIPT", **info, summary=summary, complete=not missing, missing=missing,
                  answer_version=1, answers=items, requested=requested,
                  not_applicable=requested.get("not_applicable", []),
                  published_at_receipt=s["published"], gate_open_at_receipt=True, cleanup=s["cleanup"],
                  evidence=dict(scope="receipt", complete=not missing, expected=total,
                                measured=total-len(missing), missing=missing))


# Workload hints retain only explicitly opted-in candidate inputs in this controller.
def hints(ctl, plan, layout, objects, owner):
    book = ctl.atomic
    if not hasattr(book, "_hint_plans"):
        book._hint_plans, book._recipes = OrderedDict(), OrderedDict()
    for key in [k for k, (end, _) in book._recipes.items() if end <= monotonic()]:
        del book._recipes[key]
    # A fresh generation after abort is expected. Scope by logical layout and
    # worker identity, never reuse a physical graph or assume a future hit.
    scope = digest([owner, plan["instance"], plan["base_revision"], plan["features"], plan["topology"],
                    layout["version"], layout["mode"], layout["required_decode_sizes"],
                    [_get(r, "rank", "pid", "descriptors") for r in layout["ranks"]]])
    book._hint_plans[owner, digest(plan)] = (scope, monotonic() + 600)
    while len(book._hint_plans) > 64:
        book._hint_plans.popitem(last=False)
    found = []
    for (key, _), (end, value) in reversed(book._recipes.items()):
        if key == scope and end > monotonic():
            item = decode(value)
            hits = [r for r in item["hits"] if r["object"] in objects]
            if hits:
                found.append(dict(item, hits=hits))
    return found


def remember(ctl, data, answer):
    """Keep one complete recipe per exact input, without attributing a hit to a single prompt."""
    book = ctl.atomic
    pending = book.pending
    if not pending or not data.get("inputs") or not data.get("tx_id") or answer.get("code") != "OBSERVED":
        return
    saved = getattr(book, "_hint_plans", {}).get((data.get("owner"), answer.get("plan_id")))
    if (not saved or saved[1] <= monotonic() or pending["owner"] != data.get("owner")
            or pending["tx_id"] != data["tx_id"] or answer.get("tx_id") != data["tx_id"]
            or pending["plan_id"] != answer.get("plan_id") or pending["target"] != answer.get("tested")
            or not (answer.get("cleanup") or {}).get("confirmed")):
        return
    from ..verifier.model import digest as input_digest
    key = input_digest(data["inputs"])
    if key != answer.get("input_digest"):
        return
    hits = set()
    for r in answer.get("observations", ()):
        if (r.get("source") == "direct" and r.get("object") and type(r.get("count")) is int and r["count"] > 0
                and r["check"] in ("python.execution", "triton.launch", "triton.params", "triton.artifact")
                and r["result"] in ("HIT", "MATCH", "OBSERVED", "PARAMETER_MISMATCH")):
            hits.add((r["object"], r["rank"], "direct", ""))
    graph = answer.get("summary", {}).get("graph", {})
    if graph.get("complete"):
        for row in graph.get("joins", ()):
            if row["result"] == "HIT" and row.get("object"):
                hits.add((row["object"], row["rank"], "replay", row["descriptor"]))
    if not hits or len(hits) > 128:
        return
    cost = _get(answer["cost"], "requests", "generated_tokens", "elapsed_ns", "input_tokens")
    recipe = encode(dict(inputs=data["inputs"], evidence_id=answer["evidence_id"], cost=cost,
                         tested=answer["tested"], hits=[dict(object=o, rank=r, source=s, descriptor=d or None)
                                                      for o, r, s, d in sorted(hits)]))
    if len(recipe) <= 32768:
        book._recipes[saved[0], key] = (saved[1], recipe)
        while len(book._recipes) > 8:
            book._recipes.popitem(last=False)


def discard(ctl, plan_id):
    plans = getattr(ctl.atomic, "_hint_plans", {})
    for pair in [pair for pair in plans if pair[1] == plan_id]:
        del plans[pair]


_AXES = ("check", "role", "rank", "site", "object", "descriptor", "source", "field", "wave", "prompt")
_FILTERS = (("rank", "ranks"), ("object", "objects"), ("descriptor", "descriptors"))


def _selected(doc, data):
    filters = {k: data[a] for k, a in _FILTERS if a in data}
    include = {k: set(values) for k, values in filters.items()}
    rows = [r for r in doc["observations"] if all(r.get(k) in values for k, values in include.items())]
    gaps = []
    if filters:
        require(prod(map(len, filters.values())) <= 4096, "reduce history filter", "BUDGET_EXCEEDED")
        seen = {tuple(r.get(k) for k in filters) for r in rows}
        gaps = [dict(zip(filters, vals), result="NOT_RECORDED")
                for vals in product(*filters.values()) if vals not in seen]
    return rows, gaps


def _pair_key(row):
    # definition_site includes the *edited* snapshot. Pair bindings and terminal
    # JIT records only inside the same receiver set, backend and cold pin.
    # _compare still checks PID, request and the actual launch sites/paths.
    binding = (row.get("check") in ("binding", "triton.binding", "python.binding")
               and row.get("kind") in ("python", "triton") and row.get("identity") and row.get("digest"))
    dispatch = (row.get("check") in ("triton.params", "triton.artifact", "triton.launch")
                and row.get("source") == "direct")
    if ((binding or dispatch) and row.get("role") == "worker"
            and row.get("object") and row.get("pid") and row.get("rank") is not None):
        match = pairing.DEFINITION.fullmatch(row.get("site") or "")
        if match:
            row = dict(row, site=("definitions", match[1], row.get("kind")))
    return tuple(row.get(k) for k in _AXES)


def _index(rows, cross=None):
    table = {}
    for row in rows:
        site = pairing.cold_key(cross, row) if cross else None
        key = tuple(site if k == "site" else row.get(k) for k in _AXES) if site else _pair_key(row)
        table[key] = None if key in table else row
    return table


def _values(row):
    check = row["check"]
    if check == "resources":
        return {k: v for k, v in row["measurement"].items() if type(v) in (int, float)}
    if check == "output.tokens":
        return _get(row, "actual", "finish_reason", "stop_reason")
    if check == "output.logits":
        return _get(row, "digest")
    if check == "graph.route":
        return _get(row, "paths", "replay", "direct", "fallback")
    if check == "python.execution":
        return _get(row, "count", "arguments", "coverage")
    if check.startswith("triton.") and "launches" in row:
        # A binary handle is not a compilation count or the actual machine code.
        fields = ("site", "capture", "path", "parameters", "parameter_sources", "compiled_options",
                  "binary", "grid", "count")
        return dict(launches=sorted((_get(e, *fields) for e in row["launches"]), key=encode))
    return _get(row, "count", "terminal", "dispatch", "program", "generation", "ready",
                "identity", "declared", "arguments", "coverage", "wave_ns", "installed",
                "probe_active", "retired_graphs", "binding", "digest")


def _fields(doc, row):
    from .selection import parameters
    options = doc.get("selectors", {})
    direct, capture, args = parameters(options, doc.get("source"))
    if row["check"] == "python.execution":
        return (options.get("execution"), *sorted(args))
    if row["check"] == "triton.launch":
        return ()
    fields = capture if row.get("source") == "capture" else direct
    return tuple(sorted(k for k in fields if (k == "artifact") == (row["check"] == "triton.artifact")))


def _launch_gap(a, b, keys):
    current, previous = a["launches"], b.get("launches", [])

    def routes(launches):
        return {(e.get("site"), e.get("path"), e.get("capture")) for e in launches}

    if not current or routes(current) != routes(previous):
        return "UNPAIRED_LAUNCH"
    if any(r.get("recorded_fields") and not set(keys) <=
           {f.removeprefix("capture.") for f in r["recorded_fields"]} for r in (a, b)):
        return "FIELD_NOT_RECORDED"
    for event in current + previous:
        for name in keys:
            if name == "artifact":
                available = event.get("binary")
            elif name == "grid":
                available = event.get("grid")
            else:
                arg = name.removeprefix("triton.")
                available = (arg in event.get("parameters", {}) or arg in event.get("compiled_options", {}))
                if event.get("path") == "compiled_cache" and arg not in event.get("compiled_options", {}):
                    available = False
            if not available:
                return "FIELD_NOT_RECORDED"
    return None


def _python_gap(row, keys):
    if keys[0] == "coverage" and row.get("coverage", {}).get("result") not in ("HIT", "NOT_HIT"):
        return True
    return any(row.get("arguments", {}).get(arg, {}).get("result") != "OBSERVED" for arg in keys[1:])


def _parameter_changes(now, old, row, a, b, reason, requested):
    from . import field_diff
    from .selection import parameters
    first, second = _fields(now, row), _fields(old, row)
    direct, capture, args = parameters({"parameters": requested or []})
    if row["check"] == "python.execution":
        first, second = (tuple("arg."+k for k in keys[1:]) for keys in (first, second))
        selected = ["arg."+k for k in args]
    else:
        fields = capture if row.get("source") == "capture" else direct
        selected = [k for k in fields if (k == "artifact") == (row["check"] == "triton.artifact")]
    if requested is None:
        selected = sorted(set(first) | set(second))
        if first != second:
            reason = reason or "SELECTORS_CHANGED"
    for field in selected:
        gap = reason
        if not gap and (field not in first or field not in second):
            gap = "FIELD_NOT_RECORDED"
        if not gap and not field.startswith("arg."):
            gap = _launch_gap(a, b, (field,)) if a.get("launches") and b.get("launches") else "FIELD_NOT_RECORDED"
        yield field_diff.compare(dict(row, source=row.get("source", "direct")), a, b, field, gap)


def _compare(now, old, current, reference, *, field_rows=None, requested=None):
    cross = (now.get("tested") == "base") != (old.get("tested") == "base")
    left, right = _index(current, now if cross else None), _index(reference, old if cross else None)
    identical_request = now.get("input_digest") and now["input_digest"] == old.get("input_digest")
    for key in dict.fromkeys([*left, *right]):
        a, b = left.get(key), right.get(key)
        row = dict((k, v) for k, v in zip(_AXES, key) if v is not None)
        cold = isinstance(row.get("site"), tuple) and row["site"][0] == "cold"
        if isinstance(row.get("site"), tuple):
            row.pop("site")
            if a or b:
                row["site"] = (a or b)["site"]
            if a and b and a["site"] != b["site"]:
                row["reference_site"] = b["site"]
        reason = None
        incomplete = False
        if not a or not b:
            reason = "UNPAIRED_OR_AMBIGUOUS"
        elif a.get("pid") != b.get("pid"):
            reason = "WORKER_CHANGED"
        elif a.get("site") == b.get("site") == "base" and a.get("identity") != b.get("identity"):
            reason = "BINDING_CHANGED"
        elif not identical_request and a.get("source") != "capture" and (a.get("source") == "direct"
                or a["check"] in ("output.tokens", "output.logits", "timing", "graph.replay",
                                  "graph.route", "graph.provenance")):
            reason = "INPUT_CHANGED"
        elif a["check"] == "output.logits" and any(a[k] != b[k] for k in ("positions", "vocab_ids")):
            reason = "COORDINATES_CHANGED"
        elif a["check"] == "timing" and (a["instrumented"] != b["instrumented"]
                                          or now["selection"] != old["selection"]):
            reason = "OBSERVATION_CHANGED"
        if not reason:
            incomplete = any(r["result"] not in ("HIT", "NOT_HIT", "OBSERVED", "MATCH", "PARAMETER_MISMATCH",
                             "OUTPUT_MISMATCH", "DIFFERENT", "RETIRED_EXECUTION") for r in (a, b))
            # A missing, unrelated installation argument must not erase a
            # measured selected field. _field still requires a fully attributed
            # launch, matching intercepted count and the enrolled selector.
            if incomplete and row["check"] != "triton.params":
                reason = "INCOMPLETE_EVIDENCE"
        if not reason and cold:
            row["paired_by"] = "ENROLLED_COLD_BINDING"
            if row["check"] not in ("binding", "triton.binding"):
                aligned = pairing.align(a, b)
                if not aligned:
                    reason = "UNPAIRED_LAUNCH"
                else:
                    a, b, row["callsite"] = aligned
        if field_rows is not None and row["check"] in ("triton.params", "triton.artifact", "python.execution"):
            field_rows.extend(_parameter_changes(now, old, row, a, b, reason, requested))
        if incomplete and not reason:
            reason = "INCOMPLETE_EVIDENCE"
        if not reason and ("launches" in a or a["check"] == "python.execution"):
            keys = _fields(now, a)
            if keys != _fields(old, b):
                reason = "SELECTORS_CHANGED"
            elif "launches" in a:
                reason = _launch_gap(a, b, keys)
            elif _python_gap(a, keys) or _python_gap(b, keys):
                reason = "FIELD_NOT_RECORDED"
        if not reason:
            new, prior = _values(a), _values(b)
            if new and prior and new.keys() == prior.keys():
                changed = [k for k in new if encode(new[k]) != encode(prior[k])]
                if a["check"] == "resources":
                    row["delta"] = {k: new[k] - prior[k] for k in new}
                elif changed and "launches" in new:
                    for name, events in (("current", new["launches"]), ("reference", prior["launches"])):
                        row[name] = dict(count=len(events), sample=events[:3], digest=digest(events))
                yield dict(row, result="DIFFERENT" if changed else "MATCH", changed=changed)
                continue
            reason = "UNSUPPORTED_OR_DIFFERENT_FIELDS"
        yield dict(row, result="NOT_COMPARABLE", reason=reason)


def _field_scope(data, records, ranks):
    """Bound the requested product before generating any field comparisons.

    Use the same backend separation as a combined collect. Never discard
    unknown targets or an explicitly selected wrong backend.
    """
    kinds = {"python": set(), "triton": set()}
    descriptors = set()
    for r in records:
        kind = r.get("kind")
        if r["check"].startswith("triton."):
            kind = "triton"
        elif r["check"] == "python.execution":
            kind = "python"
        if kind in kinds and r.get("object"):
            kinds[kind].add(r["object"])
        if r.get("descriptor") is not None:
            descriptors.add(r["descriptor"])
    budget, groups = 0, []
    mixed = all(kinds.values()) and len({k.startswith("arg.") for k in data["parameters"]}) == 2
    for key in data["parameters"]:
        source = "capture" if key.startswith("capture.") else "direct"
        name = key.removeprefix("capture.")
        kind = "python" if key.startswith("arg.") else "triton"
        objects = data.get("objects") or sorted(kinds[kind]) or [None]
        if mixed and data.get("objects"):
            other = kinds["triton" if kind == "python" else "python"]
            objects = [o for o in objects if o not in other or o in kinds[kind]]
        shapes = (data.get("descriptors") or sorted(descriptors) or [None]) if source == "capture" else [None]
        budget += len(objects) * len(shapes) * len(ranks or [None])
        require(budget <= 16384, "reduce comparison scope", "BUDGET_EXCEEDED")
        groups.extend((obj, name, source, desc) for obj, desc in product(objects, shapes))
    return groups


def _fill_fields(fields, groups, ranks):
    # Within an existing group, answers._merge already represents absent ranks.
    present = {(f.get("object"), f["field"], f.get("source"), f.get("descriptor")) for f in fields}
    for obj, name, source, desc in groups:
        if (obj, name, source, desc) not in present:
            for rank in ranks or [None]:
                head = dict(object=obj, descriptor=desc, rank=rank)
                fields.append(dict(check="parameters", source=source, field=name, result="NOT_COMPARABLE",
                                   reason="FIELD_NOT_RECORDED", **{k: v for k, v in head.items() if v is not None}))


def _scope_gaps(items, gaps, data):
    """Do not duplicate a missing rank or a filter absent on both sides."""
    axes = [k for k, field in _FILTERS if field in data]
    seen = {tuple(rank if k == "rank" else item.get(k) for k in axes)
            for item in items for rank in item.get("ranks", [None])}
    for gap in gaps:
        key = tuple(gap.get(k) for k in axes)
        if key not in seen:
            seen.add(key)
            items.append(dict(check="scope", unit="selection", expected=1, measured=0,
                              reason="NOT_RECORDED", **gap))


def unavailable(book, key, side):
    from .samples import Store
    retention = (book if hasattr(book, "retention") else Store()).retention(key)
    reason = "EVICTED" if retention["evicted_by"] else "UNKNOWN_OR_EXPIRED"
    return result("recorded", "EVIDENCE_MISSING", reason=reason, unavailable_side=side,
                  evidence_id=key, retention=retention, cost=_cost(), complete=False,
                  missing=[dict(evidence_id=key, side=side, reason=reason)])


def _compact(out, doc, data, prior):
    """Portable facts for an Agent log, with no executable or recovery authority."""
    record = dict(schema="hr.observation/1", authority="AUDIT_ONLY", **_get(
        doc, "instance", "evidence_id", "revision", "tested", "input_digest", "time_ns", "source", "tx_id",
        "token_digest", "selectors", "requested_scope"),
        selection=_get(data, "ranks", "objects", "parameters", "descriptors"))
    if prior:
        record["reference"] = _get(prior, "evidence_id", "revision", "tested", "input_digest", "time_ns", "source")
        out["comparison"].pop("rows", None)
    for key in ("raw", "observations", "summary"):
        out.pop(key, None)
    for item in (out, out.get("evidence", {})):
        if len(item.get("missing", [])) > 8:
            item["missing_count"] = len(item["missing"])
            item["missing"] = item["missing"][:8]
    out["record"] = dict(record, answers_digest=digest([record, out["requested"], out["answers"]]))


def recorded(c, data):
    from ..verifier import archive

    book = c._atomic.observations

    def load(key):
        entry = book and book.reports.get(key)
        if not entry:
            return None
        doc = entry.read()
        require(doc.get("instance") == c.instance and doc["evidence_id"] == key,
                "different subject", "STALE_EVIDENCE")
        return doc

    doc = load(data["evidence_id"])
    if doc is None:
        return unavailable(book, data["evidence_id"], "current")
    slot = c._atomic.slot
    current = (not c.quarantined and not c.lock.locked() and doc["active"] == archive.version(c)
               and doc["tx_id"] == (slot.tx_id if slot else None)
               and doc["facts"] == (slot.built if slot else c._atomic.facts or doc["facts"]))
    scoped = any(k in data for _, k in _FILTERS)
    rows, gaps = _selected(doc, data)
    missing = [m for m in doc["missing"] if all(k not in data or m.get(axis) in data[k]
                                               for axis, k in _FILTERS)] + gaps
    out = result("recorded", "RECORDED", evidence_id=doc["evidence_id"], original_request_id=doc["request_id"],
                 published=c.active_digest, still_applicable=current, tested=doc["tested"], tx_id=doc["tx_id"],
                 instance=doc["instance"], view_version=1, cost=_cost(), missing=missing)
    if hasattr(book, "retention"):
        out["retention"] = book.retention(doc["evidence_id"])
    if data.get("objects"):
        from .graph_view import replay_context
        context = replay_context(doc, rows)
        if context:
            out["graph_context"] = context
    if not scoped:
        out.update(_get(doc, "summary", "evidence", "selectors", "cleanup"))
        if data.get("detail"):
            out.update(_get(doc, "raw"))
    if data.get("detail") or not out.get("summary"):
        out["observations"] = rows
    from . import answers
    ranks = (data.get("ranks") or doc.get("requested_scope", {}).get("ranks")
             or [r["rank"] for r in doc.get("facts", ())] or None)
    out["answer_version"] = 1
    prior, absent = None, []
    if "compare_to" in data:
        prior = load(data["compare_to"])
        if prior is None:
            return unavailable(book, data["compare_to"], "reference")
        reference, absent = _selected(prior, data)
        if data.get("objects"):
            context = replay_context(prior, reference)
            if context:
                out["reference_graph_context"] = context
        if not data.get("ranks"):
            old_ranks = (prior.get("requested_scope", {}).get("ranks")
                         or [r["rank"] for r in prior.get("facts", ())])
            ranks = sorted(set(ranks or ()) | set(old_ranks)) or None
        fields = []
        requested = data.get("parameters")
        groups = _field_scope(data, rows + reference, ranks) if requested else None
        changes = list(_compare(doc, prior, rows, reference, field_rows=fields, requested=requested))
        if requested:
            _fill_fields(fields, groups, ranks)
        else:
            fields.extend(_get(r, "check", "rank", "object", "source", "descriptor", "reason", "result", "changed")
                          for r in changes if r["check"] not in ("triton.params", "triton.artifact")
                          or not _fields(doc, r) and not _fields(prior, r))
        out["answers"] = answers.aggregate(fields, ranks, comparing=True)
        missing.extend(dict(item, source_evidence=prior["evidence_id"]) for item in absent)
        missing.extend(row for row in changes if row["result"] == "NOT_COMPARABLE")
        absent_keys = {tuple(r.get(k) for k, _ in _FILTERS) for r in gaps + absent}
        paired_keys = {tuple(r.get(k) if field in data else None for k, field in _FILTERS) for r in changes}
        expected = len(changes) + len(absent_keys - paired_keys)
        compared = sum(r["result"] != "NOT_COMPARABLE" for r in changes)
        out["comparison"] = dict(reference_id=prior["evidence_id"], tested=prior["tested"], rows=changes,
                                 scope="raw_observations",
                                 expected=expected, compared=compared, complete=compared == expected and expected > 0)
    else:
        out["answers"] = answers.project(rows, doc.get("selectors", {}), ranks, source=doc.get("source"))
    # Parameter comparisons already include missing ranks, objects and graph
    # descriptors. Counting raw filter gaps as well would double-charge them.
    if not data.get("parameters") and (gaps or absent):
        _scope_gaps(out["answers"], gaps + absent, data)
    out["requested"] = answers.coverage(out["answers"], "comparison" if "compare_to" in data else "observation")
    if not scoped and "compare_to" not in data and doc.get("requested"):
        out["requested"] = doc["requested"]
    out["complete"] = bool(rows and not missing and (scoped or doc["complete"]))
    if "evidence" not in out:
        from .evidence import MISSING

        def measured(row):
            if row["result"] in MISSING - {"NOT_HIT"} or row["result"] == "GRAPH_MISMATCH":
                return False
            if row["check"] in ("triton.params", "triton.artifact"):
                return bool(row.get("launches")) and not _launch_gap(row, row, _fields(doc, row))
            return row["check"] != "python.execution" or not _python_gap(row, _fields(doc, row))

        count = sum(map(measured, rows))
        out["evidence"] = dict(scope="recorded", unit="observation", complete=bool(rows and count == len(rows)
                               and not gaps), expected=len(rows)+len(gaps), measured=count)
    if data.get("compact"):
        _compact(out, doc, data, prior)
    require(len(encode(out)) <= MAX_OUT - 65536, "reduce report scope", "REPORT_TOO_LARGE")
    return out

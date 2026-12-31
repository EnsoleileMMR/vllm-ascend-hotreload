"""V3 adapters for controller receipts, opt-in hints and current observation identity."""
from collections import OrderedDict
from time import monotonic

from ..contracts.wire import decode, encode, digest
from ..contracts.projection import pick as _get, read_cost as _cost
from ..rollback.receipts import recovery as _recovery
from ..verifier.v3 import answers, recorded as reports
from .protocol import require, result
from ..verifier.v3.recorded import (
    _AXES as _AXES,
    _FILTERS as _FILTERS,
    _selected as _selected,
    _pair_key as _pair_key,
    _index as _index,
    _values as _values,
    _fields as _fields,
    _launch_gap as _launch_gap,
    _python_gap as _python_gap,
    _parameter_changes as _parameter_changes,
    _compare as _compare,
    _field_scope as _field_scope,
    _fill_fields as _fill_fields,
    _scope_gaps as _scope_gaps,
    unavailable as unavailable,
    _compact as _compact,
)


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
    from ..contracts.identity import digest as input_digest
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


def applicability(c):
    """Same source predicate for V3 legacy, named and latest reads."""
    from ..contracts.identity import version

    def applicable(doc):
        slot = c._atomic.slot
        return (not c.quarantined and not c.lock.locked() and doc["active"] == version(c)
                and doc["tx_id"] == (slot.tx_id if slot else None)
                and doc["facts"] == (slot.built if slot else c._atomic.facts or doc["facts"]))

    return applicable


def recorded(c, data):
    return reports.recorded(c._atomic.observations, data, instance=c.instance,
                            published=c.active_digest, applicable=applicability(c))

"""Exclusive scheduler KV block reservation. No device storage is released or resized."""

from .plan import classify

FIELD = "kv_allocatable_blocks"


def engine(core, payload):
    from .kv_quota import Quota
    q = getattr(core, "_rsi_quota", None)
    if q is None:
        q = core._rsi_quota = Quota(core)
    op = payload["action"]
    try:
        if op == "kv_status":
            info = q.status()
        elif op == "kv_plan":
            q.plan(payload["limit"])
            info = q.status()
        elif op == "kv_set":
            if q.limit != payload["previous"]:
                raise RuntimeError("KV_VERSION_DRIFT")
            info = q.set_limit(payload["limit"])
        elif op == "kv_probe":
            info = q.probe_capacity()
        elif op == "kv_start":
            info = q.reset_metrics()
        elif op == "kv_finish":
            info = q.finish_metrics()
        else:
            raise ValueError("KV_INVALID_ACTION")
        if q.quarantined:
            raise RuntimeError("KV_QUARANTINED")
        return {"code": "OK", "ok": True, "value": info}
    except ValueError as exc:
        return {"ok": False, "code": str(exc)}
    except RuntimeError:
        return {"ok": False, "code": "QUARANTINED"}


async def _call(c, action, **payload):
    from .transaction import sched, Refused, Uncertain
    try:
        result = await sched(c, "kv_" + action, **payload)
    except Refused as exc:
        if action in ("plan", "status"):
            raise
        raise Uncertain("cannot confirm KV operation") from exc
    return result["value"]


async def status(c):
    from .transaction import Uncertain
    value = await _call(c, "status")
    if c.quota is not None and (not value["supported"] or value[FIELD] != c.quota):
        raise Uncertain("unexpected KV quota change")
    return value


async def describe(c, spec):
    from .transaction import _require
    _require(set(spec["limits"]) == {FIELD} and type(spec["limits"][FIELD]) is int,
             "provide only kv_allocatable_blocks")
    target = spec["limits"][FIELD]
    old = await _call(c, "plan", limit=target)
    _require(old[FIELD] != target and not old["held_blocks"], "unchanged or busy KV quota")
    return classify("scheduler", "scheduler.kv_quota", "limits", in_model=False, graphs=False).to_dict()


async def _check(c, shapes, limit):
    from .transaction import verify, Uncertain
    capacity = await _call(c, "probe")
    if (capacity[FIELD] != limit or not capacity["disjoint"] or not capacity["overflow_rejected"]
            or capacity["issued_blocks"] != limit or capacity["free_before"] != limit
            or capacity["free_after"] != limit):
        raise Uncertain("inconsistent allocator capacity")
    await _call(c, "start")
    try:
        summary = await verify(c, shapes, long_prefill=True)
    finally:
        quota = await _call(c, "finish")
    metrics = quota["metrics"]
    if (not quota["supported"] or quota[FIELD] != limit or quota["free_blocks"] != limit
            or quota["request_used_blocks"] or quota["observing"] != bool(quota["held_blocks"])
            or quota["physical_blocks"] != quota["null_blocks"] + quota["held_blocks"] + limit
            or not metrics["issued_blocks"] or not 0 < metrics["peak_in_use"] <= limit
            or metrics["violations"] or metrics["observation_errors"]):
        raise Uncertain("inconsistent allocator evidence")
    return {**summary, "capacity": capacity, "quota": quota}


async def change(c, spec, undo, settings, out):
    from .transaction import _healthy, _require, ranks, _same, Refused, Uncertain, _graph_scope
    before = await ranks(c, "status")
    _healthy(c, before)
    _graph_scope(c, before)
    shapes = before[0]["graph"]["shapes"]
    _require(not shapes or max(shapes) <= min(16, settings["max_num_active_reqs"]),
             "cannot verify configured capture shapes")
    original = await status(c)
    old = original[FIELD]
    target = original["physical_blocks"] - original["null_blocks"] if undo else spec["limits"][FIELD]
    if undo and old != spec["limits"][FIELD]:
        raise Uncertain("quota rollback target drift")
    out["plan"] = classify("scheduler", "scheduler.kv_quota", "limits", in_model=False, graphs=False).to_dict()
    out["before"] = a = await _check(c, shapes, old)
    c.journal.record("quota_trial", out["request_id"], old=old, target=target)
    await _call(c, "set", previous=old, limit=target)
    try:
        out["after"] = b = await _check(c, shapes, target)
        _require(_same(a, b) and (not undo or _same(c.quota_reference, b)), "KV quota affects accuracy")
    except Refused as exc:
        if undo:
            raise Uncertain("KV quota recovery drift") from exc
        c.journal.record("quota_abort", out["request_id"], old=old)
        await _call(c, "set", previous=target, limit=old)
        try:
            out["restored"] = await _check(c, shapes, old)
        except Refused as reason:
            raise Uncertain("cannot verify KV restoration") from reason
        if not _same(a, out["restored"]):
            raise Uncertain("KV quota recovery drift") from exc
        raise
    out["workers"] = after = await ranks(c, "status")
    _healthy(c, after)
    if any(x["graph"]["rebuilds"] != y["graph"]["rebuilds"] for x, y in zip(before, after)):
        raise Uncertain("unexpected recapture during KV reservation")
    c.quota, c.quota_reference = target, None if undo else a
    out["quota"] = b["quota"]
    c.journal.record("quota_commit", out["request_id"], target=target, output=b["output"])

"""Staged L4 limits. Keep every scheduler drained until all writes are acknowledged."""

import uuid

from ..live.transaction import Refused, Uncertain
from ..live_scheduler import _FIELDS, _Metrics, _drained, _settings


def phase(core, step, body):
    state = core._rsi_live_limits
    pending = getattr(core, "_rsi_limits_pending", None)
    tx = body["tx"]
    if not _drained(core) or state.quarantined:
        raise Uncertain("scheduler is not safely drained")
    if step == "prepare":
        if pending is not None:
            raise Uncertain("a limits change is already pending")
        current = state.handle(core, {"action": "status"})
        options = body["options"]
        if not current["ok"] or options.get("expected_epoch") != state.epoch:
            return {"ok": False, "code": "STALE"}
        if body["undo"]:
            if set(options) != {"expected_epoch"} or not state.history:
                return {"ok": False, "code": "NO_HISTORY"}
            target = state.history[-1]
        else:
            plan = state.handle(core, {"action": "plan", **options})
            if not plan["ok"]:
                return plan
            target = tuple(options.get(k, v) for k, v in zip(_FIELDS, state.current))
        core._rsi_limits_pending = {
            "tx": tx, "before": state.current, "target": target, "epoch": state.epoch,
            "undo": body["undo"], "written": False,
        }
        return {"ok": True, "target": list(target), "before": list(state.current), "epoch": state.epoch}

    if pending is None and step == "abort":
        return state.handle(core, {"action": "status"})
    if (pending is None or pending["tx"] != tx or pending["epoch"] != state.epoch
            or pending["before"] != state.current):
        raise Uncertain("unexpected limits transaction")
    if step == "install":
        if pending["written"] or _settings(core.scheduler) != pending["before"]:
            raise Uncertain("unexpected scheduler change after prepare")
        try:
            state._write(pending["target"])
        except Exception:
            state._write(pending["before"])
            return {"ok": False, "code": "WRITE_REJECTED"}
        pending["written"] = True
        return {"ok": True, "target": list(_settings(core.scheduler))}
    if step == "abort":
        if pending["written"]:
            state._write(pending["before"])
    elif step == "commit":
        if not pending["written"] or _settings(core.scheduler) != pending["target"]:
            raise Uncertain("scheduler did not retain the prepared limits")
        if pending["undo"]:
            if not state.history or state.history.pop() != pending["target"]:
                raise Uncertain("wrong scheduler rollback target")
        else:
            state.history.append(state.current)
        state.current = pending["target"]
        state.metrics = _Metrics()
        state.epoch += 1
    else:
        raise Uncertain("unexpected limits phase")
    core._rsi_limits_pending = None
    return state.handle(core, {"action": "status"})


async def change(group, action, options):
    tx = uuid.uuid4().hex

    async def send(step, **extra):
        replies = await group._call("limits", step, {"tx": tx, **extra})
        return [row["result"] for row in replies]

    prepared = await send("prepare", options=options, undo=action == "rollback")
    agreed = all(p.get("ok") is True and p == prepared[0] for p in prepared)
    if agreed:
        installed = await send("install")
        agreed = all(r.get("ok") is True and r["target"] == prepared[0]["target"] for r in installed)
    if not agreed:
        restored = group.consensus(await send("abort"))
        if not restored["ok"] or not restored["drained"] or restored["epoch"] != options["expected_epoch"]:
            raise Uncertain("failed to restore the original group limits")
        raise Refused("one or more EngineCores declined the limits change")
    committed = group.consensus(await send("commit"))
    if (not committed["ok"] or not committed["drained"]
            or [committed[k] for k in _FIELDS] != prepared[0]["target"]
            or committed["epoch"] != options["expected_epoch"] + 1):
        raise Uncertain("scheduler commit could not be verified across the DP group")
    return committed

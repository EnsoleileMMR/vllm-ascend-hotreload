"""Bridge the all-frontend fence to exactly one engine transaction coordinator."""

from .planner import Rejected
from .profile import lifecycle_blocker


def is_engine_spec(spec):
    return isinstance(spec, dict) and not str(spec.get("site", "")).startswith("api.")


def supported(spec):
    """Every member must be owned by the all-core adapter. A leader cannot patch other API processes."""
    from ..live.transaction import Refused, _spec
    from .desired import unpack
    try:
        entries = unpack(_spec(spec))
    except Refused:
        return False
    for entry in entries:
        if entry["kind"] == "scheduler":
            if "kv_allocatable_blocks" in entry["limits"]:
                return False
        elif entry["site"].startswith(("api.", "engine.", "scheduler.")):
            return False
    return True


class EnginePeer:
    """Only the deterministic leader receives these calls.

    The inner gate belongs to the engine controller. Releasing that gate never
    opens an ASGI server, which has its own fence on every frontend.
    """

    def __init__(self, client, info):
        import os
        from .pd_transfer import PEER_ENV
        from ..live.control import Controller
        from ..live.plugin import Gate
        from .collectives import AllCores
        self.control = Controller(client, Gate(), group=AllCores(client, info["topology"]))
        self.peer = os.getenv(PEER_ENV) if info.get("features", {}).get("paired") else None
        self.role = (info.get("connector") or {}).get("role")

    async def step(self, body):
        from .pd_probe import step
        from ..live.transaction import Refused
        c = self.control
        if not self.peer or c.quarantined or c.lock.locked():
            return {"code": "PAIR_UNAVAILABLE"}
        async with c.lock:
            try:
                return {"code": "OK", "value": await step(c, self.role, body)}
            except Refused:
                return {"code": "REJECTED"}
            except Exception:
                # Transfer metadata is privileged and must never enter a receipt.
                return {"code": "RECOVERY_REQUIRED"}

    async def read(self, operation, body):
        from ..live.transaction import ranks, sched, Refused, Uncertain
        c = self.control
        if c.quarantined or c.lock.locked():
            return {"code": "RECOVERY_REQUIRED" if c.quarantined else "BUSY"}
        blocker = await lifecycle_blocker(c.client)
        if blocker:
            return {"code": "BUSY", "reason": blocker}
        try:
            if operation == "source_targets":
                from .source import worker_targets
                rows = await ranks(c, "source_targets", body)
                return worker_targets(rows)
            if operation == "sites":
                status, data = await c.handle("sites", body)
                return {"code": "OK" if status == 200 else "REJECTED",
                        "ranks": data.get("ranks", []), "cores": c.group.identity(),
                        "reason": data.get("reason")}
            if operation != "plan":
                return {"code": "INVALID_ACTION"}
            if not supported(body):
                return {"code": "UNSUPPORTED", "reason": "each change must target Workers or group scheduler limits"}
            await sched(c)
            status, data = await c.handle("plan", body)
            if status != 200:
                return data
            return {"code": "OK", "plan": {**data["plan"], "scope": "engine_group",
                    "cores": c.group.identity(), "engine_revision": c.epoch}}
        except (Refused, Uncertain) as exc:
            return {"code": "UNSUPPORTED", "reason": str(exc)}

    async def write(self, operation, request):
        c = self.control
        if operation not in ("apply", "trial", "rollback"):
            raise Rejected("INVALID_ACTION", "unexpected engine operation")
        if not c.group.owners or (operation != "rollback" and not is_engine_spec(request)):
            raise Rejected("REJECTED", "no previous core discovery or wrong group")
        local = {**request, "instance": c.instance, "expected_epoch": c.epoch}
        expected = c.epoch + int(operation != "trial")
        lease = local.pop("_paired", None)
        if bool(lease) != bool(self.peer):
            raise Rejected("REJECTED", "missing or unexpected peer lease")
        if self.peer:
            from .pd_control import remote_step
            from .pd_probe import PairedProbe
            if lease["link"]["role"] != self.role:
                raise Rejected("REJECTED", "wrong P/D role")
            ready = await self.step({"step": "ready"})
            if ready.get("code") != "OK" or ready.get("value", {}).get("idle") is not True:
                return {"code": "BUSY", "reason": "local KV transfers are still pending"}
            c.pair_probe = PairedProbe(c, lease["link"], lambda b: remote_step(self.peer, lease["tx"], b),
                                       previous=lease.get("previous"))
        try:
            _, result = await c.handle(operation, local)
        finally:
            c.pair_probe = None
        if (c.quarantined or not c.gate.open or result.get("instance") != c.instance
                or result.get("request_id") != local["request_id"]):
            return {"code": "RECOVERY_REQUIRED"}
        if result["code"] in ("BUSY", "REJECTED"):
            return result
        want = {"apply": "COMMITTED", "trial": "TRIAL_RESTORED", "rollback": "ROLLED_BACK"}[operation]
        if (result["code"] != want or result.get("epoch") != expected
                or (operation == "trial" and not result.get("baseline_restored"))):
            return {"code": "RECOVERY_REQUIRED"}
        return {**result, "cores": c.group.identity()}


async def lead(group, operation, body, *, write=False):
    from .ipc import call
    # An API process is never implicitly replaced mid-transaction.
    path, state = min(group.members, key=lambda entry: entry[1]["instance"])
    msg = {"action": "engine_write" if write else "engine_read", "instance": state["instance"],
           "body": {"operation": operation, "request": body, "tx": group.tx}}
    return await call(path, msg, timeout=1500)


async def execute(group, action, body, decide):
    """Public admission stays closed until the engine and all entrypoints agree."""
    undo = action == "rollback"
    revision = group.state["revision"]
    record = group.state["publications"]
    spec = record[-1]["spec"] if undo else {k: v for k, v in body.items()
                                          if k in ("kind", "site", "variant", "limits", "targets", "changes")}
    if not group.engines:
        raise Rejected("UNSUPPORTED", "group engine adapter unavailable")
    base = {"instance": group.state["instance"], "epoch": revision,
            "request_id": body["request_id"], "members": len(group.members)}
    companion = getattr(group, "companion", None)
    try:
        await group.phase("fence", epoch=revision, policy=body["on_busy"])
        await group.phase("engine_prepare", spec=spec, undo=undo, target=body.get("target_request_id"))
        if companion:
            await companion.reserve(group, body["on_busy"])
            body = {**body, "_paired": {"tx": group.tx, "link": group.link,
                                        "previous": getattr(group, "previous_pd", None)}}
    except Rejected as exc:
        await group.phase("cancel")
        return {**base, "code": "BUSY" if exc.code == "BUSY" else "REJECTED", "reason": str(exc)}
    # Persist the participant set before the only message that may change Workers.
    decision = {"phase": "engine_dispatch", "tx": group.tx, "operation": action,
                "members": [s["instance"] for _, s in group.members]}
    decide(decision)
    result = await lead(group, action, body, write=True)
    if result["code"] in ("BUSY", "REJECTED"):
        if companion:
            await companion.release(group)
        await group.phase("cancel")
        return {**base, "code": result["code"], "reason": result.get("reason"), "engine": result}
    want = {"apply": "COMMITTED", "trial": "TRIAL_RESTORED", "rollback": "ROLLED_BACK"}[action]
    if (result["code"] != want or result.get("request_id") != body["request_id"]
            or (action == "trial" and not result.get("baseline_restored"))):
        return {**base, "code": "RECOVERY_REQUIRED"}
    trial = action == "trial"
    target = revision + int(not trial)
    if body.get("benchmark"):
        from .evaluator import confirmed_group
        if not confirmed_group(result.get("benchmark"), body["benchmark"], group.state["topology"]["dp"]):
            return {**base, "code": "RECOVERY_REQUIRED"}
    if "logprob_ref" in body:
        from .reference import confirmed as confirm_reference
        if not confirm_reference(body["logprob_ref"], result.get("logprob", {}), action,
                                 group.state["topology"]["dp"]):
            return {**base, "code": "RECOVERY_REQUIRED"}
    if companion:
        from .pd_probe import confirmed
        if not confirmed(result.get("pd"), group.link, action, getattr(group, "previous_pd", None)):
            return {**base, "code": "RECOVERY_REQUIRED"}
    decide({**decision, "phase": "restored" if trial else "commit", "revision": target})
    try:
        members = await group.phase("engine_confirm", trial=trial, request_id=body["request_id"])
        if any(m.get("epoch") != target for m in members):
            return {**base, "code": "RECOVERY_REQUIRED"}
        if companion:
            await companion.release(group)
        await group.phase("release")
    except Rejected:
        return {**base, "code": "RECOVERY_REQUIRED"}
    return {**base, "epoch": target, "code": want, "baseline_restored": trial, "engine": result}

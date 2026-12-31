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
        from ..live.transaction import sched, Refused, Uncertain
        c = self.control
        if c.quarantined or c.lock.locked():
            return {"code": "RECOVERY_REQUIRED" if c.quarantined else "BUSY"}
        blocker = await lifecycle_blocker(c.client)
        if blocker:
            return {"code": "BUSY", "reason": blocker}
        try:
            if operation == "boot-check":
                from .boot import check
                return await check(c)
            if operation == "source_targets":
                from .source import engine_targets
                return await engine_targets(c, body)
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

    async def reference(self, request):
        """Called on the elected leader while all public ingress gates remain closed."""
        c = self.control
        if self.peer or c.history or c.epoch or request["expected_epoch"] != 0:
            return {"code": "REJECTED", "reason": "use a fresh, unpaired engine group"}
        _, result = await c.handle("restart-reference", {**request, "instance": c.instance})
        if (c.quarantined or not c.gate.open or result.get("instance") != c.instance
                or result.get("request_id") != request["request_id"] or result.get("epoch") != 0):
            return {"code": "RECOVERY_REQUIRED"}
        return {**result, "cores": c.group.identity()}

    async def finalize(self, rid):
        from ..live.transaction import finish_group
        result = await finish_group(self.control, rid)
        return {**result, "cores": self.control.group.identity()}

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
        if (result.get("code") == "VERIFIED_PENDING" and c.pending_publication and operation == "apply"
                and not c.gate.open and not c.quarantined and result.get("instance") == c.instance
                and result["request_id"] == request["request_id"] and result["epoch"] == expected-1):
            return {**result, "cores": c.group.identity()}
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


async def reference(group, body, decide):
    """No publication, no epoch increment. Require all ranks before releasing the fence."""
    from .restart_reference import confirmed
    base = {"instance": group.state["instance"], "epoch": 0, "request_id": body["request_id"]}
    if (not group.engines or group.state["revision"] or group.state["publications"]
            or not getattr(group, "restart", {}).get("calibratable") or getattr(group, "companion", None)):
        raise Rejected("COLD_START_REQUIRED", "expected an independent cold engine group")
    try:
        await group.phase("fence", epoch=0, policy=body["on_busy"])
    except Rejected as exc:
        await group.phase("cancel")
        return {**base, "code": "BUSY" if exc.code == "BUSY" else "REJECTED", "reason": str(exc)}
    decide({"phase": "reference", "tx": group.tx, "members": [s["instance"] for _, s in group.members]})
    result = await lead(group, "restart-reference", body, write=True)
    if result.get("code") in ("REJECTED", "BUSY"):
        await group.phase("cancel")
        return {**base, "code": result["code"], "reason": result.get("reason")}
    layout = group.state["topology"]
    dp, width = layout["dp"], layout["tp"] * layout.get("pcp", 1)
    if (result.get("request_id") != body["request_id"] or result.get("epoch") != 0
            or not confirmed(result, group.restart)
            or result["evidence"].get("dp") != dp or result["evidence"].get("width") != width
            or result["evidence"]["tp"] != layout["tp"]
            or len(result.get("cores", [])) != dp):
        return {**base, "code": "RECOVERY_REQUIRED"}
    # Sampling never entered a publication phase. Cancel only releases an unchanged fence.
    await group.phase("cancel")
    return {**result, **base, "members": len(group.members)}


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
    delayed = bool(action == "apply" and record and group.state.get("history_policy") == "single")
    if (result["code"] != ("VERIFIED_PENDING" if delayed else want) or result.get("request_id") != body["request_id"]
            or (action == "trial" and not result.get("baseline_restored"))):
        return {**base, "code": "RECOVERY_REQUIRED"}
    trial = action == "trial"
    target = revision + int(not trial)
    verify = getattr(group, "verify_publication", None)
    validate = getattr(group, "verify_pending", verify) if delayed else verify
    if validate and not validate(result):
        return {**base, "code": "RECOVERY_REQUIRED"}
    if "workload" in body:
        from .workload import confirmed
        if not confirmed(body["workload"], result, action, group.state["topology"]["dp"],
                         body.get("expected_output"), body.get("benchmark", 0)):
            return {**base, "code": "RECOVERY_REQUIRED"}
    elif body.get("benchmark"):
        from .evaluator import confirmed_group
        if not confirmed_group(result.get("benchmark"), body["benchmark"], group.state["topology"]["dp"],
                               operator_only=result.get("operator_only"), unexercised=result.get("unexercised")):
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
        if len(members) != len(group.members) or any(
                m.get("epoch") != target or m.get("instance") != state["instance"] or m.get("tx") != group.tx
                or m.get("request_id") != body["request_id"] or m.get("phase") != ("restored" if trial else "committed")
                for m, (_, state) in zip(members, group.members)):
            return {**base, "code": "RECOVERY_REQUIRED"}
        if delayed:
            result = await lead(group, "engine_finalize", {"request_id": body["request_id"]}, write=True)
            if (result.get("code") != want or result.get("epoch") != target
                    or result.get("request_id") != body["request_id"] or verify and not verify(result)):
                return {**base, "code": "RECOVERY_REQUIRED"}
        if companion:
            await companion.release(group)
        await group.phase("release")
    except Rejected:
        return {**base, "code": "RECOVERY_REQUIRED"}
    return {**base, "epoch": target, "code": want, "baseline_restored": trial, "engine": result}

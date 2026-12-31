"""Coordinated admission and publication across local API processes.

A deployment with multiple ASGI entrypoints cannot be fenced by asking one
random frontend to pause its EngineCore. Freeze every local ingress first,
then run API canaries or delegate a single group transaction to one engine client.
"""

import asyncio
import uuid

from .planner import Rejected, digest
from .profile import lifecycle_blocker
from . import engine_group


def _check(predicate, reason):
    if not predicate:
        raise Rejected("REJECTED", reason)


class ApiMember:
    """Phase machine owned by one frontend's event loop."""

    def __init__(self, client, gate, instance, *, peer=None):
        self.client = client
        self.peer = peer
        self.gate = gate
        self.instance = instance
        self.epoch = 0
        self.lock = asyncio.Lock()
        self.active = None
        self.publications = []
        from ..live.definition_history import configured
        self.history_policy = configured()
        self.previous_definition = None
        self.rollback_consumed = False
        self.tx = None
        self.phase = "ready"
        self._cache = {}
        self._last = None
        self._retired = set()

    @property
    def record(self):
        return self.publications[-1] if self.publications else None

    @property
    def rollback_target(self):
        return self.record["request_id"] if self.record and not self.rollback_consumed else None

    def _record_decision(self, request_id):
        from ..live.definition_history import whole
        single = self.history_policy == "single"
        if self.undo:
            self.publications.pop()
            if single and self.previous_definition is not None:
                self.publications.append(self.previous_definition)
                self.previous_definition = None
        else:
            if single and whole(self.spec):
                self.previous_definition = self.record
                self.publications.clear()
            self.publications.append({"spec": self.spec, "request_id": request_id})
        self.rollback_consumed = single and self.undo
        self.epoch += 1

    def _check_extension(self):
        if self.record is not None:
            _check(self.active is None and not self.peer.peer and engine_group.is_engine_spec(self.record["spec"]),
                   "rollback the active API or paired publication first")

    def _check_leader(self):
        # Only the elected ingress owns the live engine coordinator. Every
        # ingress stores the ordered published specs and compares them at discovery.
        held = [{"spec": spec, "request_id": rid} for rid, spec in self.peer.control.history]
        from ..live.definition_history import target
        _check(held == self.publications and self.history_policy == self.peer.control.history_policy
               and target(self.peer.control) == self.rollback_target, "leader does not own the published engine history")

    def snapshot(self):
        from .progress import snapshot as progress_snapshot
        from ..live.definition_history import whole
        extra = dict(history_policy=self.history_policy)
        if self.history_policy == "single":
            extra["rollback_depth"] = int(bool(self.rollback_target))
            if self.record and whole(self.record["spec"]):
                extra["active_definition"] = self.record["request_id"]
                extra["active_lineage"] = [x["spec"]["variant"] for x in (self.previous_definition, self.record) if x]
        return {
            "operation": progress_snapshot(getattr(self.peer, "control", None)),
            "code": "API_ONLY" if self.tx is None else "BUSY", "instance": self.instance,
            "revision": self.epoch, "requests": self.gate.requests,
            "admission": self.gate.snapshot(),
            "engine_adapter": self.peer is not None,
            "publications": list(self.publications),
            "rollback_target": self.rollback_target, **extra,
        }

    def _plan(self, spec):
        from ..live import host
        from ..live.transaction import Refused, _spec
        _check(type(spec) is dict, "expected a candidate")
        try:
            _spec(spec)
            _check(spec.get("site", "").startswith("api."), "this group supports API sites only")
            plan = host.plan(self, spec)
        except Refused as exc:
            raise Rejected("REJECTED", str(exc)) from exc
        return {**plan, "scope": "frontend_group"}

    async def handle(self, action, body):
        from ..live import host
        from .source import frontend_targets
        if self.lock.locked():
            return {"code": "BUSY"}
        async with self.lock:
            try:
                if action == "api_phase":
                    return await self._phase(body)
                if action == "pd_step" and self.peer:
                    _check(self.tx == body["tx"] and self.phase == "fenced" and not self.gate.open,
                           "missing P/D verification lease")
                    return await self.peer.step(body["request"])
                if action == "engine_write" and self.peer:
                    if body["operation"] == "engine_finalize":
                        rid = body["request"]["request_id"]
                        _check(self.tx == body["tx"] and self.phase == "committed" and not self.gate.open
                               and not self.undo and self.rollback_target == rid, "missing frontend commit")
                        result = await self.peer.finalize(rid)
                        if result["code"] == "COMMITTED":
                            self._check_leader()
                        return result
                    if body["operation"] == "agent_worker":
                        _check(self.tx == body["tx"] and self.phase == "fenced" and not self.gate.open,
                               "missing Agent action fence")
                        self._check_leader()
                        c = self.peer.control
                        self.phase = "engine_running"
                        _, result = await c.handle("agent_worker", {
                            **body["request"], "instance": c.instance, "expected_epoch": c.epoch})
                        if result["code"] in ("WORKER_ACTION_RETURNED", "REJECTED", "BUSY") and c.gate.open:
                            self.phase = "fenced"
                        return result
                    if body["operation"] == "restart-reference":
                        _check(self.tx == body["tx"] and self.phase == "fenced" and not self.gate.open
                               and not self.record and not self.epoch, "cold reference requires a fresh fenced group")
                        self._check_leader()
                        self.phase = "sampling"
                        sample = await self.peer.reference(body["request"])
                        if sample["code"] in ("REFERENCE", "BUSY", "REJECTED"):
                            self.phase = "fenced"
                        return sample
                    _check(self.tx == body["tx"] and self.phase == "engine_prepared", "missing group fence")
                    self._check_leader()
                    request = body["request"]
                    _check(request.get("_paired", {}).get("tx", self.tx) == self.tx, "different peer transaction")
                    _check(request["expected_epoch"] == self.epoch and (
                        (self.undo and body["operation"] == "rollback"
                         and request["target_request_id"] == self.record["request_id"])
                        or (not self.undo and body["operation"] in ("apply", "trial")
                            and all(request.get(k) == v for k, v in self.spec.items()))), "wrong prepared change")
                    self.phase = "engine_running"
                    result = await self.peer.write(body["operation"], request)
                    if result["code"] != "RECOVERY_REQUIRED":
                        self.phase = ("engine_prepared" if result["code"] in ("REJECTED", "BUSY")
                                      else "engine_verified")
                    return result
                _check(self.tx is None, "transaction pending")
                if action == "engine_read" and self.peer:
                    if body["operation"] == "plan":
                        self._check_extension()
                        self._check_leader()
                    return await self.peer.read(body["operation"], body["request"])
                if action == "sites":
                    keys = {k: v.describe() for k, v in host.discover(self.client).items()
                            if k.startswith(body.get("prefix", "")) and k > body.get("after", "")}
                    return {"code": "OK", "api": keys}
                if action == "source_targets":
                    return {"code": "OK", **frontend_targets(self.client, body)}
                if action == "plan":
                    _check(self.record is None, "a group publication is already active")
                    return {"code": "OK", "plan": self._plan(body)}
                return {"code": "UNSUPPORTED"}
            except Rejected as exc:
                return {"code": exc.code, "reason": str(exc)}

    async def _canary(self):
        from vllm import SamplingParams
        from ..live.transaction import _answer
        params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True, logprobs=3)
        last = None
        async for item in self.client.generate(
            {"prompt_token_ids": [101, 103, 109, 117, 131, 146, 158, 167]},
            params, "rsi-api-" + uuid.uuid4().hex,
        ):
            last = item
        return digest(_answer(last, 3))

    async def _verify(self, *, expect_bound):
        before = self.binding.calls
        value = await asyncio.wait_for(self._canary(), 120)
        stats = self.binding.stats()
        _check(value == self.reference, "API canary tokens or probabilities changed")
        if expect_bound:
            _check(stats["current"] and not stats["errors"] and stats["calls"] > before,
                   "API candidate was not reached or failed")
        else:
            _check(not self.binding.installed and self.binding.target.method == self.binding.old,
                   "original method is not the current owner")
        return {"output": value, "calls": self.binding.calls - before}

    async def _phase(self, b):
        from ..live import host, packages
        from ..live.sites import python_binding
        tx, step = b["tx"], b["step"]
        fingerprint = digest(b)
        if self._last == (tx, step, fingerprint):
            return {"code": "OK", "replayed": True}
        if self.tx == tx and step in self._cache:
            old, result = self._cache[step]
            _check(fingerprint == old, "phase identity conflict")
            return result
        result = {"code": "OK"}
        if step == "fence":
            _check(self.tx is None and self.phase == "ready" and self.epoch == b["epoch"], "stale or busy")
            _check(tx not in self._retired, "retired transaction")
            if b["policy"] == "refuse" and (self.gate.requests or self.client.get_num_unfinished_requests()):
                return {"code": "BUSY"}
            self.tx = tx
            self.phase = "fenced"
            self.gate.open = False
            self.binding = None
            self._cache = {}
            try:
                await asyncio.wait_for(self.gate.idle.wait(), 60)
            except asyncio.TimeoutError as exc:
                raise Rejected("BUSY", "timed out draining an API") from exc
            _check(not self.client.get_num_unfinished_requests(), "engine requests are still in flight")
            blocker = await lifecycle_blocker(self.client)
            if blocker:
                raise Rejected("BUSY", blocker)
            _check(not await self.client.is_paused(), "another owner paused the engine")
        elif step == "cancel" and self.tx is None:
            # A refused fence is already open and must not release a different transaction.
            self._last = (tx, step, fingerprint)
            self._retired.add(tx)
            return result
        else:
            _check(self.tx == tx, "foreign transaction")
            if step == "engine_prepare":
                _check(self.peer is not None and self.phase == "fenced", "no group adapter or fence")
                self.undo = b["undo"]
                self.spec = b["spec"]
                _check(engine_group.supported(self.spec), "unsupported or incomplete group change")
                if self.undo:
                    _check(self.rollback_target and self.record == {"spec": self.spec, "request_id": b["target"]},
                           "different group rollback target")
                else:
                    self._check_extension()
                self.phase = "engine_prepared"
            elif step == "engine_confirm":
                _check(self.phase in ("engine_prepared", "engine_verified"), "group change not prepared")
                if not b["trial"]:
                    self._record_decision(b["request_id"])
                self.phase = "restored" if b["trial"] else "committed"
                result.update(epoch=self.epoch, instance=self.instance, tx=tx,
                              request_id=b["request_id"], phase=self.phase)
            elif step == "prepare":
                _check(self.phase == "fenced", "not fenced")
                self.undo = b["undo"]
                self.spec = b["spec"]
                if self.undo:
                    _check(self.record is not None and self.record["request_id"] == b["target"]
                           and self.record["spec"] == self.spec, "unexpected rollback target")
                    self.binding = self.active
                    _check(self.binding.stats()["current"], "published binding drift")
                else:
                    _check(self.active is None, "API binding already active")
                    self._plan(self.spec)
                    site, variant = self.spec["site"], self.spec["variant"]
                    target = host.discover(self.client)[site]
                    if variant == "observe":
                        self.binding = python_binding(target, site, variant)
                    else:
                        self.binding = packages.build("python", site, variant, target)
                self.reference = await asyncio.wait_for(self._canary(), 120)
                self.phase = "prepared"
                result.update(digest=self.binding.digest, output=self.reference)
            elif step == "install":
                _check(self.phase == "prepared", "not prepared")
                self.phase = "installing"
                self.binding.restore() if self.undo else self.binding.install()
                self.phase = "installed"
            elif step == "verify":
                _check(self.phase == "installed", "not installed")
                result.update(await self._verify(expect_bound=not self.undo))
                self.phase = "verified"
            elif step == "restore":
                _check(self.phase in ("prepared", "installing", "installed", "verified"), "cannot restore")
                if self.undo and not self.binding.installed:
                    self.binding.install()
                if not self.undo and self.binding.installed:
                    self.binding.restore()
                result.update(await self._verify(expect_bound=self.undo))
                self.phase = "restored"
            elif step == "commit":
                _check(self.phase == "verified", "commit before all verification")
                self.active = None if self.undo else self.binding
                self._record_decision(b["request_id"])
                self.phase = "committed"
                result["epoch"] = self.epoch
            elif step in ("cancel", "release"):
                safe = ("fenced", "prepared", "engine_prepared") if step == "cancel" else ("committed", "restored")
                _check(self.phase in safe, "cannot release an unconfirmed API mutation")
                self.phase = "ready"
                self.tx = self.binding = None
                self._last = (tx, step, fingerprint)
                self._retired.add(tx)
                self._cache.clear()
                self.gate.open = True
                return result
            else:
                return {"code": "INVALID_PHASE"}
        self._cache[step] = (fingerprint, result)
        return result


class FrontendGroup:
    """Stable participant set for a single operation. Durable decision precedes commit."""

    def __init__(self, members):
        self.members = members
        self.engines = all(state.get("engine_adapter") is True for _, state in members)
        first = members[0][1]
        shared = ("topology", "features", "revision", "rollback_target", "publications")
        _check(len(members) == first["topology"]["api"], "incomplete API registry")
        _check(all(s["code"] == "API_ONLY" and all(s[k] == first[k] for k in shared)
                   for _, s in members), "frontend state mismatch")
        ids = [s["instance"] for _, s in members]
        _check(len(set(ids)) == len(ids), "duplicate frontend identity")
        self.state = {k: first[k] for k in shared}
        for key in ("history_policy", "rollback_depth", "active_definition", "active_lineage"):
            _check(all(s.get(key) == first.get(key) for _, s in members), "frontend ownership mismatch")
            if key in first:
                self.state[key] = first[key]
        for key in ("startup_limits", "startup_settings"):
            _check(all(s.get(key, {}) == first.get(key, {}) for _, s in members), "frontend settings mismatch")
            self.state[key] = first.get(key, {})
        self.state.update(instance=digest(sorted(ids)), code="READY", scope="frontend_group",
                          requests=sum(s["requests"] for _, s in members))
        self.tx = uuid.uuid4().hex

    async def send(self, action, body):
        from .ipc import call
        return await asyncio.gather(*(call(path, {"action": action, "instance": state["instance"], "body": body},
                                           timeout=210) for path, state in self.members), return_exceptions=True)

    async def phase(self, step, **fields):
        rows = await self.send("api_phase", {"tx": self.tx, "step": step, **fields})
        if not all(isinstance(r, dict) for r in rows):
            raise ConnectionError(f"lost a participant during {step}")
        failure = next((x for x in rows if x["code"] != "OK"), None)
        if failure:
            raise Rejected(failure["code"], failure.get("reason", f"API {step} failed"))
        return rows

    async def read(self, action, body):
        if self.engines and (action == "boot-check" or (action == "plan" and engine_group.is_engine_spec(body))):
            return await engine_group.lead(self, action, body)
        rows = await self.send(action, body)
        if any(not isinstance(r, dict) for r in rows):
            return {"code": "UNAVAILABLE"}
        if action == "source_targets" and "file_hash" in body["identity"]:
            if not all(r.get("code") == "OK" and len(r.get("processes", [])) == 1 for r in rows):
                return {"code": "UNAVAILABLE"}
            # Process-local paths and PIDs are observations, not consensus fields.
            observations = [{**r["processes"][0], "index": i} for i, r in enumerate(rows)]
            rows = [{"code": "OK", "matches": [], "processes": observations}]
        if not all(r == rows[0] for r in rows):
            return {"code": "OWNER_MISMATCH"}
        if self.engines and action in ("sites", "source_targets") and rows[0]["code"] == "OK":
            result = await engine_group.lead(self, action, body)
            if result["code"] != "OK":
                return result
            if action == "source_targets":
                from .source import joined_targets
                return joined_targets(rows[0], result)
            return {**rows[0], **result}
        return rows[0]

    async def execute(self, action, body, decide):
        if action == "restart-reference":
            return await engine_group.reference(self, body, decide)
        undo = action == "rollback"
        spec = self.state["publications"][-1]["spec"] if undo else body
        if engine_group.is_engine_spec(spec):
            return await engine_group.execute(self, action, body, decide)
        rid = body["request_id"]
        modified = False
        decision = False
        result = {"instance": self.state["instance"], "epoch": self.state["revision"],
                  "request_id": rid, "members": len(self.members)}
        try:
            await self.phase("fence", epoch=self.state["revision"], policy=body["on_busy"])
            spec = (self.state["publications"][-1]["spec"] if undo else
                    {k: body[k] for k in ("kind", "site", "variant")})
            prepared = await self.phase("prepare", spec=spec, undo=undo, target=body.get("target_request_id"))
            _check(len({x["digest"] for x in prepared}) == 1, "different candidate digests")
            result["before"] = prepared
            modified = True
            await self.phase("install")
            result["after"] = await self.phase("verify")
            if action == "trial":
                result["restoration"] = await self.phase("restore")
                result.update(code="TRIAL_RESTORED", baseline_restored=True)
            else:
                decide({"phase": "commit", "tx": self.tx, "members": [s["instance"] for _, s in self.members]})
                decision = True
                commits = await self.phase("commit", request_id=rid)
                result["epoch"] += 1
                _check(all(x.get("epoch") == result["epoch"] for x in commits), "different member revisions")
                result["code"] = "ROLLED_BACK" if undo else "COMMITTED"
            decision = True
            await self.phase("release")
            return result
        except Rejected as exc:
            if decision:
                return {"code": "RECOVERY_REQUIRED"}
            try:
                if modified:
                    result["restoration"] = await self.phase("restore")
                await self.phase("release" if modified else "cancel")
            except Rejected:
                return {"code": "RECOVERY_REQUIRED"}
            return {**result, "code": "BUSY" if exc.code == "BUSY" else "REJECTED", "reason": str(exc)}

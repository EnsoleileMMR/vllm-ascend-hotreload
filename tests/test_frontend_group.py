"""All API frontends must agree before public traffic can see new Python code."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.plugin import Gate
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.frontends import ApiMember, FrontendGroup
from vllm_ascend_hotreload.managed.ipc import listen

SPEC = {"kind": "python", "site": "api.input_processor.assign_request_id", "variant": "observe"}


class Input:
    def assign_request_id(self, rid):
        return rid


class Client:
    def __init__(self):
        self.input_processor = Input()
        self.paused = self.wrong = False
        self.unfinished = 0
        self.probes = 0
        self.gates = []

    async def is_paused(self):
        return self.paused

    def get_num_unfinished_requests(self):
        return self.unfinished

    async def generate(self, prompt, params, rid):
        if any(gate.open for gate in self.gates):
            raise RuntimeError("a canary ran without global admission control")
        self.probes += 1
        self.input_processor.assign_request_id(rid)
        changed = "assign_request_id" in vars(self.input_processor)
        token = 9 if self.wrong and changed else 4
        lp = [{token: NS(logprob=-0.2, rank=1)}] * 3
        yield NS(finished=True, outputs=[NS(token_ids=[token]*3, logprobs=lp)])


@unittest.skipUnless(os.name == "posix", "Unix socket integration")
class Group(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full"))
        self.enterContext(patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.c = Controller(self.root)
        self.members = [ApiMember(Client(), Gate(), f"proc-{i}") for i in range(2)]
        self.count = 2
        self.trace = []

        def receiver(member):
            async def handle(msg):
                if msg["action"] == "snapshot":
                    return {**member.snapshot(), "topology": {"api": self.count, "dp": 2, "tp": 4},
                            "features": {"prefix_cache": True}}
                if msg["instance"] != member.instance:
                    return {"code": "STALE_INSTANCE"}
                self.trace.append((member.instance, msg["body"].get("step")))
                return await member.handle(msg["action"], msg["body"])
            return handle

        for i, member in enumerate(self.members):
            member.client.gates = [m.gate for m in self.members]
            server = await listen(self.root / f"api-{i}.sock", receiver(member))
            self.addAsyncCleanup(server.wait_closed)
            self.addCleanup(server.close)

    async def req(self, action, **data):
        return await self.c.handle({"action": action, **data})

    def assert_stable(self, epoch, active):
        for m in self.members:
            self.assertTrue(m.gate.open)
            self.assertEqual(m.phase, "ready")
            self.assertEqual(m.epoch, epoch)
            self.assertEqual("assign_request_id" in vars(m.client.input_processor), active)

    async def test_collective_trial_publish_and_undo(self):
        self.assertEqual((await self.req("status"))["code"], "API_ONLY")
        plan = await self.req("plan", spec=SPEC)
        self.assertEqual(plan["modify"], ["api:0", "api:1"])
        self.assertFalse(plan["invalidate_prefix_cache"])
        result = await self.req("trial", plan_id=plan["plan_id"], request_id="t")
        self.assertEqual(result["code"], "TRIAL_RESTORED", result)
        self.assert_stable(0, False)
        self.assertTrue(all(m.client.probes == 3 for m in self.members))
        order = [step for _, step in self.trace if step]
        self.assertLess(max(i for i, s in enumerate(order) if s == "prepare"), order.index("install"))
        self.assertLess(max(i for i, s in enumerate(order) if s == "restore"), order.index("release"))
        self.assertEqual((await self.req("apply", trial_id="t", request_id="p"))["code"], "COMMITTED")
        self.assert_stable(1, True)
        self.assertEqual((await self.req("rollback", to=0, request_id="undo"))["code"], "ROLLED_BACK")
        self.assert_stable(2, False)

    async def test_one_wrong_answer_reverts_every_member(self):
        self.members[1].client.wrong = True
        result = await self.req("apply", spec=SPEC, request_id="wrong")
        self.assertEqual(result["code"], "REJECTED", result)
        self.assertEqual(len(result["evidence"]["restoration"]), 2)
        self.assert_stable(0, False)

    async def test_changed_ownership_and_partial_registry(self):
        plan = await self.req("plan", spec=SPEC)
        self.count = 3
        result = await self.req("trial", plan_id=plan["plan_id"], request_id="missing")
        self.assertEqual(result["code"], "REJECTED")
        self.count = 2
        self.members[1].instance = "another"
        result = await self.req("trial", plan_id=plan["plan_id"], request_id="new")
        self.assertEqual(result["code"], "STALE_PLAN")
        self.assert_stable(0, False)

    async def test_busy_member_and_foreign_pause_cancel_other_fences(self):
        self.members[1].client.unfinished = 1
        result = await self.req("apply", spec=SPEC, request_id="busy")
        self.assertEqual(result["code"], "BUSY")
        self.assert_stable(0, False)
        self.members[1].client.unfinished = 0
        self.members[1].client.paused = True
        result = await self.req("apply", spec=SPEC, request_id="paused")
        self.assertEqual(result["code"], "REJECTED")
        self.assert_stable(0, False)

    async def test_lost_commit_acknowledgment_leaves_durable_decision(self):
        phase = FrontendGroup.phase

        async def drop(group, step, **fields):
            result = await phase(group, step, **fields)
            if step == "commit":
                raise ConnectionError("ack lost")
            return result

        with patch.object(FrontendGroup, "phase", drop):
            result = await self.req("apply", spec=SPEC, request_id="lost")
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertTrue(all(m.epoch == 1 and not m.gate.open for m in self.members))
        receipt = await self.req("receipt", request_id="lost")
        self.assertEqual(receipt["decision"]["phase"], "commit")
        self.assertEqual((await self.req("status"))["code"], "RECOVERY_REQUIRED")

    async def test_no_worker_write_via_api_adapter(self):
        result = await self.req("trial", spec={**SPEC, "site": "model.forward"}, request_id="wrong-scope")
        self.assertEqual(result["code"], "REJECTED")
        self.assert_stable(0, False)

    async def test_checkpoint_on_one_member_prevents_the_group_update(self):
        from unittest.mock import AsyncMock
        self.members[-1].client.checkpoint_state = AsyncMock(return_value=("restoring", None))
        result = await self.req("apply", spec=SPEC, request_id="foreign")
        self.assertEqual(result["code"], "BUSY")
        self.assertFalse(any(m.client.probes for m in self.members))
        self.assert_stable(0, False)

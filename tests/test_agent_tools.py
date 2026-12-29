"""Protocol 2 end-to-end tests with two real Python owners and CPU graph doubles."""
import asyncio
from unittest.mock import patch
import unittest
from uuid import uuid4

from . import test_active_transactions as fixture
from vllm_ascend_hotreload.tools import client
from vllm_ascend_hotreload.tools.protocol import SCHEMA


def request_set(*sizes):
    return {"schema": "hr.input/1", "sampling": {"temperature": 0, "seed": 7, "ignore_eos": True},
            "waves": [{"prompts": [[101, 195+i] for i in range(n)], "count": 2} for n in sizes]}


class Tools(unittest.IsolatedAsyncioTestCase):
    create = fixture.Transactions.create
    deploy = fixture.Transactions.deploy
    setUp = fixture.Transactions.setUp
    source = fixture.Transactions.source
    body = fixture.Transactions.body
    scheduler_case = fixture.Transactions.scheduler_case
    assert_clean = fixture.Transactions.assert_clean

    def serve(self, shapes=()):
        fixture.Transactions.service(self, shapes=shapes)
        self.inputs = request_set(*(shapes or (1,)))

        async def send(name, action, **kw):
            import json
            msg = json.loads(json.dumps(dict(action=action, **kw)))
            return json.loads(json.dumps(await self.svc.handle(msg)))

        self.enterContext(patch.object(client, "request", send))
        self.api = client.Client("dev", owner="a"*32)
        self.addAsyncCleanup(self.close_slot)

    async def close_slot(self):
        slot = getattr(self.control, "_candidate", None)
        if slot and slot.state == "CANDIDATE":
            await self.api.call("abort", tx_id=slot.tx_id)

    async def call(self, op, code, **data):
        result = await self.api.call(op, **data)
        self.assertEqual(result["code"], code, (op, str(result)[:1300], self.control.quarantined))
        self.assertEqual(result["schema"], SCHEMA)
        return result

    async def prepare(self, index):
        self.source(index)
        diff = await self.call("diff", "DIFF_READY")
        row = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        self.plan_id = row["plan_id"]
        base = await self.call("baseline", "BASELINE_RECORDED", plan_id=self.plan_id, inputs=self.inputs)
        self.baseline_id = base["baseline_id"]
        return row

    async def stage(self, index=1, lease_ms=5000):
        await self.prepare(index)
        previous = self.client.calls["generate"]
        reply = await self.call("apply", "CANDIDATE_INSTALLED", plan_id=self.plan_id, lease_ms=lease_ms)
        self.assertFalse(self.gate.open)
        self.assertEqual(previous, self.client.calls["generate"])
        self.tx = reply["tx_id"]
        return reply

    async def verify(self, graph=False):
        checks = ["binding", "graph" if graph else "execution", "ranks", "output"]
        observed = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=checks,
                                   baseline_id=self.baseline_id, inputs=self.inputs)
        self.assertTrue(observed["complete"], observed["missing"])
        self.assertTrue(all(o["result"] in ("HIT", "MATCH", "OBSERVED") for o in observed["observations"]))
        return observed

    async def publish(self, index=1, graph=False):
        await self.stage(index)
        await self.verify(graph)
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        count = self.client.calls["generate"]
        row = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual(self.client.calls["generate"], count)
        self.assertTrue(self.gate.open)
        return row

    async def test_observe_off_and_abandon(self):
        self.serve()
        await self.call("last", "NO_REPORT")
        before = self.client.calls.copy()
        row = await self.call("collect", "OBSERVED", checks=["binding", "ranks", "resources"])
        self.assertEqual(row["cost"]["requests"], 0)
        self.assertEqual(before["pause"], self.client.calls["pause"])
        self.assertFalse(row["complete"])
        await self.stage()
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        r = await self.verify()
        current = self.client.calls.copy()
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("no Worker RPC")):
            self.assertEqual((await self.call("last", "LAST_REPORT"))["report"]["evidence_id"], r["evidence_id"])
            saved = await self.call("recorded", "RECORDED", checks=["output"], evidence_id=r["evidence_id"])
            self.assertTrue(saved["still_applicable"])
        self.assertEqual(self.client.calls, current)
        row = await self.call("abort", "ABORTED", tx_id=self.tx)
        self.assertTrue(row["integrity"]["restored"])
        self.assertTrue(self.gate.open)
        self.assertEqual(self.control.epoch, 0)

    async def test_parent_is_preserved(self):
        self.serve()
        await self.publish()
        await self.publish(2)
        pre = await self.call("rollback.info", "RECOVERY_INFO")
        await self.stage(3)
        await self.call("abort", "ABORTED", tx_id=self.tx)
        post = await self.call("rollback.preflight", "PREFLIGHT")
        self.assertEqual(post["parent_id"], pre["parent_id"])
        self.assertEqual(post["depth"], 1)
        await self.call("rollback.execute", "STALE_PARENT", parent_id="wrong")
        await self.call("rollback.execute", "ROLLED_BACK", parent_id=pre["parent_id"])
        self.assertEqual(self.control.active_digest, pre["parent_id"])
        await self.call("rollback.execute", "NO_HISTORY")

    async def test_graph(self):
        self.serve((1, 2))
        await self.publish(graph=True)
        self.assertEqual([w.graphs.rebuilds for w in self.rows], [1, 1])
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertTrue(self.gate.open)
        self.assertEqual([w.graphs.rebuilds for w in self.rows], [2, 2])

    async def test_expiry_and_owner(self):
        self.serve()
        await self.stage(lease_ms=300)
        other = client.Client("dev", owner="b"*32)
        self.assertEqual((await other.call("abort", tx_id=self.tx))["code"], "NOT_OWNER")
        slot = self.control._candidate
        await asyncio.wait_for(asyncio.shield(slot.task), 3)
        result = await self.call("status", "STATUS", tx_id=self.tx)
        self.assertEqual(result["state"], "LEASE_EXPIRED")
        self.assertTrue(result["restored"])
        self.assertTrue(self.gate.open)

    async def test_idempotent_and_missing_target(self):
        self.serve()
        await self.stage()
        rid = uuid4().hex
        args = dict(tx_id=self.tx, inputs=self.inputs, checks=["execution"],
                    objects=["missing.site"], request_id=rid)
        before = self.client.calls["generate"]
        r = await self.call("collect", "OBSERVED", **args)
        self.assertFalse(r["complete"])
        self.assertTrue((await self.call("collect", "OBSERVED", **args))["replayed"])
        await self.call("collect", "REQUEST_CONFLICT", **dict(args, objects=["another"]))
        self.assertEqual(self.client.calls["generate"], before+1)
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_real_miss_never_adds_a_request_or_changes_version(self):
        self.serve()
        await self.stage()
        count = self.client.calls["generate"]
        with patch.object(self.client.workers[0], "step", return_value=None):
            observed = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["execution", "output"],
                                       inputs=self.inputs, baseline_id=self.baseline_id)
        self.assertEqual(self.client.calls["generate"], count + 1)
        self.assertEqual({(x["rank"], x["result"]) for x in observed["observations"]
                          if x["check"] == "execution"}, {(0, "NOT_HIT"), (1, "HIT")})
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.verify()
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_contradiction_cannot_be_overwritten(self):
        self.serve()
        await self.stage()
        original = self.client.generate

        async def changed(*args, **kwargs):
            async for r in original(*args, **kwargs):
                r.outputs[0].token_ids[0] += 1
                yield r

        with patch.object(self.client, "generate", changed):
            obs = await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                                  baseline_id=self.baseline_id, inputs=self.inputs)
        self.assertEqual(obs["observations"][0]["result"], "OUTPUT_MISMATCH")
        self.assertFalse(self.gate.open)
        await self.verify()
        await self.call("commit", "CONSTRAINT_CONFLICT", tx_id=self.tx)
        self.assertFalse(self.gate.open)
        await self.call("abort", "ABORTED", tx_id=self.tx)

    async def test_unconfirmed_cleanup_isolated(self):
        self.serve()
        await self.stage()

        def lost(action, replies):
            if action == "tool-close":
                replies.pop()

        self.client.inject = lost
        await self.call("collect", "QUARANTINED", tx_id=self.tx, checks=["execution"], inputs=self.inputs)
        self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)

    async def test_no_hidden_parent_request_and_no_stale_plan(self):
        self.serve()
        self.source(1)
        diff = await self.call("diff", "DIFF_READY")
        res = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        await self.call("apply", "NO_BASELINE", plan_id=res["plan_id"])
        self.assertEqual(self.client.calls["generate"], 0)
        self.assertTrue(self.gate.open)
        self.source(2)
        await self.call("apply", "STALE_WORKSPACE", plan_id=res["plan_id"])

    async def test_live_stable_and_last_use_in_memory_code(self):
        self.serve()
        await self.publish()
        self.source(9)
        used = self.client.calls["generate"]
        active = await self.call("collect", "OBSERVED", checks=["binding", "execution", "output", "ranks"],
                                 inputs=self.inputs, baseline_id=self.baseline_id)
        self.assertTrue(active["complete"])
        self.assertEqual(used+1, self.client.calls["generate"])
        self.assertTrue((await self.call("last", "LAST_REPORT"))["tested_matches"])
        self.assertEqual((await self.call("rollback.status", "RECOVERY_STATUS"))["depth"], 1)
        recovered = await self.call("rollback.execute", "ROLLED_BACK", parent_id="base")
        self.assertEqual(len(recovered["integrity"]["participants"]), 2)
        self.assertTrue(recovered["integrity"]["restored"])


class Grammar(unittest.TestCase):
    def test_separate_v2_and_legacy_contracts(self):
        from vllm_ascend_hotreload.tools import cli
        from vllm_ascend_hotreload.tools.protocol import Invalid, validate
        for argv in (["verify"], ["verify", "--last"], ["rollback"], ["try"], ["reload"]):
            self.assertFalse(cli.selected(argv))
        for args, op in ((["verify", "--binding", "--ranks"], "collect"),
                         (["verify", "--last", "--protocol", "2"], "last"),
                         (["rollback", "--status"], "rollback.status"),
                         (["rollback", "--info"], "rollback.info"),
                         (["rollback", "--dry-run"], "rollback.preflight"),
                         (["rollback", "--parent-id", "base"], "rollback.execute")):
            self.assertTrue(cli.selected(args))
            self.assertEqual(cli.parse(args)[0], op)
        with self.assertRaises(Invalid):
            validate("collect", dict(checks=["kernel"]), envelope=False)
        with self.assertRaises(Invalid):
            validate("commit", dict(tx_id="t", passed=True), envelope=False)

"""Explicit parent sample reuse may avoid sampling, never execution evidence."""
import unittest
from copy import deepcopy
from unittest.mock import patch

from . import test_agent_tools as fixture
from vllm_ascend_hotreload.tools import cli, protocol
from vllm_ascend_hotreload.verifier import archive


class ParentSamples(unittest.IsolatedAsyncioTestCase):
    setUp = fixture.Tools.setUp
    create = fixture.Tools.create
    deploy = fixture.Tools.deploy
    source = fixture.Tools.source
    body = fixture.Tools.body
    scheduler_case = fixture.Tools.scheduler_case
    assert_clean = fixture.Tools.assert_clean
    serve = fixture.Tools.serve
    close_slot = fixture.Tools.close_slot
    call = fixture.Tools.call
    prepare = fixture.Tools.prepare
    stage = fixture.Tools.stage
    verify = fixture.Tools.verify
    publish = fixture.Tools.publish

    async def resolve(self, number):
        self.source(number)
        diff = await self.call("diff", "DIFF_READY")
        plan = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"])
        return plan["plan_id"]

    async def reuse(self, plan, status="BASELINE_REUSED", inputs=None):
        calls = self.client.calls.copy()
        row = await self.call("baseline", status, plan_id=plan, inputs=inputs or self.inputs, reuse=True)
        for key in ("pause", "resume", "generate", "tool-open", "tool-close"):
            self.assertEqual(calls[key], self.client.calls[key], key)
        self.assertTrue(self.gate.open)
        return row

    async def check_cycle(self, graph):
        self.serve((1, 2) if graph else ())
        plan = await self.resolve(1)
        await self.reuse(plan, "NO_BASELINE")
        first = await self.publish(1, graph=graph)
        before = await self.call("last", "LAST_REPORT")
        book = self.control._tool_evidence
        book.samples.clear()
        plan = await self.resolve(2)
        row = await self.reuse(plan)
        self.assertEqual(row["cost"]["requests"], 0)
        self.assertEqual(row["cost"]["admission_closed_ns"], 0)
        self.assertEqual(row["source_tx"], first["tx_id"])
        self.assertEqual(row["proof_id"], first["proof_id"])
        latest = await self.call("last", "LAST_REPORT")
        self.assertEqual(before["report"], latest["report"])
        self.baseline_id = row["baseline_id"]
        limit = book.reference(self.baseline_id)["expires"]
        installed = await self.call("apply", "CANDIDATE_INSTALLED", plan_id=plan, baseline_id=self.baseline_id)
        self.tx = installed["tx_id"]
        await self.call("commit", "EVIDENCE_REQUIRED", tx_id=self.tx)
        await self.verify(graph)
        if self.control._candidate.recheck:
            await self.call("collect", "OBSERVED", tx_id=self.tx, checks=["output"],
                            inputs=self.inputs, baseline_id=self.baseline_id)
        done = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual(self.control.receipts[done["tx_id"]][2]["before_source"], "verified_parent_reuse")
        third = await self.reuse(await self.resolve(3))
        self.assertEqual(book.reference(third["baseline_id"])["expires"], limit)
        self.assertEqual(third["source_tx"], self.tx)
        await self.call("rollback.execute", "ROLLED_BACK")
        self.assertIsNone(book.published_sample)
        await self.reuse(await self.resolve(4), "NO_BASELINE")

    async def test_eager(self):
        await self.check_cycle(False)

    async def test_graph(self):
        await self.check_cycle(True)

    async def test_changed_prompt_seed_and_expiry_never_fallback(self):
        self.serve()
        await self.publish()
        plan = await self.resolve(2)
        bad = deepcopy(self.inputs)
        bad["sampling"]["seed"] += 1
        await self.reuse(plan, "STALE_EVIDENCE", bad)
        bad = deepcopy(self.inputs)
        bad["waves"][0]["prompts"][0][0] += 1
        await self.reuse(plan, "STALE_EVIDENCE", bad)
        book = self.control._tool_evidence
        old = book.published_sample.read()
        with patch("vllm_ascend_hotreload.verifier.tools.monotonic", return_value=old["expires"]+1):
            await self.reuse(plan, "STALE_EVIDENCE")
        before = self.client.calls["generate"]
        await self.call("baseline", "BASELINE_RECORDED", plan_id=plan, inputs=self.inputs)
        self.assertGreater(self.client.calls["generate"], before)

    async def test_unconfirmed_or_replaced_source_does_not_grant_a_ticket(self):
        self.serve()
        await self.publish()
        plan = await self.resolve(2)
        book = self.control._tool_evidence
        saved = book.published_sample.read()
        old = set(book.samples)
        book.published_sample = archive.Record.seal(dict(saved, proof="missing"))
        await self.reuse(plan, "EVIDENCE_MISSING")
        book.published_sample = archive.Record.seal(dict(saved, current="changed"))
        await self.reuse(plan, "STALE_EVIDENCE")
        self.assertEqual(old, set(book.samples))

    def test_explicit_option_only(self):
        self.assertTrue(cli.selected(["verify", "--reuse"]))
        action, data = cli.parse(["verify", "--baseline", "--reuse", "--plan", "a"])
        self.assertEqual((action, data["reuse"]), ("baseline", True))
        with self.assertRaises(protocol.Invalid):
            protocol.validate("collect", dict(reuse=True, request_id="q", checks=["binding"]))
        with self.assertRaises(protocol.Invalid):
            protocol.validate("baseline", dict(reuse=1, request_id="q", plan_id="p", inputs=fixture.request_set(1)))
        self.assertEqual(protocol.exit_code(protocol.result("baseline", "BASELINE_REUSED")), 0)

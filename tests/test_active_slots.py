"""Check individual and grouped slots through the transaction state machine."""
import os
import unittest
from unittest.mock import patch

from . import test_live_transaction as fixtures
from vllm_ascend_hotreload.verifier import active


class Slots(unittest.IsolatedAsyncioTestCase):
    create = fixtures.Transactions.create
    body = fixtures.Transactions.body
    apply = fixtures.Transactions.apply
    undo = fixtures.Transactions.undo

    def setUp(self):
        fixtures.Transactions.setUp(self)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session",
                                     ASCEND_HOTRELOAD_VERIFICATION="light", ASCEND_HOTRELOAD_HISTORY="single"))
        self.enterContext(patch.object(fixtures.torch.npu, "is_current_stream_capturing", return_value=False))
        self.create(shapes=())
        for rank in self.client.workers:
            runner = rank.model_runner
            runner.sample = lambda x: x
            rank.participant = fixtures.worker.Participant(rank)
            step = rank.step

            def sample_step(index, step=step, runner=runner):
                step(runner.sample(index))

            rank.step = sample_step
        self.sample = dict(fixtures.CODE, site="runner.sample")

    async def inspect(self, count):
        c = self.control
        result = await active.verify(c, detail=True)
        self.assertEqual(result["code"], "PASS", (c.light_archive.issue, result.get("report", {}).get("reason")))
        self.assertEqual(len(result["report"]["evidence"]["execution"]), count * 2)
        self.assertTrue(self.gate.open)

    async def test_previous_receiver_survives_new_slot_and_rollback(self):
        status, first = await self.apply("one", self.sample)
        self.assertEqual(status, 200, str(first)[:500])
        await self.inspect(1)
        status, second = await self.apply("two", fixtures.CODE)
        self.assertEqual(status, 200, str(second)[:500])
        await self.inspect(2)
        r, result = await self.undo("back", "two")
        self.assertEqual(r, 200, str(result)[:500])
        await self.inspect(1)

    async def test_grouped_trial_does_not_confirm_a_publication(self):
        both = {"kind": "batch", "changes": [fixtures.CODE, self.sample]}
        status, result = await self.control.handle("trial", self.body("both", both))
        self.assertEqual(status, 200, result.get("reason"))
        self.assertEqual(result["code"], "TRIAL_RESTORED")
        self.assertTrue(all(s["before_source"] == "verified_trial" for s in result["restoration"]["steps"]))
        doc = self.control.light_archive.read(self.control)
        self.assertEqual(doc["basis"], "repeatability")
        self.assertEqual(list(doc["recipes"]), ["base"])
        self.assertFalse(any(row["slots"] for row in doc["facts"]))
        self.assertIsNone(self.control.light_archive.pair[1])
        self.assertIsNone(doc["version"]["rollback_target"])
        self.assertFalse(self.control.history)
        self.assertFalse(active.last(self.control)["tested_matches"])
        self.assertFalse(self.control.light_points)

    async def test_grouped_slots_share_one_trusted_request(self):
        both = {"kind": "batch", "changes": [fixtures.CODE, self.sample]}
        status, result = await self.apply("both", both)
        self.assertEqual(status, 200, result.get("reason"))
        self.assertTrue(active.last(self.control)["tested_matches"])
        await self.inspect(2)
        recent = active.last(self.control)["report"]
        self.assertEqual(recent["requested_prompts"], 1 if recent["cleanup"] == "identity_verified" else 2)
        if hasattr(__import__("sys"), "monitoring"):
            self.assertEqual(recent["cleanup"], "identity_verified")
        status, result = await self.undo("undo", "both")
        self.assertEqual(status, 200, str(result)[:500])
        await self.inspect(0)

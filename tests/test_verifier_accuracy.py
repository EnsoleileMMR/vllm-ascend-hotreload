"""FULL tolerance is local to the changed code. Undo is always exact."""
import copy
import json
import math
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from tests import test_live_transaction as fixture
from vllm_ascend_hotreload.verifier import accuracy, light, session
from vllm_ascend_hotreload.verifier.model import PASS, FAIL, INCONCLUSIVE, Policy, digest
from vllm_ascend_hotreload.verifier.numeric import Reference
from vllm_ascend_hotreload.verifier.workloads import Wave


class Comparison(unittest.TestCase):
    def test_reference_side_relative_error_and_zero(self):
        policy = Policy("tolerant", 0.125, 0.25)
        self.assertEqual(accuracy.numeric([0, 1], [-0.125, 1.375], policy)["status"], PASS)
        for value in (1.376, math.nan, math.inf, -math.inf):
            self.assertEqual(accuracy.numeric([1], [value], policy)["status"], FAIL)
        self.assertEqual(accuracy.numeric([1], [], policy)["status"], INCONCLUSIVE)
        self.assertEqual(accuracy.numeric([0], [-0.126], policy)["status"], FAIL)
        self.assertFalse(accuracy.numeric([0], [0.125], policy)["exact_match"])

    def test_tokens_are_categorical_even_for_large_tolerances(self):
        policy = Policy("tolerant", 100)
        ref = [([4], [[(4, -1.0), (1, -2.0)]])]
        self.assertEqual(accuracy.compare_sequences(ref, [([4], [[(1, -1.5), (4, -1.1)]])], policy)["status"], PASS)
        for token in ([1], [4, 1]):
            self.assertEqual(accuracy.compare_sequences(ref, [(token, ref[0][1])], policy)["status"], FAIL)
        wrong = [([4], [[(4, -1.0), (3, -2.0)]])]
        self.assertEqual(accuracy.compare_sequences(ref, wrong, policy)["reason"], "SCORE_TOKEN_SET")

    def test_only_rank_requests_have_additional_assertions(self):
        logprob = NS(logprob=-1.0, rank=1)
        probe = NS(finished=True, outputs=[NS(token_ids=[4], logprobs=[{4: logprob}])])
        wave = Wave(((101,),), 1, True)
        before = light.sample([wave], [[light.answer(probe, 1, True)]])
        logprob.rank = 3
        changed = light.sample([wave], [[light.answer(probe, 1, True)]])
        self.assertEqual(before["tokens"], changed["tokens"])
        self.assertNotEqual(before["output"], changed["output"])
        self.assertEqual(light.answer(probe, 1, False), (4,))

    def reference(self, budget=8192):
        return Reference({"tx": "test", "layout": "layout", "policy": {
            "mode": "tolerant", "atol": .125, "rtol": .125, "max_reference_bytes": budget}})

    def test_per_step_alignment_and_budget(self):
        source = torch.tensor([[0., 1.], [2., 3.]])
        for bad, reason in ((source.flip(0), "LOGIT_MISMATCH"), (source.reshape(-1), "ROW_ALIGNMENT"),
                            (source * math.nan, "NONFINITE")):
            ref = self.reference()
            ref.observe(source)
            self.assertEqual(ref.freeze(["A"])["status"], PASS)
            ref.observe(bad)
            self.assertEqual(ref.compare(["B"])["reason"], reason)
        ref = self.reference(8)
        ref.observe(source)
        self.assertEqual(ref.freeze(["A"])["reason"], "NUMERIC_BUDGET")

    def test_chunked_fp32_clone_is_immutable(self):
        ref = self.reference()
        source = torch.zeros(200)
        ref.observe(source)
        record = ref.freeze(["before"])
        source[:] = 0.125
        ref.observe(source)
        result = ref.compare(["after"])
        self.assertEqual(record["reference"], digest(["before"]))
        self.assertEqual(result["elements"], 200)
        self.assertEqual(result["max_abs"], 0.125)
        self.assertEqual(result["status"], PASS)


class TolerantTransactions(unittest.IsolatedAsyncioTestCase):
    create = fixture.Transactions.create
    body = fixture.Transactions.body
    apply = fixture.Transactions.apply
    undo = fixture.Transactions.undo
    assert_clean = fixture.Transactions.assert_clean

    def setUp(self):
        fixture.Transactions.setUp(self)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFIER=json.dumps(
            {"accuracy": {"mode": "tolerant", "atol": 3.0}})))

    async def test_worker_summary_and_rollback(self):
        # The fixture deliberately changes 1,2,3 to 0,0,0 at an exact test boundary.
        status, applied = await self.apply(variant="zero_test")
        self.assertEqual(status, 200, str(applied)[:600])
        self.assertTrue(session.confirm(applied))
        self.assertFalse(applied["validation"]["exact_match"])
        self.assertEqual(applied["after"]["numeric"][0]["max_abs"], 3.)
        self.assertTrue(all(r.participant._numeric_reference is None for r in self.client.workers))
        changed = copy.deepcopy(applied)
        changed["after"]["numeric"][1]["status"] = "FAIL"
        self.assertFalse(session.confirm(changed))
        status, restored = await self.undo()
        self.assertEqual(status, 200, str(restored)[:700])
        self.assertEqual(restored["after"]["logits"], applied["before"]["logits"])
        self.assertFalse(self.control.full_points)
        self.assert_clean()

    async def test_one_bad_rank_or_missing_row_never_commits(self):
        for bad in ("status", "rows", "rank", "reference", "window"):
            self.create()

            def tamper(action, rows):
                if action == "scores" and self.client.calls[action] == 2:
                    rows[1]["numeric"][bad] = -1
            self.client.inject = tamper
            if bad == "rank":
                # Receiver identity comes from the outer RPC, never an inner rank label.
                self.assertEqual((await self.control.handle("trial", self.body(variant="zero_test")))[0], 200)
            else:
                status, result = await self.apply(variant="zero_test")
                self.assertEqual(status, 409, (bad, str(result)[:350]))
                self.assertTrue(result["baseline_restored"])
            self.assert_clean()

    async def test_every_trial_freezes_a_new_local_reference(self):
        keys = []
        for i in range(2):
            status, result = await self.control.handle("trial", self.body("trial" + str(i), variant="zero_test"))
            self.assertEqual(status, 200, str(result)[:800])
            self.assertTrue(session.confirm(result, trial=True))
            keys.append(result["after"]["numeric_window"])
            self.assert_clean()
        self.assertNotEqual(*keys)

    async def test_budget_refusal_before_first_mutation(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFIER=json.dumps(
                {"accuracy": {"mode": "tolerant", "max_reference_bytes": 4}})):
            status, result = await self.apply()
            self.assertEqual(status, 409, str(result)[:400])
        self.assertFalse(self.client.calls["install"])
        self.assertTrue(all(r.participant._numeric_reference is None for r in self.client.workers))
        self.assert_clean()

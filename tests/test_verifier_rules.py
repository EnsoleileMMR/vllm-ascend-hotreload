import copy
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.managed.planner import Plan, Rejected
from vllm_ascend_hotreload.verifier import Budget, EvidenceBundle, Policy, Verifier, VerificationPlan
from vllm_ascend_hotreload.verifier.model import PASS, FAIL, INCONCLUSIVE
from vllm_ascend_hotreload.verifier.report import audit, package, passed


class Rules(unittest.TestCase):
    def setUp(self):
        self.change = dict(tx="tx-1", parent="1", candidate="2", deployment={"model": "q", "tp": 2})
        self.rows = [dict(role="worker", rank=i, pid=100 + i, epoch=2, name="m.forward", kind="python",
                          sample="sample", generation=3) for i in range(2)]
        self.entries = [dict(key=["worker", i, "python", "m.forward", "sample"], pid=i+100, epoch=2, generation=3,
                             tx="tx-1", candidate="2", current=True, errors=0, delta=1, retired=0) for i in range(2)]
        sample = dict(output="out", logits=["a", "b"], tokens="ids", sample_scores="scores")
        self.reference = dict(expected=sample, actual=sample.copy())

    def proof(self):
        plan = Verifier.plan(self.change, self.rows)
        bundle = EvidenceBundle(plan.id, plan.tx, plan.candidate, tuple(self.entries))
        return package(plan, bundle, self.reference, clean=True)

    def test_serialized_replay_and_legacy_receipts(self):
        out = self.proof()
        self.assertTrue(passed(out))
        self.assertEqual(VerificationPlan.read(out["plan"]).id, out["plan_id"])
        self.assertEqual(audit({"code": "COMMITTED"})["status"], INCONCLUSIVE)
        out["evidence"]["records"][1]["delta"] = 0
        self.assertFalse(passed(out))
        self.assertEqual(audit(out)["reason"], "INCONSISTENT_REPORT")

    def test_plan_and_coverage(self):
        with self.assertRaises(ValueError):
            Verifier.plan(self.change, [])
        plan = Verifier.plan(self.change, self.rows)
        for alternative in (replace(plan, policy=Policy("tolerant", atol=1e-5)), replace(plan, parent="3"),
                            replace(plan, budget=Budget(tokens=1))):
            self.assertNotEqual(plan.id, alternative.id)
        with self.assertRaises(ValueError):
            replace(plan, version="2")
        entry = self.entries.pop()
        self.assertEqual(self.proof()["status"], INCONCLUSIVE)
        self.entries.extend([entry, entry])
        self.assertEqual(self.proof()["status"], FAIL)

    def test_stale_and_incomplete(self):
        for key, wrong in (("tx", "tx-2"), ("generation", 1), ("epoch", 1), ("pid", 104), ("candidate", "3"),
                           ("current", False), ("retired", 1), ("errors", 1), ("delta", 0)):
            with self.subTest(key=key), patch.dict(self.entries[0], {key: wrong}):
                self.assertEqual(self.proof()["status"], FAIL)
        self.entries[0].pop("retired")
        self.assertEqual(self.proof()["status"], INCONCLUSIVE)

    def test_wrong_kernel_warmup_and_wrong_parameter(self):
        self.rows[1].update(kind="triton", parameters={"BLOCK_SIZE": 128})
        launch = dict(site="dispatch:17", parameters={"BLOCK_SIZE": 128}, count=1, binary="jit", warmup=False)
        self.entries[1]["key"][2] = "triton"
        self.entries[1].update(launches=[launch], synchronized=True)
        self.assertTrue(passed(self.proof()))
        launch["warmup"] = True
        self.assertEqual(self.proof()["status"], INCONCLUSIVE)
        launch.update(warmup=False, parameters={"BLOCK_SIZE": 64})
        self.assertEqual(self.proof()["first_failure"]["reason"], "PARAMETER_MISMATCH")
        self.entries[1]["key"][3] = "sibling"
        self.assertEqual(self.proof()["status"], FAIL)

    def test_graph_replay_checks_full_descriptor(self):
        self.rows[0].update(kind="graph", graphs=["main:2", "aux:2"])
        self.entries[0]["key"][2] = "graph"
        self.entries[0].update(replay={"main:2": 2}, synchronized=True)
        self.assertEqual(self.proof()["status"], FAIL)
        self.entries[0]["replay"]["aux:2"] = 1
        self.assertTrue(passed(self.proof()))
        self.entries[0]["generation"] = 2
        self.assertFalse(passed(self.proof()))

    def test_policy_frozen_with_managed_plan(self):
        state = dict(topology={"tp": 2}, instance="svc", features={}, revision=1)
        spec = dict(kind="python", site="runner.sample", variant="observe")
        plan = Plan.create(state, spec, {**spec, "levels": ["L0"]}, "L1")
        self.assertEqual(plan.check(state, "L1"), spec)
        with patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFIER='{"accuracy":{"mode":"tolerant","atol":1e-6}}'):
            with self.assertRaisesRegex(Rejected, "policy"):
                plan.check(state, "L1")
        with patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFIER='{"accuracy":{"mode":"unsafe"}}'):
            with self.assertRaises(Rejected):
                Plan.create(state, spec, {**spec, "levels": ["L0"]}, "L1")

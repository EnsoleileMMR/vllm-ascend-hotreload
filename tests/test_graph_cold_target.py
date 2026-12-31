"""The independent cold target may add decode buckets, never redefine the old ones."""
import os
import unittest
from copy import deepcopy

from tests import test_graph_receiver_transactions as fixture
from tests.test_restart_transactions import BEFORE, EQUAL
from tests.test_restart_reference import NATIVE, PROFILE
from vllm_ascend_hotreload.managed import restart_reference as ref
from vllm_ascend_hotreload.managed.ipc import encode
from vllm_ascend_hotreload.managed.planner import digest
from vllm_ascend_hotreload.managed.quick import compact


class GraphColdTarget(unittest.IsolatedAsyncioTestCase):
    setUp = fixture.ReceiverTransactions.setUp
    create = fixture.ReceiverTransactions.create
    deploy = fixture.ReceiverTransactions.deploy
    deploy_jit = fixture.ReceiverTransactions.deploy_jit
    graph_service = fixture.ReceiverTransactions.graph_service
    track_streams = fixture.ReceiverTransactions.track_streams

    async def prepare(self, *, body=False):
        service = self.graph_service()
        source = fixture.DRIVER.replace(b"capture(2)", b"capture(3)")
        if body:
            self.track_streams()
            source = source.replace(BEFORE, EQUAL)
        self.file.write_bytes(source)
        self.args = {"worktree": str(self.repo), "auto_resolve": True, "action": "trial"}
        # This CPU fixture models a separate publisher. Use a complete matched
        # sample, then perturb one part of the independently pinned receipt.
        example = await service.handle(dict(self.args, request_id="example"))
        self.assertEqual(example["code"], "TRIAL_RESTORED", str(example)[:420])
        proof = example["evidence"]
        os.environ[ref._PROFILE] = PROFILE
        os.environ[ref._LAUNCH] = ref._launch(NATIVE)
        plan = example["plan"]
        meta = ref.context(self.control, proof["workers"], plan["source"]["snapshot"], plan["spec"]["targets"])
        meta["canary"] = {key: proof["after"][key] for key in ("output", "logits")}
        return service, meta

    def pin(self, service, meta):
        os.environ[ref._APPROVED] = encode({"pin": digest(meta), "evidence": meta}).decode()
        service.restart = {"mode": "approved_cold_target", "snapshot": meta["snapshot"],
                           "approved_pin": digest(meta), "receivers": meta["receivers"]}

    async def test_approved_graph_must_cover_each_new_bucket_and_restore(self):
        service, meta = await self.prepare()
        self.pin(service, meta)
        result = await service.handle(dict(self.args, request_id="pinned"))
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result.get("evidence", {}))[:460])
        engine = result["evidence"]
        self.assertTrue(ref.verified(engine, result["plan"], "trial"))
        self.assertTrue(engine["validation"]["matches_target"])
        self.assertEqual(engine["restoration"]["workers"][0]["graph"]["shapes"], [1, 2])
        report = compact(result)
        self.assertEqual(report["attempts"], 1)
        self.assertNotIn("graph_expansion", engine)
        self.assertEqual(report["graph_transition"]["planned_from"], "cold_target")
        self.assertEqual(report["graph_transition"]["previous_shapes"], [1, 2])
        self.assertGreater(report["graph_transition"]["candidate_replay"]["3"], 0)
        data = deepcopy(engine)
        data["workers"][1]["graph"]["descriptors"].pop("3")
        self.assertFalse(ref.verified(data, result["plan"], "trial"))

    async def test_wrong_new_bucket_rejected_after_capture_then_old_graph_is_intact(self):
        service, meta = await self.prepare()
        meta["descriptors"]["3"]["fields"]["num_active_loras"] = 5
        self.pin(service, meta)
        result = await service.handle(dict(self.args, request_id="mismatch"))
        self.assertEqual(result["code"], "REJECTED", str(result)[:350])
        self.assertTrue(result["evidence"]["baseline_restored"])
        self.assertIn("approved cold target", result["evidence"]["reason"])

    async def test_approved_body_and_driver_need_the_exact_same_receiver_set(self):
        service, meta = await self.prepare(body=True)
        self.pin(service, meta)
        result = await service.handle(dict(self.args, request_id="combined"))
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result.get("evidence", result))[:610])
        self.assertTrue(ref.verified(result["evidence"], result["plan"], "trial"))
        self.assertEqual(compact(result)["attempts"], 1)
        for w in result["evidence"]["workers"]:
            self.assertEqual(w["recordings"]["3"], 1)

    async def test_no_override_of_existing_buckets_or_unrelated_receivers(self):
        _, meta = await self.prepare()
        small = deepcopy(meta)
        small["shapes"] = [1, 2]
        del small["descriptors"]["3"]
        self.assertTrue(ref._driver_extension(small, meta, ["runner.capture_model"]))
        self.assertFalse(ref._driver_extension(small, meta, ["model.forward"]))
        self.assertFalse(ref._driver_extension(small, meta, ["runner.capture_model", "model.forward"]))
        self.assertFalse(ref._driver_extension(meta, small, ["runner.capture_model"]))
        small["descriptors"]["1"]["num_tokens"] = 2
        self.assertFalse(ref._driver_extension(small, meta, ["runner.capture_model"]))

"""Exercise joint receiver attribution across real managed CPU transactions."""
import sys
import unittest
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from tests import test_restart_transactions as fixture
from tests.test_live_transaction import Batch, Program
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.managed.restart_reference import verified

SOURCE = b"""import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        return x + 0
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(), Layer()])
    def forward(self, n=1):
        x = torch.tensor([1.0, 2.0, 3.0])
        for layer in self.layers:
            x = layer(x)
        return x
    def compute_logits(self, values):
        return values
"""

DRIVER = fixture.BEFORE + b"""
class Runner:
    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        self.cudagraph_manager.capture(2)
        return 0
"""


class ReceiverTransactions(unittest.IsolatedAsyncioTestCase):
    setUp = fixture.RestartTransactions.setUp
    create = fixture.RestartTransactions.create
    deploy = fixture.RestartTransactions.deploy
    deploy_jit = fixture.RestartTransactions.deploy_jit
    assert_clean = fixture.RestartTransactions.assert_clean

    def graph_service(self):
        deployment = self.deploy_jit(DRIVER)
        torch.npu.is_current_stream_capturing = lambda: False

        def renew(runner):
            m = runner.cudagraph_manager
            m.pool = (m.pool[0] + 1, 0)

        self.stack.enter_context(patch.dict(sys.modules, {
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=renew)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: None)),
        }))
        for rank, module in zip(self.client.workers, self.modules):
            runner = module.Runner()
            vars(runner).update(vars(rank.model_runner))
            rank.model_runner = rank.participant.runner = runner
            m = runner.cudagraph_manager
            m.pool = (1, 0)
            m.release_graphs = lambda m=m: m.graphs.clear()

            def capture(count, m=m, runner=runner):
                sizes = count if isinstance(count, tuple) else range(1, count + 1)
                descs = [Batch(n) for n in sizes]
                m._capture_descs = {"FULL": descs}
                m._decode_descs = {(1, 0, 1): [next(d for d in descs if d.num_tokens >= n)
                                               for n in range(max(sizes) + 1)]}
                m._candidates = {}
                for d in descs:
                    m._capture_stream(d)
                    m.graphs[d] = Program(runner.model.forward())

            def step(index, m=m, runner=runner):
                table = m._decode_descs[1, 0, 1]
                values = m.run_fullgraph(table[index + 1]) if index + 1 < len(table) else runner.model.forward()
                runner.model.compute_logits(values)

            m.capture = capture
            runner.capture_model()
            graph = rank.participant.graphs = Graphs(runner)
            graph.fence = lambda: None
            rank.step = step
        return deployment

    async def test_driver_adds_a_graph_after_baseline_expansion_and_restores_the_old_plan(self):
        deployment = self.graph_service()
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture(3)"))
        trial = await deployment.handle({"worktree": str(self.repo), "auto_resolve": True,
                                         "action": "trial", "request_id": "grow"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1800])
        proof = trial["evidence"]
        self.assertTrue(verified(proof, trial["plan"], "trial"))
        self.assertEqual(proof["graph_expansion"]["attempt"], 1)
        self.assertEqual(proof["before"]["output"], proof["after"]["output"])
        self.assertEqual(len(proof["before"]["waves"]), 3)
        for row in proof["workers"]:
            self.assertEqual(row["graph"]["shapes"], [1, 2, 3])
            self.assertGreater(row["graph"]["replays"]["3"], 0)
        for row in proof["restoration"]["workers"]:
            self.assertEqual(row["graph"]["shapes"], [1, 2])
        for keys in (("graph_transition", "previous", "descriptors"),
                     ("graph_expansion", "restored", "logits"),
                     ("restoration", "graph_transition", "dispatch"),
                     ("workers", 0, "graph", "plan_change", "generation"),
                     ("workers", 1, "graph", "replays", "3")):
            changed = deepcopy(proof)
            item = changed
            for key in keys[:-1]:
                item = item[key]
            item.pop(keys[-1])
            self.assertFalse(verified(changed, trial["plan"], "trial"), keys)
        self.assertEqual(self.control._graph_waves, ())
        self.assert_clean()

    async def test_driver_previews_a_new_intermediate_size_without_an_abort(self):
        deployment = self.graph_service()
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture((1, 4))"))
        saved = await deployment.handle({**msg, "action": "apply", "request_id": "sparse"})
        self.assertEqual(saved["code"], "COMMITTED", str(saved)[:1400])
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture((1, 3, 4))"))
        trial = await deployment.handle({**msg, "action": "trial", "request_id": "insert"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1400])
        proof = trial["evidence"]
        self.assertTrue(verified(proof, trial["plan"], "trial"))
        self.assertNotIn("graph_expansion", proof)
        self.assertEqual(list(map(tuple, proof["previewed_waves"])), [(3, 0)])
        self.assertTrue(all(w["graph"]["replays"]["3"] for w in proof["workers"]))
        self.assertTrue(all(w["graph"]["shapes"] == [1, 4] for w in proof["restoration"]["workers"]))
        undone = await deployment.handle({"action": "rollback", "request_id": "original"})
        self.assertEqual(undone["code"], "ROLLED_BACK", str(undone)[:900])
        self.assert_clean()

    def track_streams(self):
        active = False
        torch.npu.is_current_stream_capturing = lambda: active
        for worker in self.client.workers:
            manager = worker.model_runner.cudagraph_manager

            def capturing(count, capture=manager.capture):
                nonlocal active
                active = True
                try:
                    capture(count)
                finally:
                    active = False

            manager.capture = capturing

    async def test_model_and_capture_driver_switch_as_one_transaction(self):
        deployment = self.graph_service()
        self.track_streams()
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture(3)").replace(fixture.BEFORE, fixture.EQUAL))
        trial = await deployment.handle({"worktree": str(self.repo), "auto_resolve": True,
                                         "action": "trial", "request_id": "both"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial.get("evidence", trial))[:720])
        proof = trial["evidence"]
        self.assertTrue(verified(proof, trial["plan"], "trial"))
        for row in proof["workers"]:
            self.assertEqual(row["recordings"], {"1": 1, "2": 1, "3": 1})
            self.assertEqual(row["active"]["stats"]["driver_calls"], 1)
        for row in proof["restoration"]["workers"]:
            self.assertEqual(row["graph"]["shapes"], [1, 2])
        corrupted = deepcopy(proof)
        corrupted["workers"][1]["recordings"]["3"] = 0
        self.assertFalse(verified(corrupted, trial["plan"], "trial"))
        self.assert_clean()

    async def test_driver_removes_bucket_and_restores_an_already_changed_parent(self):
        deployment = self.graph_service()
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture(3)"))
        saved = await deployment.handle({**msg, "action": "apply", "request_id": "three"})
        self.assertEqual(saved["code"], "COMMITTED", str(saved)[:1400])
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture((2, 3))"))
        trial = await deployment.handle({**msg, "action": "trial", "request_id": "fewer"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1500])
        proof = trial["evidence"]
        self.assertTrue(verified(proof, trial["plan"], "trial"))
        self.assertNotIn("graph_expansion", proof)
        for row in proof["workers"]:
            self.assertEqual(row["graph"]["shapes"], [2, 3])
            self.assertEqual(set(row["graph"]["replays"]), {"2", "3"})
        for row in proof["restoration"]["workers"]:
            self.assertEqual(row["graph"]["shapes"], [1, 2, 3])
        undone = await deployment.handle({"action": "rollback", "request_id": "startup"})
        self.assertEqual(undone["code"], "ROLLED_BACK", str(undone)[:900])
        self.assertFalse(self.control._graph_frames)
        self.assert_clean()

    async def test_body_successor_recaptures_with_the_saved_driver_inputs(self):
        deployment = self.graph_service()
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        active = False
        torch.npu.is_current_stream_capturing = lambda: active
        for rank in self.client.workers:
            manager = rank.model_runner.cudagraph_manager

            def append_bucket(count, m=manager, capture=manager.capture):
                nonlocal active
                if count == 3:
                    count = len(m._capture_descs["FULL"]) + 1
                active = True
                try:
                    capture(count)
                finally:
                    active = False

            manager.capture = append_bucket
        driver = DRIVER.replace(b"capture(2)", b"capture(3)")
        self.file.write_bytes(driver)
        saved = await deployment.handle({**msg, "action": "apply", "request_id": "three"})
        self.assertEqual(saved["code"], "COMMITTED", str(saved)[:1400])
        self.file.write_bytes(driver.replace(fixture.BEFORE, fixture.EQUAL))
        trial = await deployment.handle({**msg, "action": "trial", "request_id": "body"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1500])
        proof = trial["evidence"]
        self.assertTrue(verified(proof, trial["plan"], "trial"))
        self.assertNotIn("graph_transition", proof)
        for row in proof["workers"]:
            self.assertEqual(row["recordings"], {"1": 1, "2": 1, "3": 1})
        for group in (proof, proof["restoration"]):
            for row in group["workers"]:
                self.assertEqual(row["graph"]["shapes"], [1, 2, 3])
        undone = await deployment.handle({"action": "rollback", "request_id": "startup"})
        self.assertEqual(undone["code"], "ROLLED_BACK", str(undone)[:900])
        self.assert_clean()

    async def test_ranks_disagree_about_new_buckets_restore_the_actual_parent(self):
        deployment = self.graph_service()
        m = self.client.workers[1].model_runner.cudagraph_manager
        capture = m.capture
        m.capture = lambda n: capture(n + int(n > 2))
        self.file.write_bytes(DRIVER.replace(b"capture(2)", b"capture(3)"))
        trial = await deployment.handle({"worktree": str(self.repo), "auto_resolve": True,
                                         "action": "trial", "request_id": "disagree"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:1500])
        self.assertEqual(self.client.calls["abort"], 1)
        for rank in self.client.workers:
            self.assertEqual(rank.participant.graphs.snapshot()["shapes"], [1, 2])
        self.assert_clean()

    @staticmethod
    def add_draft(rank):
        runner = rank.model_runner
        main = runner.cudagraph_manager
        draft = NS(graphs={d: Program(p.output) for d, p in main.graphs.items()}, needs_capture=lambda: True, _graphs_captured=True,
                   _capture_stream=lambda desc: None)
        draft.run_fullgraph = lambda desc: draft.graphs[desc].replay()
        runner.speculator = NS(model=type(runner.model)(), cudagraph_manager=draft)
        runner.speculator.model.layers[0] = runner.model.layers[0]
        graph = rank.participant.graphs = Graphs(runner)
        graph.prepare_recapture = graph.validate_hooks
        target_step = rank.step

        def step(index):
            target_step(index)
            draft.run_fullgraph(Batch(index + 1))

        def recapture():
            for m, model in ((main, runner.model), (draft, runner.speculator.model)):
                for d in m.graphs:
                    m._capture_stream(d)
                    m.graphs[d] = Program(model.forward())
            graph._finish_capture()

        rank.step = step
        graph.recapture = recapture

    async def test_tied_and_private_layers_in_both_trees_recovered_on_two_workers(self):
        deployment = self.deploy_jit(SOURCE)
        for rank in self.client.workers:
            self.add_draft(rank)
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        self.file.write_bytes(SOURCE.replace(b"x + 0", b"x * 1"))
        first = await deployment.handle({**msg, "action": "apply", "request_id": "first"})
        self.assertEqual(first["code"], "COMMITTED", str(first)[:1300])
        self.file.write_bytes(SOURCE.replace(b"x + 0", b"x.clone()"))
        trial = await deployment.handle({**msg, "action": "trial", "request_id": "child"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1300])
        self.assertTrue(verified(trial["evidence"], trial["plan"], "trial"))
        for stage in (trial["evidence"], trial["evidence"]["restoration"]):
            for row in stage["workers"]:
                stats = row["active"]["stats"]
                self.assertEqual(stats["definitions"], 1)
                self.assertEqual(sorted(stats["member_captures"]), [2, 2, 4])
                self.assertEqual(stats["member_recordings"]["roles"], {
                    "model.layers.1.forward": "target", "model._draft.layers.1.forward": "draft"})
                self.assertEqual(len(row["graph"]["replays"]), 4)
                self.assertEqual(set(row["recordings"]), set(row["graph"]["replays"]))
        stale = deepcopy(trial["evidence"])
        stale["restoration"]["workers"][1]["active"]["stats"]["member_recordings"]["generation"] -= 1
        self.assertFalse(verified(stale, trial["plan"], "trial"))
        undone = await deployment.handle({"action": "rollback", "request_id": "undo"})
        self.assertEqual(undone["code"], "ROLLED_BACK", str(undone)[:900])
        self.assert_clean()

    async def test_batch_routed_receivers_match_independent_warmups(self):
        source = SOURCE.replace(b"for layer in self.layers:\n            x = layer(x)",
                                b"x = self.layers[n - 1](x)")
        await self.routed_trial(source, {"1": [1, 0], "2": [0, 1]})

    async def test_only_selected_bucket_calls_the_edited_method(self):
        source = SOURCE.replace(b"Layer(), Layer()", b"Layer()").replace(
            b"for layer in self.layers:\n            x = layer(x)",
            b"if n == 1:\n            x = self.layers[0](x)")
        await self.routed_trial(source, {"1": [1], "2": [0]})

    async def test_shared_body_warmup_confirms_an_inactive_instance_without_credit(self):
        from vllm_ascend_hotreload.managed.quick import compact
        source = SOURCE.replace(b"for layer in self.layers:\n            x = layer(x)", b"x = self.layers[0](x)")
        trial = await self.routed_trial(source, {"1": [1, 0], "2": [1, 0]})
        result = compact(trial)
        self.assertEqual(result["workload_coverage"], "PARTIAL")
        self.assertEqual(result["coverage"]["inactive_graph_receivers"], [1, 1])
        for row in trial["evidence"]["workers"]:
            stats = row["active"]["stats"]
            self.assertEqual(stats["member_calls"], [4, 0])
            self.assertEqual(stats["member_recordings"]["inactive"], {
                "model.layers.1.forward": "model.layers.0.forward"})
        bad = deepcopy(trial["evidence"])
        bad["workers"][0]["active"]["stats"]["member_recordings"]["inactive"] = {}
        self.assertFalse(verified(bad, trial["plan"], "trial"))

    async def test_eager_warmup_can_visit_extra_instances_of_one_shared_method(self):
        from vllm_ascend_hotreload.managed.quick import compact
        source = SOURCE.replace(b"for layer in self.layers:\n            x = layer(x)",
                                b"x = self.layers[0](x)\n        if not torch.npu.is_current_stream_capturing():"
                                b"\n            x = self.layers[1](x)")
        trial = await self.routed_trial(source, {"1": [1, 0], "2": [1, 0]},
                                        warmup={"1": [1, 1], "2": [1, 1]})
        self.assertEqual(compact(trial)["workload_coverage"], "PARTIAL")
        self.assertEqual(compact(trial)["coverage"]["warmup_only_graph_receivers"], [1, 1])
        for row in trial["evidence"]["workers"]:
            stats = row["active"]["stats"]
            self.assertEqual(stats["member_calls"], [4, 2])
            self.assertEqual(stats["member_captures"], [2, 0])
            self.assertEqual(stats["member_recordings"]["warmup_only"], ["model.layers.1.forward"])
        # Check the proof itself, independently of the inventory stamp.
        from vllm_ascend_hotreload.live.graph_runtime import member_coverage
        row = trial["evidence"]["workers"][0]
        graph, stats = row["graph"], row["active"]["stats"]
        proof = stats["member_recordings"]

        def covered(data, hits):
            return member_coverage(data, graph["descriptors"], graph["rebuilds"], proof["sites"],
                                   row["recordings"], [2, 0], hits)

        self.assertTrue(covered(proof, [4, 2]))
        self.assertFalse(covered(proof, [4, 1]))
        self.assertFalse(covered(dict(proof, warmup_only=[proof["sites"][0]]), [4, 2]))
        for counts in ([1, 0], [2, 1], [1, True]):
            self.assertFalse(covered(dict(proof, warmup={"1": [1, 1], "2": counts}), [6, 6]))

    async def routed_trial(self, source, expected, *, warmup=None):
        deployment = self.deploy_jit(source)
        stream = False
        torch.npu.is_current_stream_capturing = lambda: stream
        for rank in self.client.workers:
            manager = rank.model_runner.cudagraph_manager
            manager._warmup_for_capture = lambda fn: fn()

            def recapture(rank=rank, manager=manager):
                def record(desc):
                    nonlocal stream

                    def forward():
                        return rank.model_runner.model.forward(desc.num_tokens)

                    manager._warmup_for_capture(forward)
                    manager._capture_stream(desc)
                    stream = True
                    try:
                        manager.graphs[desc] = Program(forward())
                    finally:
                        stream = False

                for desc in manager.graphs:
                    record(desc)
                rank.participant.graphs._finish_capture()

            rank.participant.graphs.recapture = recapture
        self.file.write_bytes(source.replace(b"x + 0", b"x.clone()"))
        trial = await deployment.handle({"worktree": str(self.repo), "auto_resolve": True,
                                         "action": "trial", "request_id": "routed"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1300])
        self.assertTrue(verified(trial["evidence"], trial["plan"], "trial"))
        for row in trial["evidence"]["workers"]:
            proof = row["active"]["stats"]["member_recordings"]
            self.assertEqual(proof["warmup"], warmup or expected)
            self.assertEqual(proof["capture"], expected)
        bad = deepcopy(trial["evidence"])
        bad["workers"][0]["active"]["stats"]["member_recordings"]["warmup"].pop("2")
        self.assertFalse(verified(bad, trial["plan"], "trial"))
        self.assert_clean()
        return trial

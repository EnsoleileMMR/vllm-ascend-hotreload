"""V2 manager discovery, single retirement and live-KV recapture contracts."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_runtime import lifecycle, owners
from tests.test_graph_runtime import Descriptor, manager


class Manager(NS):
    pass


class Program:
    pass


class NativeGraphLifecycle(unittest.TestCase):
    def test_real_type_discovery_and_duplicate_draft_alias(self):
        events = []
        descs = [Descriptor(1), Descriptor(4)]
        main, draft = (Manager(**vars(manager(*descs))) for _ in range(2))

        def release(owner):
            events.append(id(owner))
            owner.graphs.clear()
            owner._graphs_captured = False

        def capture():
            for owner in main, draft:
                owner.graphs.update((d, Program()) for d in descs)
                owner._graphs_captured = True

        for m in main, draft:
            m.pool = (1, 0)
            m.release_graphs = lambda m=m: release(m)
        capture()
        runner = NS(cudagraph_manager=main, vllm_config=NS(), capture_model=capture,
                    speculator=NS(aux=draft, secondary=draft, other=NS(graphs={})))
        sleeper = NS(reset_graph=lambda: events.append("reset"),
                     sleep=lambda: self.fail("sleep would release the same managers again"))
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: None, get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm.v1.worker.gpu.cudagraph_utils": NS(CudaGraphManager=Manager),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(
                _renew_graph_pool=lambda runner: setattr(main, "pool", (2, 0)))),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: sleeper),
        }
        with patch.dict(sys.modules, modules):
            g = Graphs(runner)
            g.fence = lambda: None
            self.assertEqual(g.inventory.active(), {"target", "draft.aux"})
            self.assertEqual(len(g.labels), 4)
            g.recapture()
            self.assertEqual(events, [id(draft), id(main), "reset"])
            self.assertEqual(draft.pool, (2, 0))
            self.assertTrue(g.snapshot()["ready"])
            self.assertEqual(g.destroyed, 4)
            runner.speculator.decode_cudagraph_manager = draft
            self.assertEqual(list(dict(owners(runner))), ["target", "draft.decode_cudagraph_manager"])
            with self.assertRaisesRegex(RuntimeError, "manager changed"):
                g.prepare_recapture()

    def test_ambiguous_encoder_paths_cannot_silently_hide_programs(self):
        runner = NS(encoder_runner=NS(cudagraph_manager=NS()),
                    model_state=NS(encoder_runner=NS(cudagraph_manager=NS())))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            dict(owners(runner))

    def test_native_adaptive_capture_reuses_cost_curves_and_restores_on_error(self):
        calls = []

        class Runner:
            def __init__(self):
                self.adaptive_verification = object()

            def profile_adaptive_verification(self):
                raise AssertionError("capture attempted to re-profile live KV")

            def capture_model(self):
                self.profile_adaptive_verification()
                calls.append("capture")
                raise RuntimeError("capture failed")

        def native(runner):
            runner.profile_adaptive_verification = lambda: None
            try:
                runner.capture_model()
            finally:
                del runner.profile_adaptive_verification

        runner = Runner()
        manager = NS(release_graphs=lambda: calls.append("release"))
        recovery = NS(_renew_graph_pool=lambda runner: None)
        with patch.dict(sys.modules, {"vllm_ascend.worker.sentinel": NS(graph_recovery=recovery)}):
            with self.assertRaisesRegex(ValueError, "safe adaptive"):
                lifecycle(runner, manager)
            self.assertEqual(calls, [])
            recovery._recapture_model = native
            _, _, capture = lifecycle(runner, manager)
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                capture()
            self.assertNotIn("profile_adaptive_verification", vars(runner))
            self.assertEqual(calls, ["capture"])
            profile = runner.profile_adaptive_verification
            runner.profile_adaptive_verification = profile
            with self.assertRaisesRegex(RuntimeError, "did not restore"):
                capture()
            self.assertIs(runner.profile_adaptive_verification, profile)

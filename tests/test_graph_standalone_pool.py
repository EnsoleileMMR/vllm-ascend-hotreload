"""Standalone V2 pool ownership on a runtime without coordinated recovery."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_runtime import lifecycle
from tests.test_graph_runtime import Descriptor, manager


class StandalonePool(unittest.TestCase):
    def setUp(self):
        events = self.events = []
        descs = [Descriptor(1), Descriptor(8)]

        class Program:
            pass

        class Manager(NS):
            def release_graphs(self):
                events.append("release")
                self.graphs.clear()
                self._graphs_captured = False

        class Runner:
            def capture_model(self):
                events.append("capture")
                self.cudagraph_manager.graphs.update((d, Program()) for d in descs)
                self.cudagraph_manager._graphs_captured = True

        class Platform:
            device_type = "npu"
            _global_graph_pool = (1, 0)

            def graph_pool_handle(self):
                events.append("pool")
                return (len(events), 0)

        class Sleeper:
            def __init__(self, config, getter):
                pass

            @classmethod
            def clear_all_attention_workspaces(cls):
                events.append("workspace")

            @classmethod
            def reset_all_graph_params(cls):
                events.append("params")

            def sleep(self):
                self.clear_all_attention_workspaces()
                self.reset_all_graph_params()

        self.runner = r = Runner()
        self.platform = Platform()
        r.vllm_config = NS()
        r.cudagraph_manager = self.manager = Manager(**vars(manager(*descs)), model_runner=r,
                                                   pool=Platform._global_graph_pool)
        r.capture_model()
        events.clear()
        self.sleep, self.registry = Sleeper, NS(_acl_graph_wrappers=[])
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: None, get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm.platforms": NS(current_platform=self.platform),
            "vllm.v1.worker.gpu.cudagraph_utils": NS(CudaGraphManager=Manager),
            "vllm_ascend.worker.sentinel": None,
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=Sleeper, acl_graph=self.registry),
            "vllm_ascend.compilation.breakable_aclgraph": NS(BreakableACLGraphWrapper=NS(_all_instances=[])),
        }
        mocked = patch.dict(sys.modules, modules)
        mocked.start()
        self.addCleanup(mocked.stop)

    def test_repeated_pool_replacement_and_cleanup(self):
        graphs = Graphs(self.runner)
        graphs.fence = lambda: None
        graphs.prepare_recapture()
        self.assertFalse(self.events)
        for _ in range(2):
            old = self.manager.pool
            graphs.recapture()
            self.assertTrue(graphs.snapshot()["ready"])
            self.assertIs(self.manager.pool, self.platform._global_graph_pool)
            self.assertNotEqual(old, self.manager.pool)
        self.assertEqual(self.events, ["release", "workspace", "params", "pool", "capture"] * 2)

    def test_drift_never_rebinds_the_global_pool(self):
        _, renew, _ = lifecycle(self.runner, self.manager)
        with self.assertRaisesRegex(RuntimeError, "remain"):
            renew()
        type(self.platform)._global_graph_pool = (99, 0)
        with self.assertRaisesRegex(ValueError, "ownership"):
            lifecycle(self.runner, self.manager)
        self.assertFalse(self.events)

    def test_untracked_owner_and_incomplete_cleanup_rejected_before_release(self):
        self.registry._acl_graph_wrappers.append(object())
        with self.assertRaisesRegex(ValueError, "ownership"):
            lifecycle(self.runner, self.manager)
        self.registry._acl_graph_wrappers.clear()
        with self.assertRaisesRegex(ValueError, "missing graph"):
            lifecycle(self.runner, self.manager, segmented=True)
        del self.sleep.reset_all_graph_params
        with self.assertRaisesRegex(ValueError, "cleanup"):
            lifecycle(self.runner, self.manager)
        self.assertFalse(self.events)

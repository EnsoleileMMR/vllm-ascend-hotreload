from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
import weakref

from tests.test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_checkpoint import Baseline, eligible
from vllm_ascend_hotreload.live.graph_runtime import capture_only
from vllm_ascend_hotreload.managed.restart_reference import _checkpoint_ok


class Program:
    pass


class GraphCheckpoint(unittest.TestCase):
    def test_trial_memory_budget(self):
        from vllm_ascend_hotreload.live.graph_checkpoint import budget
        gib = 1 << 30
        npu = NS(mem_get_info=lambda: (5*gib, 64*gib), max_memory_allocated=lambda: 54*gib,
                 memory_allocated=lambda: 53*gib)
        self.assertFalse(budget(npu, (0, 1), {}))
        npu.memory_snapshot = lambda **kw: [dict(segment_pool_id=[0, 1], total_size=gib)]
        evidence = {}
        self.assertTrue(budget(npu, (0, 1), evidence))
        self.assertEqual(evidence["pool_mib"], 1024)
        self.assertFalse(budget(npu, (1, 2), {}))
        npu.max_memory_allocated = lambda: 59*gib
        self.assertFalse(budget(npu, (0, 1), {}))
        self.assertFalse(budget(NS(), (0, 1), {}))

    def setUp(self):
        m = self.m = manager(Descriptor(4), Descriptor(8))
        m.pool = object()
        self.platform = NS(_global_graph_pool=m.pool)
        self.npu = NS(mem_get_info=lambda: (2**30, 2**31))
        m.release_graphs = m.graphs.clear
        self.hidden = m.hidden_states = object()
        self.programs = {k: Program() for k in m.graphs}
        m.graphs.update(self.programs)
        self.runner = NS(cudagraph_manager=m, model=object(), model_state=NS(), vllm_config=NS())
        self.g = Graphs(self.runner)

    def retain(self):
        g = self.g
        g.checkpoint = Baseline(g, "f"*32, self.platform)
        g.checkpoint.before_capture(g, g.inventory.programs)
        self.m.release_graphs()
        self.platform._global_graph_pool = self.m.pool = object()
        self.m.hidden_states = object()
        self.m.graphs.update({k: Program() for k in self.programs})
        g.inventory.pools = g.inventory.pool_tokens()
        g._finish_capture()

    def test_only_the_uncompiled_capture_driver_is_exempt(self):
        target = NS(name="capture_model", owner=self.runner, in_model=True, dispatch="")
        sites = {"runner.capture_model": target}
        self.assertTrue(capture_only(sites, self.runner))
        self.assertFalse(capture_only(sites, object()))
        self.assertFalse(capture_only(dict(sites, body=target), self.runner))

    def test_require_headroom_and_one_isolated_manager(self):
        for minimum in ("", "0", "missing", "1025"):
            self.assertFalse(eligible(self.g, self.npu, self.platform, minimum))
        self.assertTrue(eligible(self.g, self.npu, self.platform, "1024"))
        self.runner.speculator = object()
        self.assertFalse(eligible(self.g, self.npu, self.platform, "1024"))

    def test_restore_same_pool_buffers_and_programs_release_candidate(self):
        pool = self.m.pool
        self.retain()
        ref = weakref.ref(next(iter(self.m.graphs.values())))
        self.assertIsNot(self.m.pool, pool)
        self.g.checkpoint.restore(self.g)
        self.assertIsNone(ref())
        self.assertIsNone(self.g.checkpoint)
        self.assertEqual(self.m.graphs, self.programs)
        self.assertIs(self.m.hidden_states, self.hidden)
        self.assertIs(self.m.pool, pool)
        self.assertIs(self.platform._global_graph_pool, pool)
        self.assertTrue(self.g.snapshot()["ready"])
        self.assertEqual(self.g.rebuilds, 1)
        self.assertEqual(self.g.destroyed, len(self.programs))

    def test_reject_stale_pool_and_input(self):
        self.retain()
        pool = self.m.pool
        self.platform._global_graph_pool = object()
        with self.assertRaisesRegex(RuntimeError, "pool"):
            self.g.checkpoint.restore(self.g)
        self.platform._global_graph_pool = pool
        self.runner.model = object()
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.g.checkpoint.restore(self.g)

    def test_reject_leaked_candidate_handle(self):
        self.retain()
        pinned = next(iter(self.m.graphs.values()))
        with self.assertRaisesRegex(RuntimeError, "establish restoration"):
            self.g.checkpoint.restore(self.g)
        self.assertFalse(self.g.snapshot()["ready"])
        self.assertIsNotNone(pinned)

    def test_checkpoint_receipt_is_owned_by_a_single_trial(self):
        self.retain()
        a = dict(rank=0, pid=1001, graph=self.g.snapshot())
        self.g.checkpoint.restore(self.g)
        b = dict(rank=0, pid=1001, graph=self.g.snapshot())
        item = dict(plan={"recapture": True}, trial_graphs="f"*32, workers=[a],
                    restoration={"workers": [b]})
        self.assertTrue(_checkpoint_ok(item, "trial"))
        self.assertFalse(_checkpoint_ok(item, "apply"))
        for k, v in (("restored_baseline", "a"*32), ("rebuilds", 2), ("pending_retirements", 1)):
            copy = deepcopy(item)
            copy["restoration"]["workers"][0]["graph"][k] = v
            self.assertFalse(_checkpoint_ok(copy, "trial"))
        self.assertFalse(_checkpoint_ok(dict(item, trial_graphs=None), "trial"))

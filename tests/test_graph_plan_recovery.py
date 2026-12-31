"""An uncommitted driver may have built descriptors outside the serving plan."""
import sys
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.live.graph import Graphs


class Program:
    def replay(self):
        return None


class FailedPlan(unittest.TestCase):
    def setUp(self):
        self.old, self.extra = Descriptor(4), Descriptor(2)
        self.m = m = manager(self.old)
        m.graphs[self.old] = Program()
        m.pool = (1, 0)
        m._capture_descs = {"FULL": [self.old]}
        m._decode_descs = {(1, 0, 1): [self.old] * 2}
        m._candidates = {(1, 0): [self.old]}
        self.candidate_table = m._candidates
        self.decode_list = m._decode_descs[1, 0, 1]
        m.release_graphs = lambda: m.graphs.clear()
        self.failure = "partial"

        def renew(runner):
            m.pool = (m.pool[0] + 1, 0)

        def capture():
            if self.failure:
                m._capture_descs["FULL"].append(self.extra)
                m._decode_descs[1, 0, 1].clear()
                m._candidates = {(1, 0): [self.extra]}
                m.graphs[self.extra] = Program()
                if self.failure == "partial":
                    raise ValueError("failed during capture")
            for desc in m._capture_descs["FULL"]:
                m._capture_stream(desc)
                m.graphs[desc] = Program()

        r = NS(vllm_config=NS(), cudagraph_manager=m, capture_model=capture)
        self.g = Graphs(r)
        self.g.fence = lambda: None
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: None, get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=renew)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: None)),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def recover(self):
        self.assertFalse(self.g.snapshot()["ready"])
        self.assertEqual(self.m._capture_descs, {"FULL": [self.old]})
        self.assertIs(self.m._decode_descs[1, 0, 1], self.decode_list)
        self.assertEqual(self.decode_list, [self.old, self.old])
        self.assertIs(self.m._candidates, self.candidate_table)
        self.assertEqual(self.m._candidates, {(1, 0): [self.old]})
        failed = weakref.ref(self.m.graphs[self.extra])
        self.failure = None
        self.g.recapture()
        self.assertIsNone(failed())
        with self.g.replay_probe():
            self.m.run_fullgraph(self.old)
        self.assertEqual(self.g.replays, {"4": 1})
        self.assertTrue(self.g.snapshot()["ready"])
        self.assertEqual(self.g.rebuilds, 1)

    def test_partial_new_plan_can_be_retired(self):
        with self.assertRaisesRegex(ValueError, "during capture"):
            self.g.recapture()
        self.recover()

    def test_completed_but_unapproved_plan_does_not_block_undo(self):
        self.failure = "complete"
        with self.assertRaisesRegex(RuntimeError, "capture plan changed"):
            self.g.recapture()
        self.recover()

    def test_an_unrelated_program_cannot_inherit_an_aborted_capture(self):
        with self.assertRaisesRegex(ValueError, "during capture"):
            self.g.recapture()
        self.m.graphs[self.extra] = other = Program()
        with self.assertRaisesRegex(RuntimeError, "program changed before recovery"):
            self.g.recapture()
        self.assertIs(self.m.graphs[self.extra], other)

    def test_driver_can_replace_full_dispatch_then_restore_original_tables(self):
        original = self.g.runner.capture_model
        driver = NS(site="runner.capture_model", target=NS(owner=self.g.runner), calls=0, capture_calls=0)
        rev = NS(capture_members=(), capture_driver=driver, capture_vector=(), capture_calls=0)
        self.failure = None

        def changed():
            driver.calls += 1
            self.m._capture_descs["FULL"].append(self.extra)
            self.m._decode_descs[1, 0, 1][1] = self.extra
            original()

        self.g.runner.capture_model = changed
        with self.g.recordings(rev) as recorded:
            self.g.recapture()
        self.assertEqual(recorded, {"2": 0, "4": 0})
        self.assertTrue(self.g.snapshot()["ready"])
        self.assertEqual(self.g.snapshot()["plan_change"]["generation"], 1)
        self.m._decode_descs[1, 0, 1][1] = self.old
        self.assertFalse(self.g.snapshot()["ready"])
        self.m._decode_descs[1, 0, 1][1] = self.extra
        self.g.runner.capture_model = original
        with self.g.recordings(None):
            self.g.recapture()
        self.assertTrue(self.g.snapshot()["ready"])
        self.assertEqual(self.g.labels, {"4"})
        self.assertIsNone(self.g._driver_baseline)
        self.assertIs(self.m._decode_descs[1, 0, 1], self.decode_list)
        self.assertEqual(self.decode_list, [self.old, self.old])

    def test_driver_cannot_publish_an_unreachable_shape(self):
        original = self.g.runner.capture_model
        driver = NS(site="runner.capture_model", target=NS(owner=self.g.runner), calls=0, capture_calls=0)
        rev = NS(capture_members=(), capture_driver=driver, capture_vector=(), capture_calls=0)
        self.failure = None

        def changed():
            driver.calls += 1
            self.m._capture_descs["FULL"].append(self.extra)
            original()

        self.g.runner.capture_model = changed
        with self.assertRaisesRegex(RuntimeError, "dispatch plan"), self.g.recordings(rev):
            self.g.recapture()
        self.g.runner.capture_model = original
        self.recover()

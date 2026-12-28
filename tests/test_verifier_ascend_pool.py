"""Standalone V2 graph pool handoff must never accept ownership drift."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from vllm_ascend_hotreload.live.graph_runtime import _standalone_npu_pool


class Snapshot(unittest.TestCase):
    def setUp(self):
        class Platform:
            _global_graph_pool = object()

            def get_global_graph_pool(self):
                return type(self)._global_graph_pool

        mgr = type("ModelAclGraphManager", (), {"__module__": "vllm_ascend.worker.v2.aclgraph_utils"})
        self.m = m = mgr()
        self.r = m.model_runner = NS(cudagraph_manager=m)
        self.p = Platform()
        self.old = m.pool = self.p.get_global_graph_pool()
        m._graphs_captured = False
        m.graphs = {}
        m.breakable_cg_runner = None
        self.npu = NS(graph_pool_handle=object)
        self.enterContext(patch.dict(sys.modules, {
            "vllm.platforms": NS(current_platform=self.p),
            "torch": NS(npu=self.npu),
        }))

    def test_renew_and_reject_repeated_call(self):
        renew = _standalone_npu_pool(self.r, self.m, False)
        renew(self.r)
        self.assertIs(self.m.pool, self.p.get_global_graph_pool())
        self.assertIsNot(self.m.pool, self.old)
        with self.assertRaises(RuntimeError):
            renew(self.r)

    def test_graph_not_retired(self):
        renew = _standalone_npu_pool(self.r, self.m, False)
        self.m.graphs[1] = object()
        with self.assertRaises(RuntimeError):
            renew(self.r)
        self.assertIs(self.m.pool, self.old)

    def test_drift_and_segmented(self):
        with self.assertRaises(ValueError):
            _standalone_npu_pool(self.r, self.m, True)
        renew = _standalone_npu_pool(self.r, self.m, False)
        self.m.pool = object()
        with self.assertRaises(RuntimeError):
            renew(self.r)
        with self.assertRaises(ValueError):
            _standalone_npu_pool(self.r, self.m, False)
        self.assertIs(self.p.get_global_graph_pool(), self.old)

    def test_handle_reuse(self):
        self.npu.graph_pool_handle = lambda: self.old
        with self.assertRaises(RuntimeError):
            _standalone_npu_pool(self.r, self.m, False)(self.r)

"""Compiled ACL programs, distinct per index even at the same token count."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_runtime import Verification
from vllm_ascend_hotreload.live.transaction import _graph_scope, Refused


class Backend:
    pass


class Program:
    def replay(self):
        return 42


class Piecewise(unittest.TestCase):
    def setUp(self):
        self.desc = d = Descriptor(4)
        self.r = NS(cudagraph_manager=manager(d), vllm_config=object())
        self.group = []
        for index in (1, 0):
            w = Backend()
            w.vllm_config = self.r.vllm_config
            w.graph_pool = (1, 1)
            w.runtime_mode = NS(name="PIECEWISE")
            w.runnable = Backend()
            w.runnable.piecewise_compile_index = index
            w.runnable.total_piecewise_compiles = 2
            w.runnable.is_encoder_compilation = False
            w.concrete_aclgraph_entries = {d: NS(batch_descriptor=d, aclgraph=Program())}
            self.group.append(w)
        for ctx in (patch.dict(sys.modules, {
                "vllm_ascend.compilation.acl_graph": NS(_acl_graph_wrappers=self.group)}),
                patch.dict("os.environ", RSI_LIVE_EXPERIMENTAL_SEGMENTS="1")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def entry(self, index):
        return self.group[index].concrete_aclgraph_entries[self.desc]

    def test_identical_size_is_not_a_replay_or_an_identity(self):
        g = Graphs(self.r)
        self.assertEqual(g.snapshot()["kind"], "mixed")
        self.assertEqual(len(g.labels), 3)
        self.assertEqual(Verification.plan(g.snapshot(), 64).waves, ((1, 0), (1, 4)))
        self.group.reverse()
        self.assertTrue(g.snapshot()["ready"])
        p = self.entry(1).aclgraph
        with g.replay_probe():
            self.r.cudagraph_manager.run_fullgraph(self.desc)
            self.assertEqual(p.replay(), 42)
            self.assertEqual(len(g.replays), 2)
            self.entry(0).aclgraph.replay()
        self.assertEqual(set(g.replays), g.labels)
        self.assertNotIn("replay", vars(p))
        self.entry(1).aclgraph = Program()
        self.assertFalse(g.snapshot()["ready"])
        with self.assertRaisesRegex(RuntimeError, "program changed"):
            g.prepare_recapture()

    def test_no_body_evidence_for_piecewise(self):
        g = Graphs(self.r)
        driver = NS(site="runner.capture_model", target=NS(owner=self.r), calls=0, capture_calls=0)
        candidate = NS(capture_members=(), capture_driver=driver, capture_calls=0, capture_vector=())
        with g.recordings(candidate) as counts:
            driver.calls += 1
            self.r.cudagraph_manager._capture_stream(self.desc)
        self.assertEqual(counts, dict.fromkeys(g.labels, 0))
        candidate.capture_members = (object(),)
        with self.assertRaisesRegex(ValueError, "body execution"), g.recordings(candidate):
            driver.calls += 1

    def test_duplicate_foreign_or_missing_owner_blocks_retirement(self):
        g = Graphs(self.r)
        self.group[0].runnable.piecewise_compile_index = 0
        with self.assertRaisesRegex(RuntimeError, "piece owner"):
            g.snapshot()
        self.assertEqual(Graphs(self.r).inventory.unverified(), ["untracked_aclgraph"])
        self.group[0].runnable.piecewise_compile_index = 1
        self.group[0].vllm_config = object()
        self.assertEqual(Graphs(self.r).inventory.unverified(), ["untracked_aclgraph"])
        self.group.pop()
        self.assertEqual(Graphs(self.r).inventory.unverified(), ["untracked_aclgraph"])

    def test_aot_rebinds_only_newly_materialized_programs(self):
        from vllm_ascend_hotreload.live.piecewise import created, refresh
        from copy import copy
        g = Graphs(self.r)
        old = list(self.group)
        born = {}
        for w in old:
            w.concrete_aclgraph_entries.clear()
        self.assertFalse(created(g.inventory, born))
        for w in old:
            other = copy(w)
            other.runnable = copy(w.runnable)
            other.concrete_aclgraph_entries = {self.desc: NS(batch_descriptor=self.desc, aclgraph=Program())}
            self.group.append(other)
        self.assertEqual(len(created(g.inventory, born)), 2)
        self.assertFalse(created(g.inventory, born))
        self.assertEqual(g.inventory.unverified(), ["untracked_aclgraph"])
        refresh(g.inventory)
        self.assertFalse(g.inventory.unverified())
        self.assertEqual(g.inventory.scan(), g.inventory.rows)
        self.assertFalse(g.snapshot()["ready"])
        self.assertTrue(all(ref() is not None for ref in born.values()))

    def test_partially_replaced_set_does_not_rebind(self):
        from vllm_ascend_hotreload.live.piecewise import refresh
        g = Graphs(self.r)
        old = g.inventory.pieces
        self.group[0].concrete_aclgraph_entries.clear()
        self.group[1].runnable.total_piecewise_compiles = 1
        with self.assertRaisesRegex(RuntimeError, "number of graph partitions"):
            refresh(g.inventory)
        self.assertIs(old, g.inventory.pieces)

    def test_kernel_spans_belong_to_a_particular_warmed_piece(self):
        from copy import copy
        from vllm_ascend_hotreload.live.bindings import Slots
        from vllm_ascend_hotreload.live.paths import CapturePaths
        from vllm_ascend_hotreload.live.piecewise import observe_launches
        g = Graphs(self.r)
        ctx = NS(batch_descriptor=self.desc, cudagraph_runtime_mode=NS(name="NONE"))
        api = NS(ACLGraphWrapper=Backend, get_forward_context=lambda: ctx,
                 is_forward_context_available=lambda: True)
        trace = CapturePaths({"kernel"}, g.labels, ())
        spans, calls = [], []

        def invoke(wrapper):
            if ctx.cudagraph_runtime_mode.name == "PIECEWISE":
                wrapper.concrete_aclgraph_entries[self.desc] = NS(aclgraph=Program())
            if wrapper.runnable.piecewise_compile_index:
                trace.record("kernel", "fake", ctx.cudagraph_runtime_mode.name == "PIECEWISE")
                calls.append(1)

        joint = NS(capture_vector=lambda: (len(calls),))
        hooks = Slots()
        with patch.object(Backend, "__call__", invoke, create=True), patch.dict(
                sys.modules, {"vllm_ascend.compilation": NS(acl_graph=api)}):
            observe_launches(hooks, g.inventory, trace, joint, spans)
            hooks.write(True)
            try:
                trace.warm_piece = self.desc
                for wrapper in self.group:
                    wrapper.concrete_aclgraph_entries.clear()
                    wrapper()
                trace.warm_piece = None
                ctx.cudagraph_runtime_mode = self.group[0].runtime_mode
                for wrapper in self.group:
                    wrapper()
                self.assertIsNone(trace.error)
                self.assertEqual(trace.capture, trace.warmup)
                self.assertEqual([after[0] - before[0] for _, before, after in spans], [1, 0])
                different = copy(self.group[0])
                different.concrete_aclgraph_entries = {}
                different()
                self.assertIn("owner", trace.error)
            finally:
                hooks.write(False)
            self.assertIs(Backend.__call__, invoke)

    def test_segmented_external_single_site_needs_verified_plan(self):
        c = NS(managed=True)
        rows = [{"graph": Graphs(self.r).snapshot()}]
        spec = {"site": "sample.token_ranks", "kind": "triton"}
        _graph_scope(c, rows, spec=spec)
        _graph_scope(c, rows, spec=spec, plan={"recapture": False, "levels": ["L1"]})
        for plan in [{}, {"recapture": True, "levels": ["L1"]}, {"recapture": False, "levels": ["L2"]}]:
            with self.assertRaises(Refused):
                _graph_scope(c, rows, spec=spec, plan=plan)
        rows[0]["graph"]["unverified_owners"] = ["extra"]
        with self.assertRaises(Refused):
            _graph_scope(c, rows, spec=spec)

"""Real sealed Python definitions, local CPython events and fallback cleanup."""
from contextlib import ExitStack
import json
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

from vllm_ascend_hotreload.live.active_window import _Entries, describe
from vllm_ascend_hotreload.live.definitions import Definitions
from vllm_ascend_hotreload.live.entry_window import EntryWindow
from vllm_ascend_hotreload.live.restored import Restored
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.live.tool_window import Window
from vllm_ascend_hotreload.managed.source import _installed_node, _tree_hash, method_factory


class Model:
    def run(self, x, flag, *, hidden=None):
        if flag and x > 0:
            return x + 1
        return x


def candidate(op="> 0", increment=2):
    return (f"def run(self, x, flag, *, hidden=None):\n    if flag and x {op}:\n"
            f"        return x + {increment}\n    return x")


local = skipUnless(hasattr(sys, "monitoring"), "requires local CPython events")


class PythonEvidence(TestCase):
    def setUp(self):
        self.a, self.b = Model(), Model()
        self.sites = {"a": Target(self.a, "run", False), "b": Target(self.b, "run", False)}
        self.plan = NS(site="main", capture_owners=(), recapture=False, variant="v1",
                       targets=tuple(self.sites), kind="python")

    def install(self, source, parent=False):
        fn = Model.run
        info = dict(module=__name__, qualname=fn.__qualname__, before=_tree_hash(_installed_node(fn)),
                    parent=parent)
        factory = method_factory(info, source)
        p = Definitions(self.plan, self.sites, dict.fromkeys(self.sites, factory), plain=True)
        p.install_plain()
        self.addCleanup(p.restore)
        self.p = p

    def observe(self, run, *, shared=False):
        code = Model.run.__code__
        with ExitStack() as stack:
            entries = _Entries(stack) if shared else None
            probe = Restored(self.p, self.plan, reverting=False)
            stack.callback(probe.close)
            probe.start(self.p, entries=entries)
            probe.window.select(probe, dict(execution="coverage", parameters=["arg.x", "arg.hidden",
                                "arg.self", "arg.unknown"]), set(self.sites))
            if entries:
                entries.arm()
            tool = probe.window.tool
            if tool is not None:
                self.assertEqual(sys.monitoring.get_events(tool), 0)
            run()
        self.assertIs(Model.run.__code__, code)
        self.assertTrue(self.p._owned())
        self.assertFalse(self.p.observed or self.p.probes)
        if tool is not None:
            self.assertEqual(sys.monitoring.get_local_events(tool, code), 0)
            self.assertIsNone(sys.monitoring.get_tool(tool))
        proof = probe.snapshot()
        self.assertEqual(proof["errors"], 0)
        report = probe.window.details(probe.expected, proof)
        json.dumps(report, allow_nan=False)
        return report

    @local
    def test_unique_predicate_order_and_short_circuit(self):
        self.install("def run(self, x, flag, *, hidden=None):\n"
                     "    if x > 0 and flag:\n        return x + 1\n    return x")
        rows = self.observe(lambda: (self.a.run(-5, True), self.b.run(5, True)))
        a, b = [rows[k]["coverage"] for k in ("a", "b")]
        self.assertEqual(a["omitted"], [])
        self.assertEqual([r["previous_index"] for r in a["points"]], [1, 0])
        self.assertEqual([r["count"] for r in a["points"]], [1, 0])
        self.assertEqual([r["count"] for r in b["points"]], [1, 1])
        self.assertEqual((a["hit_points"], a["missed_points"]), (1, 1))

    @local
    def test_repeated_operands_remain_ambiguous(self):
        self.install("def run(self, x, flag, *, hidden=None):\n"
                     "    if x > 0 and flag and flag:\n        return x + 1\n    return x")
        rows = self.observe(lambda: self.a.run(1, True))
        self.assertIn("AMBIGUOUS_MOVE_OR_REPEAT", [r["reason"] for r in rows["a"]["coverage"]["omitted"]])

    @local
    def test_call_reached_does_not_imply_normal_return(self):
        self.install("def run(self, x, flag, *, hidden=None):\n"
                     "    if hidden is not None:\n        return x.copy(**hidden)\n"
                     "    if flag and x > 0:\n        return x + 1\n    return x")
        def run():
            self.a.run({}, True, hidden={})
            with self.assertRaises(TypeError):
                self.b.run({}, True, hidden={"bad": 1})
        rows = self.observe(run)
        for k, expected in (("a", 1), ("b", 0)):
            points = rows[k]["coverage"]["points"]
            self.assertEqual([p["count"] for p in points if p["precision"] == "call"], [1])
            self.assertEqual([p["count"] for p in points if p["precision"] == "return"], [expected])

    @local
    def test_same_function_different_receiver_and_short_circuit(self):
        self.install(candidate())
        def hit():
            self.assertEqual(self.a.run(5, False), 5)
            self.assertEqual(self.b.run(8, True), 10)
            Model().run(13, True)
        rows = self.observe(hit, shared=True)
        self.assertEqual(rows["a"]["coverage"]["result"], "NOT_HIT")
        self.assertEqual(rows["b"]["coverage"]["result"], "HIT")
        self.assertEqual(rows["b"]["coverage"]["points"][0]["line"], 3)
        self.assertEqual(rows["a"]["arguments"]["x"]["samples"], [{"value": 5, "count": 1}])
        self.assertEqual(rows["b"]["arguments"]["x"]["count"], 1)
        self.assertEqual(rows["b"]["arguments"]["self"]["result"], "NOT_OBSERVED")
        self.assertEqual(rows["a"]["arguments"]["unknown"]["samples"], [])

    @local
    def test_changed_condition_decision_edges_and_pinned_parent(self):
        self.install(candidate())
        self.install(candidate("< 0"), parent=True)
        def hit():
            self.a.run(1, False)
            self.b.run(1, True)
            self.b.run(-1, True)
        rows = self.observe(hit)
        self.assertEqual(rows["a"]["coverage"]["result"], "NOT_HIT")
        point, = rows["b"]["coverage"]["points"]
        self.assertEqual(point["line"], 2)
        self.assertEqual(point["count"], 2)
        self.assertEqual(list(point["edges"].values()), [1, 1])

    @local
    def test_explicit_metadata_only_and_bounded_samples(self):
        self.install(candidate())
        class Tensor:
            dtype, shape = "float16", (5, 8)

            def cpu(self):
                raise AssertionError("copied tensor")

        class Opaque:
            def __repr__(self):
                raise AssertionError("read opaque object")

        with patch.dict(sys.modules, torch=NS(Tensor=Tensor)):
            def hit():
                for x in range(12):
                    self.a.run(x, False, hidden=Tensor())
                self.b.run(1, False, hidden=Opaque())
            rows = self.observe(hit)
        a = rows["a"]["arguments"]
        self.assertEqual(a["x"]["result"], "INCOMPLETE")
        self.assertEqual(len(a["x"]["samples"]), 8)
        self.assertEqual(a["hidden"]["samples"], [
            {"value": {"dtype": "float16", "shape": [5, 8]}, "count": 12}])
        self.assertEqual(rows["b"]["arguments"]["hidden"]["result"], "NOT_OBSERVED")

    def test_entry_fallback_keeps_actual_arguments_and_reports_unknown_coverage(self):
        self.install(candidate())
        with patch.object(EntryWindow, "claim", return_value=False), patch.dict(sys.modules, torch=NS()):
            rows = self.observe(lambda: self.a.run(4, True))
        self.assertEqual(rows["a"]["arguments"]["x"]["samples"], [{"value": 4, "count": 1}])
        self.assertEqual(rows["b"]["arguments"]["x"]["result"], "NOT_HIT")
        self.assertEqual(rows["a"]["coverage"]["result"], "NOT_OBSERVED")
        self.assertEqual(rows["a"]["coverage"]["omitted"][0]["reason"], "NO_LOCAL_EVENTS")
        self.assertFalse(any(n.startswith("_ascend_hr_hit_") for n in globals()))

    @local
    def test_deletion_is_not_a_false_hit(self):
        self.install("def run(self, x, flag, *, hidden=None):\n    return x")
        rows = self.observe(lambda: self.a.run(4, True))
        self.assertEqual(rows["a"]["coverage"]["result"], "NOT_OBSERVED")
        self.assertTrue(rows["a"]["coverage"]["omitted"])

    @local
    def test_selected_worker_window_separates_same_line_conditional_arms(self):
        self.install("def run(self, x, flag, *, hidden=None):\n    return x if flag else 3")
        self.install("def run(self, x, flag, *, hidden=None):\n    return x if flag else 4", parent=True)
        owner = NS(active=self.p, active_plan=self.plan, layers=[], stage="clean", role="worker",
                   recovery_tx=None, pending=None, tx=None, parent_probe=None, observer=None, replay=None)
        request = dict(window_id="one", checks=["execution"], objects=["a"], atomic=True,
                       selection=dict(execution="coverage", parameters=["arg.flag"]))
        before = describe(self.p, self.plan)
        window = Window(request)
        try:
            window.start(owner, request, [before])
            self.a.run(1, True)
            self.b.run(2, False)
        finally:
            result = window.finish()["0"]
        self.assertEqual(describe(self.p, self.plan), before)
        self.assertEqual(result["calls"], {"a": 1})
        self.assertEqual(list(result["python"]), ["a"])
        selected = result["python"]["a"]
        self.assertEqual(selected["coverage"]["result"], "NOT_HIT")
        self.assertEqual(selected["arguments"]["flag"]["samples"], [{"value": True, "count": 1}])

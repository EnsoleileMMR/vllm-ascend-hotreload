"""Separate binding acceptance from observation of the first device call."""
from copy import deepcopy
import ast
import unittest

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live.branch_calls import direct_branches, observe_selection, unselected
from vllm_ascend_hotreload.live.paths import recording_scope

SYMBOL = "pkg.mod.entry"


def native():
    return dict(launches={}, helpers={SYMBOL: 0}, captures={SYMBOL: 0}, native={},
                host_images={SYMBOL: {"host_sha256": "a"*64}}, branch_reads={SYMBOL: 0},
                in_graph=[SYMBOL], recordings={"1": {SYMBOL: 0}},
                paths=dict(generation=1, warmup={"1": {}}, capture={"1": {}}))


class Dormant(unittest.TestCase):
    def test_distinct_warmup_and_capture_columns_are_not_interchangeable(self):
        from types import SimpleNamespace
        from vllm_ascend_hotreload.live.graph import _isolated_dispatch
        from vllm_ascend_hotreload.live.graph_runtime import _signature, member_coverage
        members = [SimpleNamespace(site=s) for s in ("a", "b", "call")]
        probe = SimpleNamespace(branch_reads={"k": 0}, members={None: members[2]})
        candidate = SimpleNamespace(probes={"call": probe})
        sites = [m.site for m in members]
        desc = {k: dict(kind="full", fields={}, owner="target") for k in ("1", "2")}
        matrix = {k: [1, 0, 2] for k in desc}
        warm = {k: [1, 1, 0] for k in desc}
        paths = dict(warmup={k: {} for k in desc}, capture={k: {} for k in desc})
        dispatch = _isolated_dispatch(candidate, members, matrix, warm, {"k"}, paths)
        self.assertEqual(dispatch, "call")
        proof = dict(generation=1, inventory=_signature(desc), sites=sites, roles={}, capture=matrix,
                     warmup=warm, inactive={"b": "a"}, warmup_only=["b"], capture_only=dispatch)
        def valid(**edits):
            return member_coverage(dict(proof, **edits), desc, 1, sites, {"1": 3, "2": 3},
                                   [2, 0, 4], [4, 2, 4])
        self.assertTrue(valid())
        self.assertFalse(valid(capture_only="b"))
        self.assertFalse(valid(warmup_only=[]))
        self.assertFalse(valid(warmup={"1": [1, 1, 0]}))
        self.assertFalse(valid(warmup={"1": [1, 1, 1], "2": [1, 1, 0]}))
        matrix["1"][2] = 0
        self.assertIsNone(_isolated_dispatch(candidate, members, matrix, warm, {"k"}, paths))

    def test_branch_difference_has_a_separate_output_verdict(self):
        from vllm_ascend_hotreload.managed.quick import _experiment
        evidence = dict(outcome="ACCURACY_FAILED", branches={"before": "old", "after": "new"})
        view = _experiment(dict(code="REJECTED", evidence=evidence))
        self.assertEqual(view["output_check"], "MISMATCH")
        self.assertEqual(view["runtime_update"], "UNCONFIRMED")

    def test_only_direct_single_imported_pybind_entry(self):
        owner = "pkg.mod.Layer.forward"
        recipe = {"changes": [dict(symbol=owner, kind="python", operation="modify"),
                              dict(symbol=SYMBOL, kind="native", operation="add")],
                  "dependencies": {owner: [SYMBOL]},
                  "definitions": [dict(module="pkg.mod", qualname="Layer.forward")],
                  "artifacts": {SYMBOL: dict(binding="pybind11")}}
        def observes(body):
            node = ast.parse("def forward(self, x): " + body).body[0]
            return observe_selection(node, recipe["definitions"][0], "_observe", direct_branches(recipe))
        self.assertEqual(observes("return entry(x)"), {SYMBOL: 0})
        self.assertFalse(observes("return alias(entry, x)"))
        recipe["dependencies"]["other"] = [SYMBOL]
        self.assertFalse(observes("return entry(x)"))
        del recipe["dependencies"]["other"]
        recipe["artifacts"][SYMBOL]["program"] = {}
        self.assertFalse(observes("return entry(x)"))

    def test_no_launch_credit_for_cold_host_and_no_stale_graph(self):
        row = native()
        self.assertEqual(unselected(row), {SYMBOL})
        self.assertEqual(recording_scope(row, {"1"}, 1, skipped=unselected(row)), {SYMBOL: set()})
        with self.assertRaises(ValueError):
            recording_scope(row, {"1"}, 2, skipped=unselected(row))
        for field in ("branch_reads", "helpers", "captures", "eager_launches", "native"):
            stale = deepcopy(row)
            stale[field] = {SYMBOL: 1}
            with self.assertRaises(ValueError):
                unselected(stale)
        with self.assertRaises(ValueError):
            unselected(dict(row, host_images={}))
        row["recordings"]["1"][SYMBOL] = 1
        with self.assertRaises(ValueError):
            recording_scope(row, {"1"}, 1, skipped=unselected(row))


class StableEntry(unittest.TestCase):
    setUp = fixture.Revision.setUp
    install = fixture.Revision.install
    build = fixture.Revision.build
    plan = fixture.Revision.plan

    def test_late_first_call_and_stale_function_or_kernel(self):
        self.install(fixture.BASE)
        old = self.module.Layer.forward.__code__
        kernel = self.module.first
        patch = self.build(fixture.BASE.replace("+= 1", "+= 5").replace("return x[0]", "return x[0] + 0"))
        patch.install()
        try:
            patch.seal()
            current = self.module.Layer.forward.__code__
            self.assertIsNot(current, old)
            self.assertTrue(patch.stats()["current"])
            self.module.Layer.forward.__code__ = old
            self.assertFalse(patch.stats()["current"])
            self.module.Layer.forward.__code__ = current
            live = self.module.first
            self.module.first = kernel
            self.assertFalse(patch.stats()["current"])
            self.module.first = live
            self.assertTrue(patch.stats()["current"])
            self.assertEqual(self.alias([2]), 14)
        finally:
            patch.restore()
        self.assertEqual(self.alias([2]), 6)

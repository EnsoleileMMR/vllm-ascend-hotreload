"""Execution obligations of a live terminal and its dormant peers."""
import ast
from copy import deepcopy
from unittest import TestCase

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live.branch_calls import direct_branches, observe_selection, peers_reached, unselected
from vllm_ascend_hotreload.live.jit_scope import observers, shared_terminals
from vllm_ascend_hotreload.live.paths import recording_scope


class Dispatcher(TestCase):
    setUp = fixture.Revision.setUp
    install = fixture.Revision.install
    build = fixture.Revision.build

    def plan(self, target, current=None):
        return fixture.Revision.plan(self, target, current, force_joint=True)

    def test_existing_branch_is_installed_but_only_selected_path_gets_credit(self):
        src = fixture.BASE.split("class Layer:")[0] + """
class Layer:
    def forward(self, x):
        if x[0] < 0:
            return 0
        if len(x) > 1:
            first[(1,)](x)
        else:
            second[(1,)](x)
        return x[0]
"""
        src = src.replace("def first(x):", "def value():\n    return 1\n\n@triton.jit\ndef first(x):")
        src = src.replace("+= 1", "+= value()").replace("*= 2", "*= 1 + value()")
        self.install(src)
        old = self.module.first
        patch = self.build(src.replace("len(x) > 1", "len(x) > 2").replace("return 1", "return 1 + 0"))
        self.assertEqual(self.alias([2, 0]), 3)
        patch.install()
        try:
            self.assertIsNot(old, self.module.first)
            self.assertEqual(self.alias([-1]), 0)
            # No peer launched. Neither terminal may be excused here.
            self.assertEqual(unselected(patch.stats()["joint"]), set())
            self.assertEqual(self.alias([2, 0]), 4)
            row = patch.stats()["joint"]
            self.assertEqual(unselected(row), {fixture.NAME + ".first"})
            self.assertEqual(self.alias([2, 0, 0]), 3)
            self.assertEqual(unselected(patch.stats()["joint"]), set())
            patch.seal()
        finally:
            patch.restore()
        self.assertIs(old, self.module.first)
        self.assertEqual(self.alias([2, 0]), 3)


class SharedHelper(TestCase):
    def setUp(self):
        self.a, self.b = "pkg.a", "pkg.b"
        self.recipe = dict(
            dependencies={"pkg.left": ["pkg.a"], "pkg.right": ["pkg.b", "pkg.BLOCK"],
                          "pkg.a": ["pkg.helper"], "pkg.b": ["pkg.helper"]},
            launches=[self.a, self.b], parameters={self.b: {"BLOCK": 32}},
            changes=[dict(symbol="pkg."+name, kind=k, operation=op) for name, k, op in (
                ("left", "python", "observe"), ("right", "python", "observe"),
                ("a", "triton", "modify"), ("b", "triton", "modify"),
                ("helper", "triton", "add"), ("BLOCK", "constant", "modify"))])
        self.entries = [("runner.function.pkg."+name, dict(module="pkg", qualname=name,
                         jit_entry=True, dependencies={"dispatcher_required": ["ns::"+name]}))
                        for name in ("left", "right")]

    def test_only_attested_callers_and_shared_dependency(self):
        self.assertEqual(len(observers(self.recipe, self.entries)), 2)
        self.assertEqual(direct_branches(self.recipe), {self.a: ("pkg.left", "triton")})
        self.entries[0][1].pop("dependencies")
        self.assertFalse(observers(self.recipe, self.entries))
        for key in ("executors", "inferred_launches"):
            self.assertFalse(shared_terminals(dict(self.recipe, **{key: [self.a]})))
        self.recipe["dependencies"]["pkg.a"] = []
        self.assertFalse(shared_terminals(self.recipe))
        self.assertFalse(direct_branches(self.recipe))

    def test_absence_requires_both_selection_and_device_evidence(self):
        branches = direct_branches(self.recipe)
        def select(body):
            return observe_selection(ast.parse("def left(x): "+body).body[0],
                                     self.entries[0][1], "observe", branches)
        self.assertFalse(select("return run(a, x)"))
        reads = select("a[(1,)](x)")
        self.assertEqual(reads, {self.a: 0})
        groups = {self.a: [self.a, self.b]}
        self.assertFalse(peers_reached(groups, {self.a: 0, self.b: 0}, reads))
        self.assertFalse(peers_reached(groups, {self.a: 0, self.b: True}, reads))
        self.assertTrue(peers_reached(groups, {self.a: 0, self.b: 1}, reads))
        programs = {"a" * 64: 1}
        reference = {"1": {self.b: programs}}
        row = dict(in_graph=[self.a, self.b], branch_reads=reads,
                   launches={self.a: 0, self.b: 2}, captures={self.a: 0, self.b: 1},
                   recordings={"1": {self.a: 0, self.b: 1}}, binaries={"a" * 64: 2},
                   paths=dict(generation=2, warmup=deepcopy(reference), capture=reference))
        self.assertEqual(recording_scope(row, {"1"}, 2, skipped=unselected(row)),
                         {self.a: set(), self.b: {"1"}})
        for wrong in ({"branch_reads": {self.a: 1}}, {"branch_reads": {}}, {"binaries": {}},
                      {"eager_launches": {self.a: 1}}, {"captures": {self.a: 1, self.b: 1}}):
            item = dict(row, **wrong)
            with self.assertRaises(ValueError):
                recording_scope(item, {"1"}, 2, skipped=unselected(item))

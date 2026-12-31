"""A dormant launch must have an authenticated owner, not just zero calls."""
from copy import deepcopy
import unittest

from vllm_ascend_hotreload.live.branch_calls import direct_branches, skipped_on_all
from vllm_ascend_hotreload.managed.controller import _validate
from vllm_ascend_hotreload.managed.quick import parse


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.recipe = dict(changes=[
            dict(kind="python", operation="observe", symbol="m.dispatch"),
            dict(kind="triton", operation="modify", symbol="m.kernel")],
            dependencies={"m.dispatch": ["m.kernel"]}, launches=["m.kernel"])
        self.stats = dict(calls=0, installed=True, current=True, jit_observers={"runner.function.m.dispatch": ["m.kernel"]},
                          joint=dict(launches={"m.kernel": 0}, captures={"m.kernel": 0},
                                     helpers={}, branch_reads={"m.kernel": 0}))

    def test_unique_direct_eager_only(self):
        recipe = self.recipe
        self.assertFalse(direct_branches(recipe))
        self.assertEqual(direct_branches(recipe, eager=True), {"m.kernel": ("m.dispatch", "triton")})
        for key in ("executors", "executor_sites", "parameters", "inferred_launches"):
            self.assertFalse(direct_branches(dict(recipe, **{key: ["m.kernel"]}), eager=True))
        recipe["dependencies"]["m.extra"] = ["m.kernel"]
        self.assertFalse(direct_branches(recipe, eager=True))

    def test_no_credit_for_stale_binding_or_missing_launch(self):
        def check(stats):
            return skipped_on_all([{"active": {"stats": s}} for s in (self.stats, stats)])
        self.assertEqual(check(self.stats), ["m.kernel"])
        for key, value in (("installed", False), ("current", False), ("jit_observers", {})):
            with self.assertRaises(ValueError):
                check(dict(self.stats, **{key: value}))
        for key in ("captures", "launches", "branch_reads"):
            stale = deepcopy(self.stats)
            stale["joint"][key]["m.kernel"] = 1
            with self.assertRaises(ValueError):
                check(stale)

    def test_graph_rebuild_is_independent_and_trial_only(self):
        for options in ([], ["--joint"]):
            args = parse(["try", "--graph-scope", "rebuild", *options])
            self.assertEqual(args.graph_scope, "rebuild")
            self.assertEqual(args.joint, bool(options))
        for action, policy in (("apply", "rebuild"), ("trial", "ignore"), ("trial", None)):
            self.assertEqual(_validate(dict(action=action, graph_scope=policy)), "INVALID_FIELDS")

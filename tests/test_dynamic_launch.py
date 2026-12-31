"""Indirect signatures still require a live entry and a real launch receipt."""
import asyncio
from unittest.mock import patch
import unittest

from tests import test_joint_revision as cases
from vllm_ascend_hotreload.live.branch_calls import direct_branches
from vllm_ascend_hotreload.live.dependencies import index
from vllm_ascend_hotreload.managed import definition_plan, source
from vllm_ascend_hotreload.managed.restart import NeedsRebuild

SOURCE = """import triton

@triton.jit
def scale(x):
    return x + 1

@triton.jit
def first(x):
    x[0] = scale(x[0])

def route(operation, x):
    operation[(1,)](x)

class Layer:
    def forward(self, x):
        route(first, x)
        return x[0]
"""


class IndirectLaunch(unittest.TestCase):
    setUp = cases.Revision.setUp
    install = cases.Revision.install
    plan = cases.Revision.plan
    build = cases.Revision.build

    def test_helper_follows_indirect_launch_and_rolls_back(self):
        self.install(SOURCE)
        old = self.module.first
        patch = self.build(SOURCE.replace("x + 1", "x + 3"))
        terminal = cases.NAME + ".first"
        self.assertEqual(self.source["inferred_launches"], [terminal])
        self.assertEqual(self.source["launches"], [terminal])
        self.assertEqual(self.alias([2]), 3)
        patch.install()
        self.assertEqual(self.alias([2]), 5)
        j = patch.stats()["joint"]
        self.assertEqual(j["launches"], {terminal: 1})
        self.assertEqual(sum(j["binaries"].values()), 1)
        self.assertEqual(j["retired_calls"], 0)
        patch.seal()
        self.assertNotIn("run", vars(self.module.first))
        patch.restore()
        self.assertIs(self.module.first, old)
        self.assertEqual(self.alias([2]), 3)

    def test_indirect_addition_cannot_be_certified_unselected(self):
        self.install(SOURCE)
        target = SOURCE.replace("class Layer:", "@triton.jit\ndef alt(x): x[0] += 2\n\nclass Layer:").replace(
            "route(first, x)", "route(alt, x)")
        p = self.build(target)
        self.assertEqual(self.source["inferred_launches"], [cases.NAME + ".alt"])
        self.assertFalse(direct_branches(p.joint.recipe))
        self.assertFalse(direct_branches(self.source))
        p.install()
        self.assertEqual(self.alias([3]), 5)
        p.seal()
        p.restore()
        self.assertFalse(hasattr(self.module, "alt"))

    def test_dangling_kernel_has_no_entry(self):
        src = SOURCE.replace("route(first, x)", "pass")
        self.install(src)
        with self.assertRaises(NeedsRebuild):
            self.plan(src.replace("x + 1", "x + 3"))

    def test_passing_a_kernel_is_not_a_launch(self):
        src = SOURCE.replace("operation[(1,)](x)", "pass")
        self.install(src)
        patch = self.build(src.replace("x + 1", "x + 3"))
        patch.install()
        self.assertEqual(self.alias([4]), 4)
        self.assertEqual(patch.stats()["joint"]["launches"], {cases.NAME + ".first": 0})
        self.assertFalse(direct_branches(patch.joint.recipe))
        patch.restore()


TABLE = SOURCE.replace("route(first, x)", "route(operators['fast'], x)").replace(
    "class Layer:", "operators = {}\n\nclass Layer:")


class LiveTable(unittest.TestCase):
    setUp = cases.Revision.setUp
    install = cases.Revision.install
    build = cases.Revision.build

    def plan(self, target, current=None):
        (self.repo / cases.PATH).write_bytes(target.encode())
        self.lookups = []

        async def lookup(body):
            identity = body["identity"]
            if identity["kind"] == "jit_consumers":
                self.lookups.append(bool(identity.get("include_tables")))
                aliases = {}
                readers = index.consumers(identity["symbols"], aliases_out=aliases)
                row = {"matches": readers, "jit_aliases": aliases}
                if identity.get("include_tables"):
                    row["jit_tables"] = index.table_consumers(identity["symbols"] + readers)
                return source.joined_targets({"matches": []}, source.worker_targets([row, row]))
            return {"code": "OK", **source.lookup_targets(self.sites, **body)}

        msg = {"worktree": str(self.repo), "auto_resolve": True}
        return asyncio.run(definition_plan.resolve(self.ws, msg, 0, lookup, current=current))

    def test_live_table_reaches_indirect_launcher(self):
        self.install(TABLE)
        old = self.module.first
        self.module.operators["fast"] = old  # registered after import
        self.assertEqual(self.alias([9]), 10)
        candidate = self.build(TABLE.replace("x + 1", "x + 5"))
        self.assertEqual(self.lookups, [False, True])
        self.assertEqual(self.source["jit_tables"], [[cases.NAME + ".Layer.forward",
                         cases.NAME + ".operators", "fast", cases.NAME + ".first"]])
        self.assertIs(self.module.operators["fast"], old)
        candidate.install()
        self.assertIs(self.module.operators["fast"], self.module.first)
        self.assertEqual(self.alias([9]), 14)
        self.assertEqual(candidate.stats()["joint"]["launches"][cases.NAME + ".first"], 1)
        candidate.seal()
        candidate.restore()
        self.assertIs(self.module.operators["fast"], old)
        self.assertEqual(self.alias([9]), 10)

    def test_transient_or_missing_binding_is_not_an_entry(self):
        self.install(TABLE)
        with self.assertRaises(NeedsRebuild):
            self.plan(TABLE.replace("x + 1", "x + 5"))
        self.module.operators["fast"] = self.module.first
        original = self.plan

        def raced(*args, **kwargs):
            plan = original(*args, **kwargs)
            self.module.operators.clear()
            return plan

        with patch.object(self, "plan", raced), self.assertRaisesRegex(ValueError, "kernel table changed"):
            self.build(TABLE.replace("x + 1", "x + 5"))
        self.assertEqual(self.module.operators, {})

    def test_disagreeing_workers_do_not_expand(self):
        a = {"matches": [], "jit_tables": [["f", "table", "tile", "kernel"]]}
        self.assertEqual(source.worker_targets([a, {**a, "jit_tables": []}]), {"code": "OWNER_MISMATCH"})

    def test_no_extra_lookup_for_direct_function_argument(self):
        self.install(SOURCE)
        self.build(SOURCE.replace("x + 1", "x + 3"))
        self.assertEqual(self.lookups, [False])

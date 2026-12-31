"""Retire a deleted Python/Triton operator without unloading or rerunning its module."""
import sys
import unittest
from importlib import import_module
from types import ModuleType
from unittest.mock import patch

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.managed.restart import NeedsRebuild

OLD = "vllm_ascend.obsolete"
FILE = "vllm_ascend/obsolete.py"
PYTHON = """def launch(x):
    x[0] += 1
"""
TRITON = '''"""An independent operator module."""
from __future__ import annotations
import triton

@triton.jit
def old_kernel(x):
    x[0] += 1

def launch(x):
    old_kernel[(1,)](x)
'''
CALLER = """from vllm_ascend.obsolete import launch

class Layer:
    def forward(self, x):
        launch(x)
        return x[0]
"""
INLINE = """class Layer:
    def forward(self, x):
        x[0] += 7
        return x[0]
"""


class ModuleRetirement(unittest.TestCase):
    def start(self, provider=PYTHON, extra=None):
        app = fixture.Revision()
        self.addCleanup(app.doCleanups)
        app.setUp()
        app.install(CALLER, {FILE: provider, **(extra or {})})
        self.package = sys.modules["vllm_ascend"]
        self.old = self.package.obsolete = import_module(OLD)
        self.assertEqual(app.alias([2]), 3)
        (app.repo / FILE).unlink()
        return app

    def test_python_leaf_cannot_be_loaded_again_until_rollback(self):
        app = self.start()
        original, code = self.old.launch, self.old.launch.__code__
        rev = app.build(INLINE)
        self.assertEqual(app.source["retired_modules"], {OLD: "resident_import_blocked"})
        self.assertIs(import_module(OLD), self.old)
        rev.install()
        self.assertEqual(app.alias([2]), 9)
        rev.seal()
        self.assertTrue(rev.joint.owned())
        self.assertIs(self.old.launch, original)
        self.assertIs(self.old.launch.__code__, code)
        self.assertFalse(hasattr(app.module, "launch"))
        self.assertNotIn("obsolete", vars(self.package))
        with self.assertRaises(ModuleNotFoundError):
            import_module(OLD)
        with self.assertRaises(ImportError):
            from vllm_ascend import obsolete  # noqa: F401
        rev.restore()
        self.assertIs(import_module(OLD), self.old)
        self.assertIs(self.package.obsolete, self.old)
        self.assertIs(app.module.launch, original)
        self.assertEqual(app.alias([2]), 3)

    def test_fused_replacement_uses_the_new_module_during_capture(self):
        app = self.start(TRITON)
        target = CALLER.replace("obsolete", "replacement")
        (app.repo / "vllm_ascend/replacement.py").write_bytes(
            TRITON.replace("old_kernel", "new_kernel").replace("+= 1", "+= 6").encode())
        rev = app.build(target, capture=True)
        rev.install()
        app.capture = True
        before = rev.joint.capture_vector()
        self.assertEqual(app.alias([2]), 8)
        rev.joint.record(1, before, rev.joint.capture_vector())
        self.assertEqual(rev.joint.retired_calls, 0)
        self.assertEqual(rev.joint.launches["vllm_ascend.replacement.new_kernel"], 1)
        rev.seal()
        self.assertIs(app.module.launch, import_module("vllm_ascend.replacement").launch)
        rev.restore()
        self.assertNotIn("vllm_ascend.replacement", sys.modules)
        self.assertIs(app.module.launch, self.old.launch)
        self.assertEqual(app.alias([2]), 3)

    def test_retired_jit_execution_is_observable_until_seal(self):
        app = self.start(TRITON)
        rev = app.build(INLINE)
        rev.install()
        self.old.launch([0])
        self.assertEqual(rev.joint.retired_calls, 1)
        rev.restore()
        self.assertNotIn("run", vars(self.old.old_kernel))

    def test_successor_does_not_resurrect_the_retired_leaf(self):
        app = self.start(TRITON)
        first = app.build(INLINE)
        first.install()
        self.assertEqual(app.alias([2]), 9)
        first.seal()
        second = app.build(INLINE.replace("+= 7", "+= 9"), prior=first)
        second.install()
        self.assertEqual(app.alias([2]), 11)
        second.seal()
        with self.assertRaises(ModuleNotFoundError):
            import_module(OLD)
        second.restore()
        self.assertTrue(first.joint.owned())
        self.assertEqual(app.alias([2]), 9)
        with self.assertRaises(ModuleNotFoundError):
            import_module(OLD)
        first.restore()
        self.assertIs(import_module(OLD), self.old)
        self.assertEqual(app.alias([2]), 3)

    def test_retained_or_lazy_import_in_candidate_is_rejected(self):
        app = self.start()
        for target in (CALLER, "from .obsolete import launch\n" + INLINE,
                       INLINE.replace("x[0] +=", "from vllm_ascend.obsolete import launch\n        x[0] +=")):
            with self.subTest(target=target), self.assertRaises(NeedsRebuild) as failed:
                app.plan(target)
            expected = "NO_LAUNCHER" if target == CALLER else "REMOVED_DEPENDENCY"
            self.assertIn(expected, [r["code"] for r in failed.exception.report["blockers"]])
        self.assertIs(import_module(OLD), self.old)

    def test_an_unedited_local_import_must_not_be_left_broken(self):
        app = self.start(extra={"vllm_ascend/other.py": (
            "def optional(x):\n    from .obsolete import launch\n    launch(x)\n")})
        with self.assertRaisesRegex(ValueError, "unchanged caller"):
            app.build(INLINE)
        self.assertEqual(app.alias([2]), 3)

    def test_unowned_alias_and_late_registration_block_before_publication(self):
        app = self.start()
        plugin = ModuleType("accelerator_plugin")
        plugin.saved = self.old.launch
        with (patch.dict(sys.modules, accelerator_plugin=plugin),
              self.assertRaisesRegex(ValueError, "external module")):
            app.build(INLINE)
        rev = app.build(INLINE)
        app.layer.saved = (self.old.launch,)
        with self.assertRaisesRegex(ValueError, "still bound"):
            rev.install()
        rev.restore()
        self.assertEqual(app.alias([2]), 3)
        self.assertIs(import_module(OLD), self.old)

    def test_import_side_effects_are_not_dropped_or_replayed(self):
        app = self.start("registered = []\nregistered.append('startup')\n" + PYTHON)
        with self.assertRaises(NeedsRebuild) as failed:
            app.plan(INLINE)
        self.assertEqual(failed.exception.report["blockers"][0]["code"], "REMOVE_MODULE")
        self.assertEqual(self.old.registered, ["startup"])
        self.assertEqual(app.alias([2]), 3)

    def test_one_used_kernel_retires_with_its_inactive_siblings(self):
        app = self.start(TRITON + "\n@triton.jit\ndef dormant(x):\n    x[0] += 2\n")
        dormant = self.old.dormant
        rev = app.build(INLINE)
        rev.install()
        self.assertEqual(app.alias([1]), 8)
        rev.seal()
        self.assertEqual(rev.joint.retired_calls, 0)
        rev.restore()
        self.assertIs(self.old.dormant, dormant)
        self.assertEqual(app.alias([1]), 2)

    def test_external_holder_acquired_after_prepare_is_detected(self):
        app = self.start()
        rev = app.build(INLINE)
        plugin = ModuleType("external_runtime")
        plugin.saved = self.old.launch
        with (patch.dict(sys.modules, external_runtime=plugin),
              self.assertRaisesRegex(ValueError, "external module")):
            rev.install()
        rev.restore()
        self.assertEqual(app.alias([2]), 3)

    def test_unknown_module_state_is_not_unloaded(self):
        app = self.start()
        self.old.handles = []
        with self.assertRaisesRegex(ValueError, "unverified state"):
            app.build(INLINE)
        self.assertIs(import_module(OLD), self.old)
        self.assertEqual(app.alias([2]), 3)

"""A direct launch changes its cached constexpr tuple and its Triton ABI together."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests import test_joint_revision as fixture


# StateCopyJitKernel stores the compiled program and the explicit constants
# the CANN launcher expects, and its caller consumes compiled[grid](..., *constants).
BASE = ("from __future__ import annotations\n" + fixture.EXECUTOR
        .replace("first(x):", "first(x, BLOCK_SIZE: tl.constexpr):")
        .replace("+= 1", "+= BLOCK_SIZE // 256")
        .replace("warmup(grid=(1,))", "warmup(grid=(1,), BLOCK_SIZE=256)")
        .replace("compiled, ()", "compiled, (256,)"))
TILED = BASE.replace("BLOCK_SIZE=256", "BLOCK_SIZE=512").replace("(256,)", "(512,)")
PACKED = (TILED.replace("BLOCK_SIZE: tl.constexpr)", "BLOCK_SIZE: tl.constexpr, PACK: tl.constexpr)")
          .replace("BLOCK_SIZE // 256", "BLOCK_SIZE // 256 * PACK")
          .replace("BLOCK_SIZE=512)", "BLOCK_SIZE=512, PACK=2)")
          .replace("(512,)", "(512, 2)"))


class ExecutorConstants(unittest.TestCase):
    def setUp(self):
        app = self.app = fixture.Revision()
        self.addCleanup(app.doCleanups)
        app.setUp()
        self.programs = []

        def warmup(kernel, *, grid, **constexprs):
            program = fixture.Program(kernel.fn)
            names = kernel.fn.__code__.co_varnames[:kernel.fn.__code__.co_argcount]
            program.src = SimpleNamespace(
                fn=kernel, signature={name: "constexpr" if name in constexprs else "i32" for name in names},
                constants={(names.index(name),): value for name, value in constexprs.items()})
            self.programs.append(program)
            return program

        self.warmup = warmup
        mocked = patch.object(fixture.Kernel, "warmup", warmup, create=True)
        mocked.start()
        self.addCleanup(mocked.stop)
        app.install(BASE)
        self.original = app.layer._kernel
        self.assertEqual(app.alias([2]), 3)
        self.original.executor("other")

    def test_retile_then_add_constexpr_and_restore_both_tables(self):
        app = self.app
        initial = self.original._compiled_cache.copy()
        first = app.build(TILED, capture=True)
        first.install()
        self.assertEqual(len(self.programs), 4)
        self.assertEqual(sum(first.joint.launches.values()), 0)
        app.capture = True
        before = first.joint.capture_vector()
        self.assertEqual(app.alias([2]), 4)
        first.joint.record(1, before, first.joint.capture_vector())
        first.seal()
        app.capture = False
        middle = app.layer._kernel
        self.assertIsNot(middle, self.original)
        self.assertEqual(middle.executor("other")[1], (512,))
        second = app.build(PACKED, prior=first)
        second.install()
        self.assertEqual(app.alias([2]), 6)
        self.assertEqual(app.layer._kernel.executor("lazy")[1], (512, 2))
        second.seal()
        self.assertEqual(app.alias([2]), 6)
        self.assertEqual(len(self.programs), 7)
        self.assertEqual(self.original._compiled_cache, initial)
        second.restore()
        self.assertIs(app.layer._kernel, middle)
        self.assertEqual(app.alias([2]), 4)
        first.restore()
        self.assertIs(app.layer._kernel, self.original)
        self.assertEqual(self.original._compiled_cache, initial)
        self.assertEqual(app.alias([2]), 3)

    def test_bad_compiler_evidence_for_later_key_aborts_before_publish(self):
        for defect in ("owner", "signature", "value", "missing"):
            with self.subTest(defect=defect):
                built = []

                def warmup(kernel, **kw):
                    program = self.warmup(kernel, **kw)
                    built.append(program)
                    if len(built) == 2:
                        if defect == "owner":
                            program.src.fn = self.original.kernel
                        elif defect == "signature":
                            program.src.signature["PACK"] = "i32"
                        elif defect == "value":
                            program.src.constants[2,] = 2.0
                        else:
                            del program.src
                    return program

                rev = self.app.build(PACKED)
                with patch.object(fixture.Kernel, "warmup", warmup), self.assertRaisesRegex(
                        ValueError, "constants changed"):
                    rev.install()
                self.assertEqual(len(built), 2)
                self.assertFalse(rev.joint.slots.written)
                rev.restore()
                self.assertIs(self.app.layer._kernel, self.original)
                self.assertEqual(self.app.alias([2]), 3)

    def test_caller_cannot_keep_the_old_tile_or_change_constant_order(self):
        for args in ("256, 2", "2, 512", "512, 2.0", "2, BLOCK_SIZE=256"):
            with self.subTest(args=args):
                rev = self.app.build(PACKED.replace("](x, *constants)", "](x, " + args + ")"))
                rev.install()
                data = [3]
                with self.assertRaisesRegex(RuntimeError, "launch ABI mismatch"):
                    self.app.alias(data)
                self.assertEqual(data, [3])
                self.assertEqual(sum(rev.joint.launches.values()), 0)
                rev.restore()

    def test_compiler_cannot_reuse_parent_constants_for_different_binary(self):
        rev = self.app.build(TILED.replace("(512,)", "(256,)"))
        with self.assertRaisesRegex(ValueError, "constants changed"):
            rev.install()
        self.assertFalse(rev.joint.slots.written)
        rev.restore()

    def test_changing_any_other_persistent_write_stays_blocked(self):
        target = TILED.replace("compiled =", "self.active_tile = 512\n        compiled =")
        with self.assertRaises(fixture.restart.NeedsRebuild) as error:
            self.app.plan(target)
        self.assertIn("PERSISTENT_WRITE", str(error.exception.report["blockers"]))
        self.assertFalse(hasattr(self.original, "active_tile"))

    def test_late_raw_program_does_not_silently_adopt_an_incompatible_abi(self):
        rev = self.app.build(PACKED)
        rev.install()
        self.assertEqual(self.app.alias([2]), 6)
        rev.seal()
        active = self.app.layer._kernel
        for alias in (active._compiled_cache, active.executor("known"), active.executor("known")[0]):
            self.app.layer.saved = alias
            with self.assertRaisesRegex(RuntimeError, "new external binding"):
                rev.restore()
            self.assertIs(self.app.layer._kernel, active)
            self.assertEqual(self.app.alias([2]), 6)
            del self.app.layer.saved
        rev.restore()
        self.assertEqual(self.app.alias([2]), 3)

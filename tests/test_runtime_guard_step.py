"""An edited V2 execute_model retains both inference mode and the Ascend wave guard."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from tests.test_runtime_guard import HOOKS, LOCATION, RUNNER
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import analyze, matches, method_factory

GUARD = """
import functools

def runtime_guard_step(execute_model_fn):
    @functools.wraps(execute_model_fn)
    def wrapper(self, scheduler_output, *args, **kwargs):
        self.steps.append(("begin", self.torch.is_inference_mode_enabled()))
        try:
            return execute_model_fn(self, scheduler_output, *args, **kwargs)
        finally:
            self.steps.append(("end", self.torch.is_inference_mode_enabled()))
    return wrapper
"""
BEFORE = """
class Parent:
    def execute_model(self, x):
        self.steps.append(("body", torch.is_inference_mode_enabled()))
        if x < 0:
            raise ArithmeticError("probe")
        return x + 1

class NPUModelRunner(Parent):
    @torch.inference_mode()
    @runtime_guard_step
    def execute_model(self, scheduler_output, *, scale=2):
        return super().execute_model(scheduler_output) * scale
"""
AFTER = BEFORE.replace(" * scale", " * scale + 1")


class StepMethod(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / LOCATION
        path.parent.mkdir(parents=True)
        path.write_text(BEFORE, encoding="utf8")
        hooks = types.ModuleType(HOOKS)
        runner = types.ModuleType(RUNNER)
        modules = patch.dict(sys.modules, {HOOKS: hooks, RUNNER: runner})
        modules.start()
        self.addCleanup(modules.stop)
        exec(GUARD, vars(hooks))
        runner.torch = torch
        runner.runtime_guard_step = hooks.runtime_guard_step
        runner.__file__ = str(path)
        exec(compile(BEFORE, str(path), "exec"), vars(runner))
        self.obj = runner.NPUModelRunner()
        self.obj.steps = []
        self.obj.torch = torch
        self.edit = analyze(LOCATION, BEFORE, AFTER)
        self.original = self.obj.execute_model
        self.identity = self.edit.identity()

    def test_order_inference_super_and_original_unchanged(self):
        before = torch.is_inference_mode_enabled()
        self.assertTrue(matches(self.original, self.identity))
        guard = self.original.__wrapped__
        body = guard.__wrapped__
        replace = method_factory(self.identity, self.edit.source)(self.original)
        self.assertEqual(self.obj.steps, [])
        self.assertEqual(replace(self.original, 4), 11)
        self.assertEqual(self.obj.execute_model(4), 10)
        with self.assertRaises(ArithmeticError):
            replace(self.original, -1)
        self.assertIs(self.original.__wrapped__, guard)
        self.assertIs(guard.__wrapped__, body)
        self.assertEqual(self.obj.steps, [("begin", True), ("body", True), ("end", True)] * 3)
        self.assertEqual(torch.is_inference_mode_enabled(), before)

    def test_no_grad_launcher_preserves_the_actual_wrapper(self):
        module = types.ModuleType("vllm_ascend.example")
        module.torch = torch
        source = """class Launcher:
    @torch.no_grad()
    def call(self, value):
        return value + 1, torch.is_grad_enabled()
"""
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {module.__name__: module}):
            path = Path(tmp) / "example.py"
            path.write_text(source, encoding="utf8")
            exec(compile(source, str(path), "exec"), vars(module))
            edit = analyze("vllm_ascend/example.py", source, source.replace("+ 1", "+ 2"))
            target = module.Launcher().call
            original = target.__wrapped__
            factory = method_factory(edit.identity(), edit.source)(target)
            with torch.enable_grad():
                self.assertEqual(factory(target, 3), (5, False))
                self.assertTrue(torch.is_grad_enabled())
            wrong = types.MethodType(torch.inference_mode()(original), target.__self__)
            self.assertFalse(matches(wrong, edit.identity()))

    def test_never_drop_or_replace_the_context(self):
        guard = self.original.__wrapped__
        for wrong in [guard, guard.__wrapped__, torch.no_grad()(guard), torch.inference_mode(False)(guard),
                      torch.inference_mode()(guard.__wrapped__)]:
            self.assertFalse(matches(types.MethodType(wrong, self.obj), self.identity))
        with patch.object(self.original.__func__, "__wrapped__", guard.__wrapped__):
            self.assertFalse(matches(self.original, self.identity))
        with patch.object(sys.modules[RUNNER], "runtime_guard_step", lambda x: x):
            self.assertFalse(matches(self.original, self.identity))
        self.assertEqual(self.obj.steps, [])

    def test_sites_reports_the_checked_method_not_the_wrapper_file(self):
        from vllm_ascend_hotreload.live.sites import Target
        target = Target(self.obj, "execute_model", False)
        self.assertEqual(target.describe()["source_path"], LOCATION)
        with patch.object(sys.modules[RUNNER], "runtime_guard_step", lambda x: x):
            self.assertNotIn("source_path", target.describe())

    def test_other_decorator_stacks_are_not_authorized(self):
        for symbol in ("@torch.no_grad()", "@torch.inference_mode(False)", "@another"):
            with self.assertRaises(Rejected):
                analyze(LOCATION, BEFORE.replace("@torch.inference_mode()", symbol),
                        AFTER.replace("@torch.inference_mode()", symbol))

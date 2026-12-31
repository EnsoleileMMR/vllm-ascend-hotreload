"""Only the installed V2 sample guard may wrap an editable sample_tokens body."""
import functools
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import analyze, matches, method_factory

RUNNER = "vllm_ascend.worker.v2.model_runner"
HOOKS = "vllm_ascend.observability.runtime_guard.hooks"
LOCATION = RUNNER.replace(".", "/") + ".py"
GUARD = """
import functools

def runtime_guard_sample_tokens(sample_tokens_fn):
    @functools.wraps(sample_tokens_fn)
    def wrapper(self, grammar_output):
        self.guard_calls += 1
        if getattr(self, "skip", False):
            return 0
        return sample_tokens_fn(self, grammar_output) * 2
    return wrapper
"""
BEFORE = """
class Parent:
    def sample_tokens(self, grammar_output):
        return grammar_output + 3

class NPUModelRunner(Parent):
    guard_calls = 0

    def _finalize_dump_data(self):
        return None

    @runtime_guard_sample_tokens
    def sample_tokens(self, grammar_output):
        self._finalize_dump_data()
        return super().sample_tokens(grammar_output) + 1
"""
AFTER = BEFORE.replace(" + 1", " + 7")


class GuardedMethod(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "model_runner.py"
        path.write_text(BEFORE, encoding="utf8")
        hooks, runner = types.ModuleType(HOOKS), types.ModuleType(RUNNER)
        modules = patch.dict(sys.modules, {HOOKS: hooks, RUNNER: runner})
        modules.start()
        self.addCleanup(modules.stop)
        exec(GUARD, vars(hooks))
        runner.runtime_guard_sample_tokens = hooks.runtime_guard_sample_tokens
        runner.__file__ = str(path)
        exec(compile(BEFORE, str(path), "exec"), vars(runner))
        self.obj = runner.NPUModelRunner()
        self.edit = analyze(LOCATION, BEFORE, AFTER)
        self.original = self.obj.sample_tokens
        self.identity = self.edit.identity()

    def test_guard_runs_once_with_original_closure_untouched(self):
        self.assertTrue(matches(self.original, self.identity))
        prepare = method_factory(self.identity, self.edit.source)
        changed = prepare(self.original)
        self.assertEqual(self.obj.guard_calls, 0)
        self.assertEqual(changed(self.original, grammar_output=4), 28)
        self.assertEqual(self.obj.guard_calls, 1)
        self.assertEqual(self.obj.sample_tokens(4), 16)
        self.assertEqual(self.obj.guard_calls, 2)
        with self.assertRaisesRegex(RuntimeError, "receiver"):
            changed(type(self.obj)().sample_tokens, 4)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local CPython events")
    def test_named_probe_observes_guarded_body_and_changed_predicate_only(self):
        from vllm_ascend_hotreload.live.definitions import Definitions
        from vllm_ascend_hotreload.live.restored import Restored
        from vllm_ascend_hotreload.live.sites import Target
        edit = analyze(LOCATION, BEFORE, BEFORE.replace(
            "        self._finalize_dump_data()",
            "        if self.debugger is not None:\n            self._finalize_dump_data()"))
        site = "runner.sample_tokens"
        plan = types.SimpleNamespace(site="main", capture_owners=(), recapture=False, variant="v1",
                                     targets=(site,), kind="python")
        factory = method_factory(edit.identity(), edit.source)
        patch = Definitions(plan, {site: Target(self.obj, "sample_tokens", False)}, {site: factory}, plain=True)
        patch.install_plain()
        self.addCleanup(patch.restore)
        self.obj.debugger = None
        probe = Restored(patch, plan, reverting=False)
        try:
            probe.start(patch, observe_body=True)
            probe.window.select(probe, dict(execution="coverage", parameters=["arg.grammar_output"]), {site})
            self.obj.skip = True
            self.assertEqual(self.obj.sample_tokens(8), 0)
            self.obj.skip = False
            self.assertEqual(self.obj.sample_tokens(4), 16)
        finally:
            probe.close()
        self.assertTrue(patch._owned())
        report = probe.window.details(probe.expected, probe.snapshot())[site]
        self.assertEqual(self.obj.guard_calls, 2)
        self.assertEqual(report["coverage"]["hit_points"], 1, report)
        self.assertTrue(report["coverage"]["points"][0]["path"].endswith(".test"), report)
        self.assertEqual(report["coverage"]["points"][0]["count"], 1, report)
        self.assertEqual(report["arguments"]["grammar_output"]["count"], 1)

    def test_reject_impostor_wrapper_and_bare_function(self):
        def intermediary(fn):
            @functools.wraps(fn)
            def shell(self, grammar_output):
                return fn(self, grammar_output)
            return shell
        bare = self.original.__wrapped__
        for wrong in (bare, intermediary(bare), intermediary(self.original.__func__)):
            self.assertFalse(matches(types.MethodType(wrong, self.obj), self.identity))

    def test_reject_mutated_guard(self):
        installed = self.original.__func__
        with patch.object(installed, "__wrapped__", self.obj.__class__.__base__.sample_tokens):
            self.assertFalse(matches(self.original, self.identity))
        with patch.object(sys.modules[HOOKS], "runtime_guard_sample_tokens", lambda x: x):
            self.assertFalse(matches(self.original, self.identity))
        with patch.object(sys.modules[RUNNER], "runtime_guard_sample_tokens", lambda x: x):
            self.assertFalse(matches(self.original, self.identity))

    def test_reject_other_methods_and_decorator_combinations(self):
        with self.assertRaises(Rejected):
            analyze("vllm_ascend/worker/model_runner.py", BEFORE, AFTER)
        for old, new in (("NPUModelRunner", "Other"), ("sample_tokens(", "other("),
                         ("@runtime_guard", "@other\n    @runtime_guard")):
            with self.assertRaises(Rejected):
                analyze(LOCATION, BEFORE.replace(old, new), AFTER.replace(old, new))

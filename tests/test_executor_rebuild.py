"""Run changed direct launchers through the resolver and Worker undo log on CPU."""
import gc
import unittest
import weakref
from copy import copy
from unittest.mock import patch

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed.restart import NeedsRebuild


def with_bias(source, value=7):
    return (source.replace("first(x):", "first(x, bias):")
            .replace("+= 1", "+= bias")
            .replace("](x, *constants)", f"](x, {value}, *constants)"))


def with_factory(source, *, unsafe=False):
    other = source[source.index("class Cached:"):source.index("class Layer:")]
    other = other.replace("Cached", "Fast").replace("grid=(1,)", "grid=(2,)")
    if unsafe:
        other = other.replace("self.kernel = kernel", "self.kernel = kernel\n        register(self)")
    return source.replace("class Layer:", other + "class Layer:")


class ExecutorRebuild(unittest.TestCase):
    def start(self, source=fixture.EXECUTOR, extra=None):
        app = fixture.Revision()
        self.addCleanup(app.doCleanups)
        app.setUp()
        programs = self.programs = []

        def warmup(kernel, grid):
            programs.append(grid)
            return fixture.Program(kernel.fn)

        warm = patch.object(fixture.Kernel, "warmup", warmup, create=True)
        warm.start()
        self.addCleanup(warm.stop)
        app.install(source, extra)
        self.assertEqual(app.alias([2]), 3)
        return app

    def test_abi_change_rebuilds_all_keys_once_and_preserves_aliases(self):
        source = fixture.EXECUTOR.replace(
            "class Cached:", "class Cached:\n    __slots__ = ('kernel', '_compiled_cache')")
        app = self.start(source)
        original = app.layer._kernel
        original.executor("another")
        cache, kernel = original._compiled_cache, original.kernel
        other = copy(app.layer)
        app.sites["model.other.forward"] = Target(other, "forward", True)
        saved = app.layer.saved = (original, original.kernel, original.executor)
        rev = app.build(with_bias(source), capture=True)
        self.assertIs(app.layer._kernel, original)
        rev.install()
        self.assertTrue(rev.joint.owned())
        self.assertEqual(len(self.programs), 4)
        self.assertEqual(sum(rev.joint.launches.values()), 0)
        self.assertIs(original.kernel, kernel)
        self.assertIs(original._compiled_cache, cache)
        app.capture = True
        before = rev.joint.capture_vector()
        self.assertEqual(app.alias([1]), 8)
        self.assertEqual(other.forward([2]), 9)
        rev.joint.record(1, before, rev.joint.capture_vector())
        app.module.shallow = copy(app.layer)
        rev.seal()
        active = app.layer._kernel
        self.assertIsNot(active, original)
        self.assertIs(other._kernel, active)
        self.assertIs(app.module.shallow._kernel, active)
        self.assertIs(app.layer.saved[0], active)
        self.assertIs(app.layer.saved[1], app.module.first)
        self.assertIs(app.layer.saved[2].__self__, active)
        self.assertEqual(rev.joint.stats()["rebuilt_executors"], 1)
        self.assertEqual(rev.joint.stats()["compiled_programs"], 2)
        self.assertEqual(rev.joint.stats()["invalidated_caches"], 1)
        self.assertEqual(len(self.programs), 4)
        self.assertNotIn("run", vars(active.kernel))
        rev.restore()
        self.assertIs(app.layer._kernel, original)
        self.assertIs(app.layer.saved, saved)
        self.assertIs(app.module.shallow._kernel, original)
        self.assertIs(other._kernel, original)
        self.assertIs(original._compiled_cache, cache)
        self.assertEqual(app.alias([2]), 3)

    def test_factory_only_uses_the_new_precompiled_route_and_restores_the_constructor(self):
        source = with_factory(fixture.EXECUTOR)
        app = self.start(source)
        old = app.layer._kernel
        code = app.module.Layer.__init__.__code__
        rev = app.build(source.replace("= Cached(first)", "= Fast(first)"))
        rev.install()
        self.assertEqual(self.programs, [(1,), (2,)])
        self.assertEqual(app.alias([2]), 3)
        rev.seal()
        self.assertIs(type(app.layer._kernel), app.module.Fast)
        self.assertIs(type(app.module.Layer()._kernel), app.module.Fast)
        self.assertEqual(sum(rev.joint.launches.values()), 1)
        rev.restore()
        self.assertIs(app.module.Layer.__init__.__code__, code)
        self.assertIs(app.layer._kernel, old)
        self.assertIs(type(app.module.Layer()._kernel), app.module.Cached)

    def test_new_kernel_can_replace_a_withdrawn_kernel_at_the_factory(self):
        app = self.start()
        original = app.layer._kernel
        target = with_bias(fixture.EXECUTOR).replace("first", "fused")
        rev = app.build(target)
        rev.install()
        self.assertEqual(app.alias([1]), 8)
        rev.seal()
        self.assertFalse(hasattr(app.module, "first"))
        self.assertIs(app.layer._kernel.kernel, app.module.fused)
        self.assertIsNot(app.layer._kernel, original)
        self.assertEqual(rev.joint.launches[fixture.NAME + ".fused"], 1)
        self.assertEqual(rev.joint.retired_calls, 0)
        rev.restore()
        self.assertFalse(hasattr(app.module, "fused"))
        self.assertIs(app.layer._kernel, original)
        self.assertIs(original.kernel, app.module.first)
        self.assertEqual(app.alias([1]), 2)

    def test_redirecting_one_executor_leaves_the_other_kernel_user_unchanged(self):
        source = fixture.EXECUTOR + """
class Another:
    def __init__(self):
        self.other = Cached(first)
"""
        app = self.start(source)
        app.module.unaffected = app.module.Another()
        other = app.module.unaffected.other
        previous = other.executor("known")
        target = source.replace("class Cached:", "@triton.jit\ndef fast(x):\n    x[0] += 5\n\nclass Cached:")
        rev = app.build(target.replace("self._kernel = Cached(first)", "self._kernel = Cached(fast)"))
        rev.install()
        self.assertEqual(app.alias([2]), 7)
        rev.seal()
        self.assertIs(app.module.unaffected.other, other)
        self.assertIs(other.executor("known"), previous)
        self.assertIs(other.kernel, app.module.first)
        self.assertIs(app.layer._kernel.kernel, app.module.fast)
        rev.restore()
        self.assertIs(app.layer._kernel.kernel, other.kernel)

    def test_new_provider_and_retired_provider_move_with_the_cached_launcher(self):
        provider, body = fixture.EXECUTOR.split("class Cached:")
        startup = "from vllm_ascend.old_op import first\nclass Cached:" + body
        app = self.start(startup, {"vllm_ascend/old_op.py": provider})
        old = app.layer._kernel
        (app.repo / "vllm_ascend/old_op.py").unlink()
        (app.repo / "vllm_ascend/new_op.py").write_bytes(
            provider.replace("first", "fused").replace("+= 1", "+= 9").encode())
        target = startup.replace("old_op", "new_op").replace("first", "fused")
        rev = app.build(target)
        rev.install()
        self.assertEqual(app.alias([2]), 11)
        rev.seal()
        self.assertIs(app.layer._kernel.kernel, app.module.fused)
        self.assertEqual(rev.joint.launches["vllm_ascend.new_op.fused"], 1)
        self.assertEqual(rev.joint.retired_calls, 0)
        rev.restore()
        self.assertIs(app.layer._kernel, old)
        self.assertIs(app.module.first, old.kernel)
        self.assertEqual(app.alias([2]), 3)

    def test_compile_body_alone_rebuilds_an_unchanged_imported_kernel(self):
        provider, body = fixture.EXECUTOR.split("class Cached:")
        source = "from vllm_ascend.provider import first\nclass Cached:" + body
        app = self.start(source, {"vllm_ascend/provider.py": provider})
        old = app.layer._kernel
        old.executor("other")
        cache = old._compiled_cache
        compile_method = app.module.Cached.compile
        code = compile_method.__code__
        target = source.replace("warmup(grid=(1,))", "warmup(grid=(2,))")
        rev = app.build(target, capture=True)
        self.assertEqual(app.source["executor_methods"], [fixture.NAME + ".Cached.compile"])
        self.assertIs(app.layer._kernel, old)
        self.assertIs(compile_method.__code__, code)
        observed = []

        def warmup(kernel, grid):
            self.assertIs(app.layer._kernel, old)
            self.assertIs(compile_method.__code__, code)
            self.assertIsNot(kernel, old.kernel)
            self.assertIs(old._compiled_cache, cache)
            observed.append(grid)
            return fixture.Program(kernel.fn)

        with patch.object(fixture.Kernel, "warmup", warmup):
            rev.install()
        self.assertEqual(observed, [(2,), (2,)])
        self.assertEqual(sum(rev.joint.launches.values()), 0)
        app.capture = True
        before = rev.joint.capture_vector()
        self.assertEqual(app.alias([2]), 3)
        rev.joint.record(1, before, rev.joint.capture_vector())
        rev.seal()
        self.assertIsNot(app.layer._kernel, old)
        self.assertIs(app.module.Cached.compile, compile_method)
        app.layer._kernel.executor("later")
        self.assertEqual(self.programs[-1], (2,))
        self.assertNotIn("later", cache)
        rev.restore()
        self.assertIs(app.layer._kernel, old)
        self.assertIs(old._compiled_cache, cache)
        self.assertIs(compile_method.__code__, code)

    def test_prepare_abort_and_second_key_failure_publish_nothing(self):
        app = self.start()
        old = app.layer._kernel
        old.executor("other")
        snapshot = old._compiled_cache.copy()
        code = app.module.Cached.compile.__code__
        target = fixture.EXECUTOR.replace("warmup(grid=(1,))", "warmup(grid=(2,))")
        app.build(target).restore()
        rev = app.build(target)
        failures = [fixture.Program(old.kernel.fn), RuntimeError("second key failed")]
        with (patch.object(fixture.Kernel, "warmup", side_effect=failures),
              self.assertRaisesRegex(RuntimeError, "second key failed")):
            rev.install()
        self.assertFalse(rev.joint.slots.written)
        self.assertIs(app.module.Cached.compile.__code__, code)
        self.assertIs(app.layer._kernel, old)
        self.assertIs(app.module.first, old.kernel)
        self.assertEqual(old._compiled_cache, snapshot)
        rev.restore()
        self.assertEqual(app.alias([2]), 3)

    def test_dispatch_method_change_runs_on_the_actual_rebuilt_holder(self):
        app = self.start()
        original = app.layer._kernel
        target = fixture.EXECUTOR.replace(
            "return self._get_or_compile(key)",
            "if key == 'invalid':\n            raise ValueError('bad key')\n        return self._get_or_compile(key)")
        rev = app.build(target)
        rev.install()
        self.assertEqual(app.alias([2]), 3)
        rev.seal()
        self.assertIsNot(app.layer._kernel, original)
        with self.assertRaisesRegex(ValueError, "bad key"):
            app.layer._kernel.executor("invalid")
        rev.restore()
        self.assertIs(app.layer._kernel, original)
        original.executor("invalid")

    def test_key_drift_fails_before_publishing_a_compiler_change(self):
        app = self.start()
        old = app.layer._kernel
        target = fixture.EXECUTOR.replace("compiled = self.kernel", "key = 'wrong'\n        compiled = self.kernel")
        rev = app.build(target)
        with self.assertRaisesRegex(RuntimeError, "stale or unowned"):
            rev.install()
        self.assertFalse(rev.joint.slots.written)
        self.assertIs(app.layer._kernel, old)
        self.assertNotIn("wrong", old._compiled_cache)
        rev.restore()

    def test_a_handle_from_another_retiring_layer_is_also_stale(self):
        app = self.start()
        other = app.module.Layer()
        app.sites["model.other.forward"] = Target(other, "forward", True)
        other.forward([2])
        a, b = app.layer._kernel, other._kernel
        handles = [h._compiled_cache["known"][0] for h in (b, a)]
        self.assertIsNot(*handles)
        rev = app.build(fixture.EXECUTOR.replace("warmup(grid=(1,))", "warmup(grid=(2,))"))
        with (patch.object(fixture.Kernel, "warmup", side_effect=handles),
              self.assertRaisesRegex(RuntimeError, "stale or unowned")):
            rev.install()
        self.assertFalse(rev.joint.slots.written)
        rev.restore()
        self.assertIs(app.layer._kernel, a)
        self.assertIs(other._kernel, b)

    def test_shared_class_method_cannot_change_an_unverified_receiver(self):
        app = self.start()
        other = app.module.Cached(app.module.first)
        code = app.module.Cached.compile.__code__
        target = fixture.EXECUTOR.replace("warmup(grid=(1,))", "warmup(grid=(2,))")
        for reference in (other, other.compile):
            app.layer.untracked = reference
            with self.assertRaisesRegex(ValueError, "unverified shared executor receiver"):
                app.build(target)
        self.assertIs(app.module.Cached.compile.__code__, code)
        self.assertFalse(other._compiled_cache)

    def test_ordinary_compile_method_stays_on_the_python_route(self):
        source = ("class Layer:\n    def compile(self, x):\n        return x[0] + 1\n"
                  "    def forward(self, x):\n        return self.compile(x)\n")
        app = self.start(source)
        app.sites["model.compile"] = Target(app.layer, "compile", True)
        plan = app.plan(source.replace(" + 1", " + 2"))
        self.assertEqual(plan["source"]["strategy"], "swap_definition")

    def test_external_raw_executable_or_unknown_state_is_not_rebound_across_abis(self):
        app = self.start()
        old = app.layer._kernel
        cache = old._compiled_cache
        for value in (cache, cache["known"], cache["known"][0]):
            app.layer.escaped = value
            with self.assertRaisesRegex(ValueError, "ABI-dependent executable"):
                app.build(with_bias(fixture.EXECUTOR))
            self.assertIs(app.layer.escaped, value)
            self.assertIs(app.layer._kernel, old)
        del app.layer.escaped
        old.storage = []
        with self.assertRaisesRegex(ValueError, "unsupported compiled executor state"):
            app.build(with_bias(fixture.EXECUTOR))
        self.assertIs(old._compiled_cache, cache)
        self.assertEqual(app.alias([2]), 3)

    def test_old_handle_or_failed_warmup_restores_exact_parent_before_retry(self):
        app = self.start()
        old = app.layer._kernel
        cache = old._compiled_cache
        for forced, message in (({"return_value": cache["known"][0]}, "stale"),
                                ({"side_effect": RuntimeError("compile failed")}, "compile failed")):
            rev = app.build(with_bias(fixture.EXECUTOR))
            with (patch.object(fixture.Kernel, "warmup", **forced),
                  self.assertRaisesRegex(RuntimeError, message)):
                rev.install()
            rev.restore()
            self.assertIs(app.layer._kernel, old)
            self.assertIs(old._compiled_cache, cache)
            self.assertEqual(app.alias([2]), 3)
        retry = app.build(with_bias(fixture.EXECUTOR, 4))
        retry.install()
        self.assertEqual(app.alias([2]), 6)
        retry.seal()
        retry.restore()
        self.assertIs(app.layer._kernel, old)

    def test_canary_rejects_mismatched_arity_before_calling_the_program(self):
        app = self.start()
        target = with_bias(fixture.EXECUTOR).replace("](x, 7, *constants)", "](x, *constants)")
        rev = app.build(target)
        rev.install()
        x = [2]
        with self.assertRaisesRegex(RuntimeError, "launch ABI mismatch"):
            app.alias(x)
        self.assertEqual(x, [2])
        self.assertEqual(sum(rev.joint.launches.values()), 0)
        rev.restore()
        self.assertEqual(app.alias(x), 3)

    def test_factory_with_registration_is_not_run(self):
        source = with_factory(fixture.EXECUTOR, unsafe=True)
        app = self.start(source)
        with self.assertRaises(NeedsRebuild):
            app.plan(source.replace("= Cached(first)", "= Fast(first)"))
        self.assertIs(type(app.layer._kernel), app.module.Cached)

    def test_stacked_factory_and_abi_changes_restore_in_reverse(self):
        source = with_factory(fixture.EXECUTOR)
        app = self.start(source)
        original = app.layer._kernel
        fast = source.replace("= Cached(first)", "= Fast(first)")
        first = app.build(with_bias(fast))
        first.install()
        self.assertEqual(app.alias([1]), 8)
        first.seal()
        parent = app.layer._kernel
        second = app.build(with_bias(fast, 4), prior=first)
        second.install()
        self.assertEqual(app.alias([1]), 5)
        second.seal()
        self.assertIsNot(app.layer._kernel, parent)
        self.assertTrue(second.joint.owned())
        second.restore()
        self.assertTrue(first.joint.owned())
        self.assertIs(app.layer._kernel, parent)
        self.assertEqual(app.alias([1]), 8)
        first.restore()
        self.assertIs(app.layer._kernel, original)
        self.assertEqual(app.alias([1]), 2)

    def test_discard_releases_candidate_without_cyclic_gc(self):
        app = self.start()
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        rev = app.build(with_bias(fixture.EXECUTOR))
        rev.install()
        self.assertEqual(app.alias([1]), 8)
        rev.seal()
        refs = [weakref.ref(obj) for obj in (app.layer._kernel, app.module.first,
                                            app.layer._kernel._compiled_cache["known"][0])]
        rev.restore()
        del rev
        self.assertTrue(all(ref() is None for ref in refs))

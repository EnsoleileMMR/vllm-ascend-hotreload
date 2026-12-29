"""CPU tests for live Triton bindings. Real numerical probes run on the NPU."""
from dataclasses import replace
from types import FunctionType, ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import sys

from vllm_ascend_hotreload import triton_live as live
from vllm_ascend_hotreload.triton_variants import Recipe, layout


class _Jit:
    arg_names = ["x", "TILE"]

    def __getitem__(self, grid):
        return lambda x, **kwargs: SimpleNamespace(hash="old")


def _registered_op(x):
    return kernel[(1,)](x, TILE=128)  # noqa: F821 — global resolved from a fake owner


class LiveTritonTest(TestCase):
    def setUp(self):
        module = self.module = ModuleType("fake_backend")
        self.original = module.kernel = module.cached = _Jit()
        self.op = module.dispatch = FunctionType(_registered_op.__code__, vars(module))
        self.second = ModuleType("fake_importer")
        self.second.imported = module.kernel
        self.tensor = SimpleNamespace(shape=(3, 13))
        self.capturing = False
        self.events = []

        def invoke(grid, x, **kwargs):
            self.events.append((grid, x, kwargs))
            return SimpleNamespace(hash="new")

        self.target = live.Launch(module, "kernel", "dispatch", ("x", "TILE"), invoke, (self.second,))

    def probe(self, launchers):
        self.assertIs(self.module.kernel, self.original)
        self.assertEqual(launchers["kernel"][(1,)](self.tensor, TILE=128).hash, "new")

    def candidate(self, validate=True):
        item = live.KernelPatch("test", "tile64", [self.target], "a" * 64, lambda: self.capturing)
        if validate:
            item.validate(self.probe)
        return item

    def test_old_python_wrapper_and_aliases_observe_new_jit_and_restore(self):
        item = self.candidate()
        self.assertEqual(self.op(self.tensor).hash, "old")
        self.assertEqual(item.stats()["calls"], 0)
        self.assertEqual(item.stats()["probe_jit"], {"new": 1})
        item.install()
        item.install()
        self.assertEqual(self.op(self.tensor).hash, "new")
        self.assertIs(self.module.cached, self.module.kernel)
        self.assertIs(self.second.imported, self.module.kernel)
        cached = self.second.imported[(2,)]
        self.capturing = True
        self.assertEqual(cached(self.tensor, TILE=256).hash, "new")
        stats = json.loads(json.dumps(item.stats()))
        self.assertEqual(stats["calls"], 2)
        self.assertEqual(stats["capture_calls"], 1)
        self.assertEqual(stats["recorded_launches"], {"kernel": 1})
        self.assertEqual(stats["not_observed"], [])
        self.assertEqual(stats["jit"], {"new": 2})
        self.assertEqual(stats["shapes"], {"3x13": 2})
        self.assertEqual(self.events[-1], ((2,), self.tensor, {"TILE": 256}))
        item.restore()
        item.restore()
        self.assertTrue(item.stats()["intact"])
        self.assertIs(self.module.kernel, self.original)
        self.assertIs(self.module.cached, self.original)
        self.assertIs(self.second.imported, self.original)
        self.assertEqual(self.op(self.tensor).hash, "old")
        with self.assertRaisesRegex(RuntimeError, "retired"):
            cached(self.tensor)
        item.install()
        self.assertEqual(self.op(self.tensor).hash, "new")
        item.restore()

    def test_imported_kernel_in_an_unknown_engine_module_is_rejected(self):
        item = self.candidate()
        outsider = ModuleType("vllm_ascend.external")
        outsider.stale = self.original
        with patch.dict(sys.modules, {outsider.__name__: outsider}):
            with self.assertRaisesRegex(RuntimeError, "external"):
                item.install()
            self.assertFalse(item.installed)
            self.assertIs(self.module.kernel, self.original)

    def test_owner_module_replaced_or_unloaded_is_binding_drift(self):
        name = self.module.__name__
        with patch.dict(sys.modules, {name: self.module}):
            item = self.candidate()
            item.install()
            sys.modules[name] = ModuleType(name)
            self.assertFalse(item.stats()["current"])
            with self.assertRaisesRegex(RuntimeError, "drift"):
                item.restore()
            del sys.modules[name]
            self.assertFalse(item.stats()["current"])
            sys.modules[name] = self.module
            item.restore()
            self.assertIs(self.module.kernel, self.original)

    def signed(self, candidate, *, probe=None, kernels=("kernel",)):
        def build(variant):
            return [self.target], probe or self.probe, lambda: False, []

        entry = Recipe(("tile64",), build, module=self.module.__name__, kernels=kernels)
        with patch.object(live, "catalog", return_value={"test": entry}):
            return live.prepare_signed("test", "b" * 64, candidate)

    def test_worker_reconstructs_signed_launches_and_rechecks_independently(self):
        with patch.dict(sys.modules, {self.module.__name__: self.module}):
            proposed = self.candidate()
            self.capturing = True  # The proposal's capture detector must not control the Worker.
            actual = self.signed(proposed)
            self.assertIsNot(actual, proposed)
            self.assertEqual(len(self.events), 2)
            self.assertEqual(actual.stats()["probe_jit"], {"new": 1})
            self.assertEqual(actual.stats()["worker_probe_jit"], {"new": 1})
            self.assertEqual(actual.calls, 0)
            actual.install()
            self.assertEqual(self.op(self.tensor).hash, "new")
            self.assertEqual(actual.capture_calls, 0)
            self.assertEqual(proposed.calls, 0)
            actual.restore()
            self.assertIs(self.module.kernel, self.original)
            self.assertIs(self.second.imported, self.original)

            def reject(launchers):
                self.probe(launchers)
                raise live.NumericalMismatch("worker detected wrong arithmetic")

            with self.assertRaisesRegex(live.NumericalMismatch, "arithmetic"):
                self.signed(proposed, probe=reject)
            self.assertIs(self.module.kernel, self.original)

    def test_wrong_signed_owner_caller_outputs_aliases_and_slots_rejected(self):
        impostor = ModuleType(self.module.__name__)
        impostor.kernel = _Jit()
        impostor.dispatch = FunctionType(_registered_op.__code__, vars(impostor))
        self.module.another_dispatch = self.op
        with patch.dict(sys.modules, {self.module.__name__: self.module}):
            for field, value in (("owner", impostor), ("caller", "another_dispatch"), ("outputs", (0,)),
                                 ("aliases", ()), ("arguments", ("only",))):
                with self.subTest(field=field):
                    item = self.candidate()
                    item._launchers["kernel"].target = replace(self.target, **{field: value})
                    with self.assertRaisesRegex(ValueError, "owner, caller or ABI"):
                        self.signed(item)
            item = self.candidate()
            item._bindings.pop()
            with self.assertRaisesRegex(ValueError, "binding drift"):
                self.signed(item)
            with self.assertRaisesRegex(ValueError, "approved site"):
                self.signed(self.candidate(), kernels=("kernel", "second"))
            self.assertIs(self.module.kernel, self.original)
            self.assertIs(self.second.imported, self.original)

    def test_signed_patch_requires_a_fresh_candidate_and_identified_jit(self):
        with patch.dict(sys.modules, {self.module.__name__: self.module}):
            used = self.candidate()
            used.install()
            self.op(self.tensor)
            used.restore()
            for item in (used, self.candidate(validate=False)):
                with self.assertRaisesRegex(ValueError, "approved site"):
                    self.signed(item)
            for value in (None, "", " ", object()):
                target = replace(self.target, invoke=lambda *a, **kw: SimpleNamespace(hash=value))
                item = live.KernelPatch("test", "tile64", [target], "a" * 64, lambda: False)
                item.validate(lambda launchers: launchers["kernel"][(1,)](self.tensor))
                with self.assertRaisesRegex(ValueError, "approved site"):
                    self.signed(item)

    def test_drift_denies_the_entire_transition(self):
        first = self.candidate()
        second = self.candidate()
        first.install()
        with self.assertRaisesRegex(RuntimeError, "drift"):
            second.install()
        foreign = self.second.imported = _Jit()
        self.assertFalse(first.stats()["intact"])
        with self.assertRaisesRegex(RuntimeError, "drift"):
            first.restore()
        self.assertIs(self.second.imported, foreign)
        self.assertEqual(self.op(self.tensor).hash, "new")
        self.second.imported = self.module.kernel
        first.restore()
        second.install()
        second.restore()

    def test_reject_abi_or_owner_drift(self):
        self.original.arg_names = ["x"]
        with self.assertRaisesRegex(ValueError, "call site"):
            self.candidate()
        self.original.arg_names = ["x", "TILE"]
        self.module.dispatch = _registered_op
        with self.assertRaisesRegex(ValueError, "call site"):
            self.candidate()

    def test_new_alias_or_wrapper_after_prepare_rejects_without_mutation(self):
        item = self.candidate()
        self.second.late = self.original
        with self.assertRaisesRegex(RuntimeError, "fake_importer.late"):
            item.install()
        self.assertIs(self.module.kernel, self.original)
        del self.second.late
        self.module.dispatch = lambda x: self.op(x)
        with self.assertRaisesRegex(RuntimeError, "fake_backend.dispatch"):
            item.install()
        self.assertFalse(item.stats()["intact"])
        self.assertIs(self.module.kernel, self.original)

    def test_output_guards_detect_simulated_overwrite(self):
        try:
            import torch
        except ImportError:
            self.skipTest("guard window requires CPU torch")

        def overwrite(grid, output):
            output.fill_(4)
            # Simulate a changed guard value via a safe view of the parent.
            output._base[-1] = 1

        target = live.Launch(self.module, "kernel", "dispatch", ("x", "TILE"), overwrite, outputs=(0,))
        out = torch.zeros((8, 8))
        with self.assertRaisesRegex(ValueError, "sentinel"):
            target.guarded((1,), (out,), {})
        self.assertTrue(out.equal(torch.zeros_like(out)))

    def test_failed_or_empty_validation_does_not_authorize_install(self):
        item = self.candidate()

        def wrong_output(launchers):
            self.probe(launchers)
            raise ValueError("bad result")

        with self.assertRaisesRegex(ValueError, "bad result"):
            item.validate(wrong_output)
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            item.install()
        with self.assertRaisesRegex(ValueError, "did not launch"):
            item.validate(lambda _: None)
        self.assertIs(self.module.kernel, self.original)
        self.assertIs(self.second.imported, self.original)

    def test_catalog_is_static_and_does_not_load_device_modules(self):
        choices = live.variants()
        self.assertIn("tile512", choices["qwen4.hc_combine_final"])
        choices["qwen4.hc_combine_final"].append("unreviewed")
        for site, variant in [
            ("qwen4.hc_combine_final", "unreviewed"),
            ("qwen4.hc_gate_mix", "../untrusted.py"),
            ("anything.dotted", "tile512"),
            ([], "tile512"),
        ]:
            with self.assertRaisesRegex(ValueError, "unapproved"):
                live.prepare(site, variant)

    def test_only_loaded_owners_are_discoverable(self):
        site = "sample.token_ranks"
        entry = live.catalog()[site]
        module = ModuleType(entry.module)
        with patch.dict(sys.modules, {entry.module: module}):
            self.assertNotIn(site, live.active_variants())
            setattr(module, "_ranks_kernel", _Jit())
            self.assertEqual(live.active_variants()[site], ["tile4096", "tile2048"])
            setattr(module, "_topk_log_softmax_kernel", _Jit())
            self.assertEqual(live.active_variants()["sample.log_softmax"], [])
        self.assertFalse(live.in_model("sample.log_softmax"))
        with self.assertRaisesRegex(ValueError, "unapproved"):
            live.prepare("sample.log_softmax", "workspace")
        self.assertFalse(live.in_model(site))
        self.assertTrue(live.in_model("gdn.fused_gating"))
        self.assertTrue(live.in_model("qwen4.hc_gate_mix"))
        with self.assertRaisesRegex(ValueError, "unknown"):
            live.in_model("unlisted")

    def test_preflight_copy_executes_candidate_without_writing_to_owner(self):
        item = self.candidate(validate=False)

        def probe(launchers):
            cloned = live.private_caller(self.module, launchers, "dispatch")
            self.assertEqual(self.op(self.tensor).hash, "old")
            self.assertEqual(cloned(self.tensor).hash, "new")
            self.assertIs(self.module.dispatch, self.op)

        item.validate(probe)
        self.assertEqual(item.calls, 0)
        self.assertEqual(item.stats()["probe_launches"], {"kernel": 1})

    def test_preflight_must_exercise_all_registered_launchers(self):
        self.module.second_kernel = _Jit()

        def caller(x):
            return second_kernel[(1,)](x, TILE=128)  # noqa: F821

        self.module.other_call = FunctionType(caller.__code__, vars(self.module))
        target = live.Launch(self.module, "second_kernel", "other_call", ("x", "TILE"), self.target.invoke)
        item = live.KernelPatch("test", "tile64", [self.target, target], "d", lambda: False)
        with self.assertRaisesRegex(ValueError, "missed a declared"):
            item.validate(self.probe)
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            item.install()

    def test_digest_covers_recipe_sources_and_variant(self):
        def build(variant):
            return [self.target], self.probe, lambda: False, [live]

        with patch.object(live, "catalog", return_value={"test": Recipe(("one", "two"), build)}):
            a = live.prepare("test", "one")
            self.assertEqual(live.prepare("test", "one").digest, a.digest)
            self.assertNotEqual(live.prepare("test", "two").digest, a.digest)
            self.assertEqual(len(a.digest), 64)
            with patch.object(live.Path, "read_bytes", return_value=b"edited helper"):
                self.assertNotEqual(live.prepare("test", "one").digest, a.digest)


class LayoutTest(TestCase):
    @staticmethod
    def tensor(strides=(16, 1), nbytes=256, offset=0, ptr=4096):
        return SimpleNamespace(
            shape=(3, 8), stride=lambda i: strides[i], element_size=lambda: 2, device="npu:0",
            storage_offset=lambda: offset, data_ptr=lambda: ptr,
            untyped_storage=lambda: SimpleNamespace(nbytes=lambda: nbytes),
            numel=lambda: 24, is_contiguous=lambda: strides == (8, 1),
        )

    def test_disjoint_and_invalid_storage(self):
        original = layout.matrix(self.tensor(nbytes=82, offset=1), 3, 8, 16)
        self.assertEqual(original, ("npu:0", 4096, 4176))
        layout.separate([("npu:0", 4176, 4200)], [original, original])
        with self.assertRaisesRegex(ValueError, "aliases"):
            layout.separate([("npu:0", 4175, 4200)], [original])
        with self.assertRaisesRegex(ValueError, "aliases"):
            layout.separate([original, original], [])
        with self.assertRaisesRegex(ValueError, "multiple devices"):
            layout.separate([("npu:1", 4176, 4200)], [original])
        for tensor in (self.tensor(nbytes=81, offset=1), self.tensor(offset=-1)):
            with self.assertRaisesRegex(ValueError, "outside"):
                layout.matrix(tensor, 3, 8, 16)

    def test_stride_and_flat_contracts(self):
        for strides in ((16, 2), (7, 1), (-16, 1)):
            with self.assertRaisesRegex(ValueError, "stride"):
                layout.matrix(self.tensor(strides), 3, 8, strides[0])
        with self.assertRaisesRegex(ValueError, "stride"):
            layout.matrix(self.tensor(), 3, 8, 8)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            layout.flat(self.tensor(), 3, 8)
        self.assertEqual(layout.flat(self.tensor((8, 1)), 3, 8), ("npu:0", 4096, 4144))

    def test_address_limits_without_large_allocations(self):
        layout.axis(2**31 - 512, 512)
        for size in (0, -1, 2**31, 2**31 - 511):
            with self.assertRaisesRegex(ValueError, "int32"):
                layout.axis(size, 512)
        # Row-stride products are int64 in the new kernels. A legal wide
        # address must not silently wrap, even when the row index is small.
        wide = self.tensor((2**31, 1), nbytes=2**35)
        self.assertEqual(layout.matrix(wide, 3, 8, 2**31)[2], 4096 + 2**33 + 16)
        with self.assertRaisesRegex(ValueError, "outside"):
            layout.matrix(self.tensor((2**61, 1), nbytes=2**65), 3, 8, 2**61)

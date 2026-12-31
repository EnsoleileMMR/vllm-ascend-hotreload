"""A -> B -> C can bring startup operators back without first unpublishing B."""
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live import extensions, joint
from vllm_ascend_hotreload.managed import extensions as controller

FALLBACK = fixture.BASE.replace("        second[(1,)](x)", "        if len(x) > 1:\n            second[(1,)](x)")
TILED = fixture.BASE.replace("import triton", "import triton\n_BLOCK = 64").replace(
    "first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
HELPER = """def adjust(x, delta=1, *, scale=2):
    return x[0] + delta * scale

class Layer:
    def forward(self, x):
        return adjust(x)
"""


class RestoreBindings(unittest.TestCase):
    def setUp(self):
        self.app = fixture.Revision()
        self.addCleanup(self.app.doCleanups)
        self.app.setUp()

    def publish(self, source, output, previous=None):
        rev = self.app.build(source, prior=previous)
        if previous:
            self.assertTrue(rev.covers(previous))
        rev.install()
        self.assertEqual(self.app.alias([2]), output)
        rev.seal()
        self.assertTrue(rev._owned())
        self.assertEqual(rev.stats()["joint"].get("restored_bindings"),
                         self.app.source.get("restored_bindings"))
        return rev

    def test_shape_fallback_restores_exact_jits_and_withdraws_fused_entry(self):
        app = self.app
        app.install(fixture.BASE)
        first, second = app.module.first, app.module.second
        b = self.publish(fixture.FUSED, 6)
        fused = app.module.fused
        c = app.build(FALLBACK, prior=b)
        self.assertFalse(hasattr(app.module, "first"))
        self.assertIs(app.module.fused, fused)
        self.assertEqual(app.alias([2]), 6)
        c.install()
        self.assertEqual(app.alias([2]), 3)
        self.assertEqual(app.alias([2, 0]), 6)
        c.seal()
        self.assertTrue(c.covers(b))
        self.assertTrue(c._owned())
        self.assertIs(app.module.first, first)
        self.assertIs(app.module.second, second)
        self.assertFalse(hasattr(app.module, "fused"))
        self.assertEqual(c.stats()["joint"]["restored_bindings"],
                         {fixture.NAME + "." + k: "triton" for k in ("first", "second")})
        self.assertEqual(c.stats()["joint"]["launches"], {})
        self.assertEqual(c.stats()["joint"]["retired_calls"], 0)
        with patch.object(fused, "run", first.run):
            self.assertFalse(c._owned())
            with self.assertRaisesRegex(RuntimeError, "ownership lost"):
                c.restore()
            self.assertIs(app.module.first, first)
        c.restore()
        self.assertTrue(b._owned())
        self.assertIs(app.module.fused, fused)
        self.assertFalse(hasattr(app.module, "first"))
        b.restore()
        self.assertIs(app.module.first, first)
        self.assertIs(app.module.second, second)

    def test_native_branch_and_original_fallback_can_coexist(self):
        app = self.app
        app.install(fixture.BASE)
        b = self.publish(fixture.FUSED, 6)
        stage = app.repo / "hr-ops"
        stage.mkdir()
        spec = {"module": "rsi_example", "entry": "op", "abi": 1, "kind": "example", "sha256": "a" * 64}
        (stage / "rsi_example.json").write_text(json.dumps(spec))
        target = fixture.BASE.replace("import triton", "import triton\nfrom rsi_example import op as fast")
        target = target.replace("        first[(1,)](x)",
                                "        if x[0] < 0:\n            return fast(x[0])\n        first[(1,)](x)")
        with (patch.object(controller, "publish"), patch.object(extensions, "preflight"),
              patch.object(extensions, "prepare", return_value=abs)):
            c = app.build(target, prior=b)
            c.install()
            self.assertEqual(app.alias([-7]), 7)
            self.assertEqual(app.alias([2]), 6)
            c.seal()
            self.assertEqual(c.stats()["joint"]["helpers"], {fixture.NAME + ".fast": 1})
            self.assertEqual(c.stats()["joint"]["restored_bindings"], app.source["restored_bindings"])
            c.restore()
        self.assertTrue(b._owned())
        self.assertFalse(hasattr(app.module, "fast"))
        self.assertFalse(hasattr(app.module, "first"))
        b.restore()
        self.assertEqual(app.alias([-7]), -12)

    def test_removed_import_recovers_only_its_local_slot(self):
        app = self.app
        app.install(fixture.BASE)
        app.layer.independent = app.triton
        b = self.publish("class Layer:\n    def forward(self, x):\n        return x[0] + 9\n", 11)
        self.assertFalse(hasattr(app.module, "triton"))
        c = self.publish(FALLBACK, 3, b)
        self.assertIs(app.module.triton, app.triton)
        self.assertEqual(app.source["restored_bindings"][fixture.NAME + ".triton"], "import")
        c.restore()
        self.assertTrue(b._owned())
        self.assertFalse(hasattr(app.module, "triton"))
        self.assertIs(app.layer.independent, app.triton)
        b.restore()
        self.assertIs(app.module.triton, app.triton)

    def test_helper_in_place_restores_body_and_signature_defaults(self):
        app = self.app
        app.install(HELPER)
        fn = app.module.adjust
        attrs = ("__code__", "__defaults__", "__kwdefaults__", "__annotations__")
        baseline = [getattr(fn, k) for k in attrs]
        b = self.publish(HELPER.replace("delta=1", "delta=5").replace("scale=2", "scale=3"), 17)
        parent = [getattr(fn, k) for k in attrs]
        c = self.publish(HELPER.replace("return adjust(x)", "return adjust(x) + 2"), 6, b)
        self.assertIs(app.module.adjust, fn)
        for k, expected in zip(attrs, baseline):
            self.assertIs(getattr(fn, k), expected)
        c.restore()
        self.assertTrue(b._owned())
        for k, expected in zip(attrs, parent):
            self.assertIs(getattr(fn, k), expected)
        self.assertEqual(app.alias([2]), 17)
        b.restore()
        self.assertEqual(app.alias([2]), 4)

    def test_restores_constant_and_jit_through_multiple_layers_and_late_alias(self):
        app = self.app
        app.install(TILED)
        original = app.module.first
        app.layer.table = (original,)
        b1 = self.publish(TILED.replace("64", "128"), 6)
        middle = app.module.first
        b2 = self.publish(TILED.replace("64", "256"), 6, b1)
        parent = app.module.first
        self.assertIs(app.layer.table[0], parent)
        c = self.publish(TILED.replace("return x[0]", "return x[0] + 7"), 13, b2)
        self.assertEqual(app.source["restored_bindings"][fixture.NAME + "._BLOCK"], "constant")
        self.assertEqual(app.module._BLOCK, 64)
        self.assertIs(app.layer.table[0], original)
        app.layer.late = app.module.first
        with patch.object(parent, "run", original.run):
            self.assertFalse(c._owned())
            with self.assertRaisesRegex(RuntimeError, "ownership lost"):
                c.restore()
            self.assertIs(app.layer.late, original)
        c.restore()
        for rev, expected, block in ((b2, parent, 256), (b1, middle, 128)):
            self.assertTrue(rev._owned())
            self.assertEqual(app.module._BLOCK, block)
            self.assertIs(app.layer.table[0], expected)
            self.assertIs(app.layer.late, expected)
            rev.restore()
        self.assertIs(app.layer.table[0], original)
        self.assertIs(app.layer.late, original)
        self.assertEqual(app.module._BLOCK, 64)

    def test_deleted_parent_has_no_reverse_for_late_alias(self):
        app = self.app
        app.install(fixture.BASE)
        b = self.publish(fixture.FUSED, 6)
        c = self.publish(FALLBACK, 3, b)
        app.layer.late = app.module.first
        with self.assertRaisesRegex(RuntimeError, "no previous implementation"):
            c.restore()
        self.assertTrue(c._owned())
        self.assertEqual(app.alias([2]), 3)
        del app.layer.late
        c.restore()
        self.assertTrue(b._owned())
        b.restore()

    def test_missing_or_forged_startup_origin_cannot_cross_prepare(self):
        app = self.app
        app.install(fixture.BASE)
        b = self.publish(fixture.FUSED, 6)
        c = app.build(FALLBACK, prior=b)
        recipe = deepcopy(c.joint.recipe)
        recipe["restored_bindings"][fixture.NAME]["first"]["before"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "unverified startup binding"):
            joint.inspect_modules(recipe, b.joint)
        del recipe["restored_bindings"]
        with self.assertRaisesRegex(ValueError, "incomplete startup binding"):
            joint.inspect_modules(recipe, b.joint)
        self.assertTrue(b._owned())
        self.assertFalse(hasattr(app.module, "first"))
        b.restore()

    def test_hidden_startup_function_drift_rejected_before_publication(self):
        app = self.app
        app.install(fixture.BASE)
        first, other = app.module.first.fn, app.module.second.fn
        b = self.publish(fixture.FUSED, 6)
        original = first.__code__
        try:
            first.__code__ = other.__code__
            with self.assertRaisesRegex(ValueError, "baseline definition changed|predecessor changed"):
                app.build(FALLBACK, prior=b)
        finally:
            first.__code__ = original
        self.assertTrue(b._owned())
        self.assertFalse(hasattr(app.module, "first"))
        b.restore()

    def test_changed_preexisting_alias_rejects_publication(self):
        app = self.app
        app.install(TILED)
        app.layer.table = (app.module.first,)
        b = self.publish(TILED.replace("64", "128"), 6)
        c = app.build(TILED.replace("return x[0]", "return x[0] + 7"), prior=b)
        with (patch.object(app.layer, "table", (app.module.second,)),
              self.assertRaisesRegex(RuntimeError, "ownership|changed")):
            c.install()
        self.assertTrue(b._owned())
        self.assertEqual(app.module._BLOCK, 128)
        b.restore()

    def test_changed_hidden_launcher_between_prepare_and_install_leaves_parent_live(self):
        app = self.app
        app.install(fixture.BASE)
        first, second = app.module.first, app.module.second
        b = self.publish(fixture.FUSED, 6)
        c = app.build(FALLBACK, prior=b)
        with (patch.object(first, "fn", second.fn),
              self.assertRaisesRegex(RuntimeError, "changed before install")):
            c.install()
        self.assertTrue(b._owned())
        self.assertIsNotNone(app.module.fused)
        self.assertFalse(hasattr(app.module, "first"))
        b.restore()

    def test_replaced_hidden_dispatch_while_parent_runs_is_not_a_valid_original(self):
        app = self.app
        app.install(fixture.BASE)
        first, second = app.module.first, app.module.second
        b = self.publish(fixture.FUSED, 6)
        with patch.object(first, "run", second.run):
            self.assertFalse(b._owned())
            with self.assertRaisesRegex(ValueError, "predecessor changed"):
                app.build(FALLBACK, prior=b)
        self.assertTrue(b._owned())
        self.assertEqual(app.alias([2]), 6)
        b.restore()

    def test_native_replacement_keeps_hidden_launchers_guarded_until_undo(self):
        app = self.app
        app.install(fixture.BASE)
        first, second = app.module.first, app.module.second
        stage = app.repo / "hr-ops"
        stage.mkdir()
        spec = {"module": "rsi_example", "entry": "op", "abi": 1, "kind": "example", "sha256": "a" * 64}
        (stage / "rsi_example.json").write_text(json.dumps(spec))
        target = ("import triton\nfrom rsi_example import op as first, op as second\n"
                  "class Layer:\n    def forward(self, x):\n        return second(first(x[0]))\n")
        with (patch.object(controller, "publish"), patch.object(extensions, "preflight"),
              patch.object(extensions, "prepare", return_value=abs)):
            b = self.publish(target, 2)
        with patch.object(first, "run", second.run):
            self.assertFalse(b._owned())
            with self.assertRaisesRegex(RuntimeError, "ownership lost"):
                b.restore()
            self.assertIs(app.module.first, abs)
            self.assertIs(app.module.second, abs)
        self.assertTrue(b._owned())
        b.restore()
        self.assertIs(app.module.first, first)
        self.assertIs(app.module.second, second)

    def test_hidden_inherited_launcher_rejects_shadow_and_changed_implementation(self):
        class Derived(fixture.Kernel):
            pass

        app = self.app
        app.triton.jit = Derived
        app.install(fixture.BASE)
        b = self.publish(fixture.FUSED, 6)
        recipe = app.build(FALLBACK, prior=b).joint.recipe
        for owner in (Derived, fixture.Kernel):
            with patch.object(owner, "run", lambda *args, **kw: None):
                self.assertFalse(b._owned())
                with self.assertRaisesRegex(ValueError, "predecessor changed"):
                    joint.inspect_modules(recipe, b.joint)
        method = fixture.Kernel.run
        original = method.__code__
        try:
            method.__code__ = (lambda *args, **kw: None).__code__
            self.assertFalse(b._owned())
            with self.assertRaisesRegex(ValueError, "predecessor changed"):
                joint.inspect_modules(recipe, b.joint)
        finally:
            method.__code__ = original
        self.assertTrue(b._owned())
        self.assertEqual(app.alias([2]), 6)
        b.restore()


@unittest.skipUnless(fixture.tensor_backend, "CPU torch unavailable")
class RestoreCommands(unittest.IsolatedAsyncioTestCase):
    async def test_graph_trial_and_publication_recover_each_retained_level(self):
        self.enterContext(patch.dict("os.environ", ASCEND_HOTRELOAD_HISTORY="multi"))
        from tests import test_layer_flow as flow
        from vllm_ascend_hotreload.managed import restart_reference
        h = flow.CommandFlow()
        h.addCleanup = self.addCleanup
        with patch.object(flow.layer, "layer", return_value=(fixture.BASE, {})):
            h.setUp()
        app = h.model.app
        original = app.module.first
        source = app.repo / fixture.PATH
        # This graph simulator dispatches single-argument launchers.
        fused = fixture.FUSED.replace("x, bias", "x").replace("+ bias", "+ 1").replace("](x, 1)", "](x)")
        source.write_bytes(fused.encode())
        await h.hr("reload", expected="COMMITTED")
        parent = app.module.fused
        source.write_bytes(fixture.BASE.replace("return x[0]", "return x[0] + 0").encode())
        trial = await h.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertIs(app.module.fused, parent)
        expected = {fixture.NAME + "." + k: "triton" for k in ("first", "second")}
        self.assertEqual(trial["restored_bindings"], expected)

        def verify(result, parent=False):
            record = h.service.records.get(result["trial_id"])["result"]
            evidence, plan = deepcopy(record["evidence"]), record["plan"]
            self.assertTrue(restart_reference.verified(evidence, plan, "trial"))
            state = evidence["restoration"] if parent else evidence
            receipt = state["workers"][0]["active"]["stats"]["joint"]
            self.assertEqual(receipt.pop("restored_bindings"), expected)
            self.assertFalse(restart_reference.verified(evidence, plan, "trial"))

        verify(trial)
        await h.hr("reload", "--trial", trial["trial_id"], expected="COMMITTED")
        self.assertIs(app.module.first, original)
        source.write_bytes(fixture.BASE.replace("return x[0]", "return 0 + x[0]").encode())
        later = await h.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        verify(later, parent=True)
        self.assertIs(app.module.first, original)
        await h.hr("rollback", expected="ROLLED_BACK")
        self.assertIs(app.module.fused, parent)
        await h.hr("rollback", expected="ROLLED_BACK")
        self.assertIs(app.module.first, original)
        self.assertIsNone(h.model.participant.active)
        self.assertEqual(h.model.participant.graphs.rebuilds, 8)

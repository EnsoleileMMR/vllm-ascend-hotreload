"""One short, process-local PEP 669 session for more than one live target."""
from contextlib import ExitStack
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch as replace

from vllm_ascend_hotreload.live.active_window import Window, _Entries, describe
from vllm_ascend_hotreload.live.restored import Restored, requirements
from vllm_ascend_hotreload.live.sites import Target


class Model:
    def forward(self, x):
        return x


def binding(owner, name):
    patch = NS(site=name, target=Target(owner, "forward", True))
    plan = NS(kind="python", recapture=False)
    return patch, plan


class HelperCoverage(unittest.TestCase):
    def _fixture(self):
        mod = ModuleType("verify_fixture")
        source = "def helper(value):\n    return value + 1"
        exec(source, vars(mod))
        site = "verify_fixture.helper"
        spec = {"kind": "python", "source": source}
        joint = NS(helpers={site: 1}, launches={}, live={mod.__name__: mod}, prior=None, in_graph=[],
                   recipe={"modules": {mod.__name__: {"definitions": {"helper": spec}}}})
        item, plan = binding(Model(), "root")
        item.joint = joint
        item.installed = item.sealed = True
        item.digest = "V1"
        return mod, site, item, plan

    @replace.dict(sys.modules, torch=NS(npu=NS(is_current_stream_capturing=lambda: False)))
    def _exercise(self):
        mod, site, item, plan = self._fixture()
        first = describe(item, plan)
        self.assertEqual(set(first["identities"]), {"root", site})
        current = NS(role="worker", layers=[], active=item, active_plan=plan)
        alias = mod.helper
        before = alias.__code__
        window = Window(current, "joint")
        window.start()
        try:
            item.target.method(0)
            self.assertEqual(alias(1), 2)
            self.assertEqual(mod.helper(4), 5)
        finally:
            proofs, recheck = window.finish()
        self.assertEqual(proofs[0]["calls"], {"root": 1, site: 2})
        self.assertEqual(proofs[0]["errors"], 0)
        self.assertIs(before, alias.__code__)
        self.assertFalse(any(k.startswith("_ascend_hr") for k in vars(mod)))
        self.assertEqual(first, describe(item, plan))
        self.assertEqual(mod.helper(3), 4)
        self.assertEqual(window.probes[0].calls, 3)
        return recheck

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires PEP 669")
    def test_observe_the_helper_not_just_the_host(self):
        self.assertFalse(self._exercise())

    def test_helper_without_a_local_event_slot(self):
        with replace("vllm_ascend_hotreload.live.entry_window.EntryWindow.claim", return_value=False):
            self.assertTrue(self._exercise())

    def test_recapture_uses_the_live_predecessor_recipe(self):
        mod, site, item, plan = self._fixture()
        original = item.joint
        original.in_graph = [site]
        plan.recapture = True
        item.joint = NS(prior=original, launches={}, helpers={})
        scope = requirements(item, plan, reverting=True)
        self.assertEqual(scope["graphs"], ["root", site])
        with replace.dict(sys.modules, torch=NS(npu=NS(is_current_stream_capturing=lambda: True))):
            recovered = Restored(item, plan)
            try:
                recovered.start()
                item.target.method(mod.helper(1))
                self.assertEqual(recovered.capture_vector, (1, 1))
            finally:
                recovered.close()
        self.assertEqual(sorted(recovered.snapshot()["required"]), scope["required"])

    def test_unobserved_native_helper_cannot_receive_credit(self):
        mod, site, item, plan = self._fixture()
        item.joint.helpers["native.dispatch"] = 1
        with self.assertRaisesRegex(ValueError, "unsupported helper"):
            describe(item, plan)

    @replace.dict(sys.modules, torch=NS(npu=NS(is_current_stream_capturing=lambda: False)))
    def test_observe_obsolete_launch_and_release_hook(self):
        class Kernel:
            def run(self, *args, **kwargs):
                return NS(hash="test")

        mod, site, item, plan = self._fixture()
        kernel = Kernel()
        item.joint.replacements = {id(kernel): (kernel, object(), "old")}
        current = NS(role="worker", layers=[], active=item, active_plan=plan)
        window = Window(current, "joint")
        window.start()
        try:
            kernel.run(grid=(1,))
        finally:
            proofs, _ = window.finish()
        self.assertEqual(proofs[0]["retired_calls"], 1)
        self.assertNotIn("run", vars(kernel))


@unittest.skipUnless(hasattr(sys, "monitoring"), "requires PEP 669")
class Receivers(unittest.TestCase):
    def test_receiver_specific_across_disjoint_slots(self):
        first, second, other = Model(), Model(), Model()
        patch, plan = binding(second, "new")
        prior = binding(first, "old")
        control = NS(role="worker", layers=[prior], active=patch, active_plan=plan)
        window = Window(control, "test")
        window.start()
        try:
            listeners = [p.window for p in window.probes]
            self.assertEqual(len(listeners), 2)
            self.assertIs(listeners[0], listeners[1])
            tool = listeners[0].tool
            self.assertIsNotNone(tool)
            self.assertEqual(sys.monitoring.get_events(tool), 0)
            first.forward(1)
            second.forward(1)
            other.forward(1)
            second.forward(1)
        finally:
            witnesses, recheck = window.finish()
        self.assertFalse(recheck)
        self.assertEqual([p["calls"] for p in witnesses], [{"old": 1}, {"new": 2}])
        self.assertIsNone(sys.monitoring.get_tool(tool))
        first.forward(1)
        self.assertEqual(window.probes[0].calls, 1)

    def test_ambiguous_receiver_fails_without_a_listener(self):
        model = Model()
        with ExitStack() as stack:
            group = _Entries(stack)
            tool = group.window.tool
            self.assertIsNotNone(tool)
            group.watch(Model.forward, {id(model): "A"}, lambda _: None)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                group.watch(Model.forward, {id(model): "B"}, lambda _: None)
            self.assertEqual(sys.monitoring.get_local_events(tool, Model.forward.__code__), 0)
        self.assertIsNone(sys.monitoring.get_tool(tool))

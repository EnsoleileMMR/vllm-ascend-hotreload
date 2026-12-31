import unittest
import weakref
from unittest.mock import patch

from tests import test_runtime_discovery as cases
from vllm_ascend_hotreload.live import discovery


class ClassBody(unittest.TestCase):
    setUp = cases.Report.setUp
    load = cases.Report.load
    lookup = cases.Report.lookup
    change = cases.Report.change

    def test_no_registry_and_no_receiver(self):
        before = cases.BASE.replace("class Helper:", "from abc import ABC\nclass Helper(ABC):")
        self.load(before, before.replace("x + 4", "x + 8"))
        self.identity["class_body"] = True
        saved = self.runner.helper.adjust
        del self.runner.helper
        cls = self.module.Helper
        alias = cls.adjust
        old = alias.__code__
        with patch.object(discovery, "_registered_receivers", side_effect=AssertionError):
            sites, row = self.lookup(graphs=True)
            self.assertTrue(sites, row)
            self.assertEqual(row["process"]["level"], "L2")
            self.npu.is_current_stream_capturing = lambda: True
            rev = self.change(sites)
            rev.install()
            self.assertEqual(rev.calls, 0)
            self.assertEqual(saved(1), 9)
            self.assertEqual(alias(cls(), 2), 10)
            self.assertEqual(rev.capture_calls, 2)
            discovery.check_owners(self.runner, None, rev.members)
            with patch.object(self.module, "Helper", type("Other", (), {})):
                with self.assertRaises(ValueError):
                    discovery.check_owners(self.runner, None, rev.members)
            rev.seal()
            self.assertEqual(saved(2), 10)
            self.assertEqual(rev.calls, 2)
            self.assertIs(cls.adjust, alias)
            rev.restore()
            self.assertIs(alias.__code__, old)
            self.assertEqual(saved(2), 6)
            self.assertFalse(any(k.startswith("_ascend_hr_hit_") for k in vars(self.module)))

    def test_inactive_or_invalid_self_cannot_contribute_a_hit(self):
        self.load(cases.BASE, cases.BASE.replace("x + 4", "x + 8"))
        self.identity["class_body"] = True
        del self.runner.helper
        cls = self.module.Helper
        sites, row = self.lookup()
        self.assertTrue(sites, row)
        self.assertEqual(row["process"]["level"], "L0")
        rev = self.change(sites)
        rev.install()
        try:
            obj = cls()
            saved = obj.adjust
            obj.adjust = lambda x: 11
            self.assertEqual(obj.adjust(2), 11)
            self.assertEqual(rev.stats()["calls"], 0)
            saved(2)
            cls.adjust(object(), 2)
            override = type("Override", (cls,), {"adjust": lambda self, x: x})
            cls.adjust(override(), 2)
            self.assertEqual(rev.stats()["calls"], 0)
            self.assertEqual(rev.stats()["errors"], 3)
            del saved, obj
            normal = type("Inherited", (cls,), {})()
            ref = weakref.ref(normal)
            self.assertEqual(normal.adjust(1), 9)
            self.assertEqual(rev.calls, 1)
            self.assertEqual(len(rev.stats()["receiver_type_sample"]), 1)
            self.assertTrue(next(iter(rev.stats()["receiver_type_sample"].values())).endswith(".Inherited"))
            del normal
            self.assertIsNone(ref())
        finally:
            rev.restore()

    def test_existing_receivers_and_resource_rules_keep_precedence(self):
        self.load(cases.BASE, cases.BASE.replace("x + 4", "x + 8"))
        self.identity["class_body"] = True
        sites, row = self.lookup()
        self.assertEqual(list(sites), ["runner.helper.adjust"], row)
        self.runner.helper.adjust = lambda x: 8
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "INSTANCE_OVERRIDE")
        del self.runner.helper
        self.assertFalse(self.lookup(compiled=True)[0])
        self.identity["jit_entry"] = True
        self.assertFalse(self.lookup()[0])
        self.identity.pop("jit_entry")
        self.identity.pop("class_body")
        self.assertFalse(self.lookup()[0])

    def test_source_drift_and_rebound_descriptor(self):
        self.load(cases.BASE, cases.BASE.replace("x + 4", "x + 8"))
        self.identity["class_body"] = True
        del self.runner.helper
        with patch.dict(self.identity, {"file_hash": "1" * 64}):
            self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "BASELINE_NOT_VERIFIED")
        sites, _ = self.lookup()
        rev = self.change(sites)
        with patch.object(self.module.Helper, "adjust", lambda self, x: x):
            with self.assertRaises(ValueError):
                discovery.check_owners(self.runner, None, rev.members)
            with self.assertRaises(RuntimeError):
                rev.install()

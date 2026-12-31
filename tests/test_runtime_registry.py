import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

from vllm_ascend_hotreload.live.discovery import _registered_receivers
from vllm_ascend_hotreload.live.transaction import _results, Refused
from vllm_ascend_hotreload.managed.quick import _experiment


class RegistryTests(unittest.TestCase):
    def test_composite_key_and_shared_host(self):
        src = ModuleType("vllm_ascend.tests.dispatch")
        registry = ModuleType("vllm_ascend.tests.holders")
        registry.Route = src.Route = type("Route", (), {"__module__": src.__name__})
        host = type("Owner", (), {"__module__": registry.__name__})()
        host.route = src.Route()
        registry.entries = {(None, (1, 8)): host, (2, (1, 8)): host}
        with patch.dict(sys.modules, {m.__name__: m for m in (src, registry)}):
            def find():
                return dict(_registered_receivers(src.__name__, (src.__name__, "Route.execute")))
            self.assertEqual(list(find().values()), [host.route])
            from vllm_ascend_hotreload.live.discovery import check_owners, Inventory
            member = NS(site=next(iter(find())) + ".execute",
                        target=NS(owner=host.route, model_aliases=(), cached_methods=(), method=None))
            with patch.object(Inventory, "worker", return_value=NS(owners={}, shared={})):
                check_owners(None, None, [member])
                host.route = src.Route()
                with self.assertRaisesRegex(ValueError, "owner replaced"):
                    check_owners(None, None, [member])
            del registry.Route
            self.assertFalse(find())

    def test_partial_capture_is_a_refusal(self):
        reply = dict(rank=0, ok=False, error="incomplete", outcome="PARTIAL_HIT")
        with self.assertRaises(Refused) as err:
            _results([reply], 1, "rebuild")
        self.assertEqual(err.exception.outcome, "PARTIAL_HIT")
        self.assertEqual(_experiment({"evidence": reply})["execution"], "partial")
        with self.assertRaises(Refused) as mixed:
            _results([reply, dict(rank=1, ok=False, error="failed")], 2, "rebuild")
        self.assertIsNone(mixed.exception.outcome)

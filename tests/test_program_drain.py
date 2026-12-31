"""Independent checks of queue safety and program identity at retirement."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.test_device_programs import Driver, package
from tests.test_private_jit_programs import Jit
from vllm_ascend_hotreload.live import programs, triton_programs
from vllm_ascend_hotreload.live.resource_budget import MIB, inspect_budget


class FrameworkHeadroom(unittest.TestCase):
    def test_framework_retirement_uses_free_memory_not_private_load_count(self):
        env = self.enterContext(patch.dict(os.environ, RSI_LIVE_MAX_PENDING_PROGRAMS="0"))
        env.pop("RSI_LIVE_MIN_FREE_MIB", None)
        registry = programs.Registry(Driver())
        worker = SimpleNamespace(tx="candidate", pending=SimpleNamespace(installed=False))
        npu = SimpleNamespace(mem_get_info=Mock(return_value=(0, 1024 * MIB)))

        def check():
            return inspect_budget(registry.backlog(), {"extension_slots_free": 8}, 0, npu)

        self.assertEqual(check()["blocked"], [])
        npu.mem_get_info.assert_not_called()
        with patch.object(triton_programs, "_backend", return_value=None), registry.prepare(worker):
            self.assertFalse(triton_programs.attach(Jit()))
        registry.retire(worker.pending, [])
        low = check()
        self.assertEqual(low["blocked"], ["free_hbm"])
        self.assertEqual(low["pending"], 0)
        self.assertEqual(low["min_free_mib"], 256)
        npu.mem_get_info.return_value = (256 * MIB, 1024 * MIB)
        self.assertEqual(check()["blocked"], [])
        npu.mem_get_info.side_effect = RuntimeError("unknown")
        self.assertEqual(check()["blocked"], ["hbm_unknown"])
        env["RSI_LIVE_MIN_FREE_MIB"] = "0"
        self.assertEqual(check()["blocked"], [])
        self.assertFalse(registry.driver.events)


class PendingFence(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RSI_LIVE_MAX_PENDING_PROGRAMS="256", RSI_LIVE_MIN_FREE_MIB="0"))
        self.driver = Driver()
        self.registry = programs.Registry(self.driver)
        self.worker = SimpleNamespace(tx="candidate", pending=SimpleNamespace(installed=False))
        self.stage()
        with patch.object(self.driver, "synchronize", side_effect=RuntimeError):
            self.registry.retire(self.worker.pending, [])
        self.assert_fenced()

    def stage(self):
        with self.registry.prepare(self.worker):
            programs.preparing().bind(None, package()[0], b"program")

    def assert_fenced(self):
        state = self.registry.backlog()
        self.assertEqual(state["pending"], {"queue_not_drained": 1})
        budget = inspect_budget(state, {"extension_slots_free": 8}, 0, None)
        self.assertEqual(budget["blocked"], ["queue_not_drained"])

    def test_context_failure_and_unrelated_success_do_not_clear_failed_fence(self):
        with patch.object(self.driver, "context", side_effect=RuntimeError):
            self.registry.collect()
            self.assert_fenced()
        with patch.object(self.driver, "current", (11, 1, 2)):
            self.registry.collect()
            self.assert_fenced()
            self.stage()
            self.registry.retire(self.worker.pending, [])
            self.assert_fenced()
            self.assertEqual(self.driver.events[-2:], ["drain", ("close", 42)])
        self.registry.collect()
        self.assertEqual(self.driver.events[-2:], ["drain", ("close", 41)])
        self.assertEqual(self.registry.backlog()["pending"], {})

    def test_lost_identity_cannot_hide_failed_fence_or_authorize_unload(self):
        with patch.object(self.driver, "synchronize", side_effect=RuntimeError):
            with patch.object(self.driver, "location", side_effect=RuntimeError):
                self.registry.collect()
                self.assert_fenced()
            with patch.object(self.driver, "address", 99):
                self.registry.collect()
                self.assert_fenced()
                row = self.registry.report(None, [], None)["retired"]
                self.assertEqual(row["pending_loads"][0]["reason"], "queue_not_drained")
        self.registry.collect()
        self.registry.collect()
        self.assertEqual(self.registry.backlog()["pending"], {"identity_changed": 1})
        self.assertEqual(self.driver.events, [("load", 41), "drain"])

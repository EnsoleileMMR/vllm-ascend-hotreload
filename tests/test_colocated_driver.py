"""A driver participant is an ownership boundary, never a PID exemption."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend_hotreload.live import discovery
from vllm_ascend_hotreload.live.worker import Participant
from vllm_ascend_hotreload.managed.definition_plan import _foreign_dependency


class ColocatedDriver(unittest.TestCase):
    def setUp(self):
        obj = SimpleNamespace()
        for _ in range(20):
            obj = SimpleNamespace(child=obj)
        self.worker = SimpleNamespace(model_runner=obj)
        self.wrap = SimpleNamespace(worker=self.worker)
        self.local = object.__new__(Participant)
        self.local.inventory_owner = "test-owner"
        self.local.worker, self.local.runner = self.worker, obj
        self.local.managed = True
        self.scheduler = SimpleNamespace()
        self.core = SimpleNamespace(model_executor=SimpleNamespace(driver_worker=self.wrap), scheduler=self.scheduler)
        self.roots = [("engine", self.core), ("engine.scheduler", self.scheduler)]
        self.identity = {"module": __name__, "qualname": "unrelated"}

    def test_shared_worker_and_wrapper_are_counted_once(self):
        self.assertTrue(discovery.process("engine", self.identity, self.roots)["incomplete"])
        for owner in (self.wrap, self.worker):
            with patch.object(owner, "_live_participant", self.local, create=True):
                info = discovery.process("engine", self.identity, self.roots)
                self.assertEqual(info["worker_owner"], self.local.inventory_owner)
                self.assertNotIn("incomplete", info)
                with patch.object(self.scheduler, "other", self.worker, create=True):
                    self.assertTrue(discovery.process("engine", self.identity, self.roots)["incomplete"])
                grouped = discovery.process("engine", {"module": __name__, "kind": "definition_group",
                                            "items": [{**self.identity, "file_hash": "base", "kind": "python"}],
                                            "file_hash": "base"}, self.roots)
                self.assertEqual(next(iter(grouped["by_definition"].values()))["worker_owner"],
                                 self.local.inventory_owner)

    def test_stale_or_unmanaged_owner_is_not_a_boundary(self):
        self.worker._live_participant = self.local
        for changes in (dict(worker=None), dict(runner=None), dict(managed=False)):
            with patch.multiple(self.local, **changes):
                info = discovery.process("engine", self.identity, self.roots)
                self.assertNotIn("worker_owner", info)
                self.assertTrue(info["incomplete"])

    def test_no_pid_only_exemption_and_real_host_users_remain_blocking(self):
        worker = dict(role="worker", pid=os.getpid(), dispatcher="vllm::example()", worker_owner="right")
        host = dict(role="engine", pid=os.getpid(), dispatcher=worker["dispatcher"], worker_owner="right",
                    module_function=True, no_device_tensors=False)
        self.assertFalse(_foreign_dependency([host, worker], "worker"))
        for changes in ({"pid": os.getpid() + 1}, {"worker_owner": "wrong"}, {"worker_owner": None},
                        {"operator_user": True}, {"role": "api"}, {"dispatcher": "other"},
                        {"incomplete": True}, {"references": ["scheduler.call"]}, {"receivers": ["x"]}):
            self.assertTrue(_foreign_dependency([{**host, **changes}, worker], "worker"))
        self.assertTrue(_foreign_dependency([host, worker, worker], "worker"))
        self.assertTrue(_foreign_dependency([host, {**worker, "incomplete": True}], "worker"))

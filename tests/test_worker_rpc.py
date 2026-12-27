"""An existing extension keeps all of its hooks, RPC names and private state."""

import contextlib
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import worker
from vllm_ascend_hotreload.managed import worker_rpc as rpc
from vllm_ascend_hotreload.managed.ipc import MANAGED
from vllm_ascend_hotreload.managed.profile import EXTENSION
from vllm_ascend_hotreload.managed.serve import invocation


class Wrapper:
    def __init__(self, target):
        self.worker = target

    def __getattr__(self, attr):
        return getattr(self.worker, attr)


class CustomWorker:
    rank = 1

    def __init__(self):
        self._live_participant = "user data"

    def live_reload_action(self):
        return self._live_participant


class WorkerRPC(unittest.TestCase):
    def setUp(self):
        self.wrapper = type("TestWrapper", (Wrapper,), {})
        self.parallel = NS(worker_extension_cls="example.CustomWorker")
        for context in (patch.object(rpc, "_wrapper", return_value=self.wrapper),
                        patch.dict(os.environ, {MANAGED: "/tmp/session", rpc.WRAPPER_ENV: "1"})):
            context.start()
            self.addCleanup(context.stop)

    def test_requires_managed_launch(self):
        os.environ.pop(MANAGED)
        rpc.install()
        self.assertFalse(rpc.available(self.parallel))
        self.assertTrue(rpc.available(NS(worker_extension_cls=EXTENSION)))
        self.assertEqual(rpc.method(), "live_reload_action")
        rpc._wrapper.assert_not_called()

    def test_native_extension_and_config_stay_intact(self):
        base = ["vllm", "serve", "/model"]
        for option in (["--worker-extension-cls=org.Extension"], ["--worker_extension_cls", "org.MyExt"],
                       ["--config", "run.yaml"], ["-c", "run.yaml"], ["--config=run.yaml"]):
            cmd, env = invocation(base + option, "/tmp/example", {})
            self.assertEqual(cmd, base + option)
            self.assertEqual(env[rpc.WRAPPER_ENV], "1")
        cmd, env = invocation(base, "/tmp/example", os.environ)
        self.assertNotIn(rpc.WRAPPER_ENV, env)
        self.assertEqual(cmd[-1], EXTENSION)

    def test_conflict_blocks_management_only(self):
        self.assertFalse(rpc.available(self.parallel))
        marker = object()
        setattr(self.wrapper, rpc.method(), marker)
        with self.assertRaisesRegex(RuntimeError, "already registered"):
            rpc.install()
        self.assertIs(getattr(self.wrapper, rpc.method()), marker)
        self.assertFalse(rpc.available(self.parallel))

    def test_real_worker_and_user_state_are_preserved_across_calls(self):
        rpc.install()
        rpc.install()
        self.assertTrue(rpc.available(self.parallel))
        target = CustomWorker()
        wrapped = self.wrapper(target)
        invoke = getattr(wrapped, rpc.method())
        self.assertNotEqual(rpc.method(), "live_reload_action")
        self.assertEqual(wrapped.live_reload_action(), "user data")
        with patch.dict(sys.modules, {"torch": NS(inference_mode=contextlib.nullcontext)}), \
                patch.object(worker, "Participant") as factory:
            factory.return_value.run.return_value = {"stage": "clean"}
            for action, ack in (("status", {"call": "first", "instance": "pid"}),
                                ("sites", {"call": "second", "core": "abc", "dp": 1})):
                result = invoke(action, {}, ack)
                self.assertTrue(result["ok"])
                self.assertEqual(result["rsi_ack"], ack)
                self.assertEqual(result["rank"], 1)
                factory.return_value.run.assert_called_with(action, {})
            factory.assert_called_once_with(target)
        self.assertEqual(wrapped.live_reload_action(), "user data")
        self.assertNotIn(rpc.method(), vars(CustomWorker))

    def test_missing_ack_or_stale_session_rejected_before_dispatch(self):
        rpc.install()
        invoke = getattr(self.wrapper(CustomWorker()), rpc.method())
        for ack in (None, {}, {"call": ""}, {"call": 2}):
            with self.assertRaises(ValueError):
                invoke("install", {}, ack)
        os.environ.pop(MANAGED)
        with self.assertRaises(ValueError):
            invoke("install", {}, {"call": "xxx"})

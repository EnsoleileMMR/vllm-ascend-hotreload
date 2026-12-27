"""API initialization can finish after the ASGI stack is built."""
import asyncio
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint
from vllm_ascend_hotreload.managed.profile import EXTENSION


def client():
    parallel = NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
                  worker_extension_cls=EXTENSION)
    cfg = NS(parallel_config=parallel, speculative_config=None, lora_config=None,
             cache_config=NS(enable_prefix_caching=False), kv_transfer_config=None)
    return NS(vllm_config=cfg)


class EarlyAdmission(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = FastAPI()
        self.endpoint = ManagedEndpoint()
        self.entered = asyncio.Event()
        self.done = asyncio.Event()

        @self.app.get("/unfinished")
        async def early():
            self.entered.set()
            await self.done.wait()
            return {"ok": True}

        @self.app.get("/ready")
        async def ready():
            return {"ok": True}

        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://local")
        self.addAsyncCleanup(self.http.aclose)

    async def start(self):
        module = "vllm.plugins.endpoint_plugins.interface"
        with patch.dict(sys.modules, {module: NS(start_endpoint_plugins=True)}), patch.dict(
            os.environ, {"RSI_LIVE_SCHEDULER": "1", "VLLM_SERVER_DEV_MODE": "0"}
        ):
            await self.endpoint.init_state(client(), self.app.state, NS(api_server_count=1))

    async def test_early_request_accounts_against_the_same_gate_until_completion(self):
        self.endpoint.attach_router(self.app)
        task = asyncio.create_task(self.http.get("/unfinished"))
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            stack = self.app.middleware_stack
            await self.start()
            self.assertIsNotNone(stack)
            self.assertIs(stack, self.app.middleware_stack)
            snapshot = await self.endpoint.handle({"action": "snapshot"})
            self.assertEqual(snapshot["code"], "READY")
            self.assertEqual(snapshot["requests"], 1)
            self.assertIs(self.endpoint.control.gate, self.endpoint.gate)
            self.assertFalse(self.endpoint.gate.idle.is_set())
        finally:
            self.done.set()
            await task
        self.assertEqual(self.endpoint.gate.requests, 0)
        self.assertTrue(self.endpoint.gate.idle.is_set())

    async def test_late_attachment_cannot_authorize_an_unfenced_update(self):
        self.assertEqual((await self.http.get("/ready")).status_code, 200)
        stack = self.app.middleware_stack
        with self.assertLogs("vllm_ascend_hotreload.managed.endpoint", "ERROR"):
            self.endpoint.attach_router(self.app)
        await self.start()
        self.assertIs(stack, self.app.middleware_stack)
        snapshot = await self.endpoint.handle({"action": "snapshot"})
        self.assertEqual(snapshot["code"], "READ_ONLY")
        self.assertIn("admission_install_failed", snapshot["restrictions"])
        self.assertIsNone(self.endpoint.control)
        self.assertIsNone(self.endpoint.api_member)
        self.assertEqual((await self.http.get("/ready")).status_code, 200)

    async def test_early_stack_respects_quarantine_and_has_no_private_route_bypass(self):
        self.endpoint.attach_router(self.app)
        self.assertEqual((await self.http.get("/ready")).status_code, 200)
        await self.start()
        self.endpoint.control.gate.quarantine()
        for path in ("/ready", "/v1/rsi/status", "/v1/admin/engine"):
            response = await self.http.get(path)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["code"], "engine_paused")
        self.assertEqual(self.endpoint.gate.rejected, 3)

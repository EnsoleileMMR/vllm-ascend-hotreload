"""Actual loopback sockets, ASGI management routes and CPU worker participants."""

import asyncio
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from threading import Thread
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
import torch
import uvicorn

from benchmarks import live_faults
from tests.test_live_transaction import Client, resources
from vllm_ascend_hotreload.live import plugin, worker


SECRET = "private-http-fault-fixture" * 2


class Faults(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.token = root / "management.token"
        self.token.write_text(SECRET, encoding="ascii")
        self.token.chmod(0o600)
        self.report = root / "report.json"
        stack.enter_context(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full"))
        stack.enter_context(patch.dict(os.environ, RSI_LIVE_TESTING="1", RSI_LIVE_SCHEDULER="1", TASK_QUEUE_ENABLE="0"))
        stack.enter_context(patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}))
        stack.enter_context(patch.object(torch, "npu", NS(synchronize=lambda: None, is_current_stream_capturing=lambda: True), create=True))
        stack.enter_context(patch.object(worker, "_resources", resources))
        stack.enter_context(patch.object(worker, "_memory", lambda: {}))
        self.streams = 0
        self.corrupt_stream = self.truncate = None
        self.health_prefix = []
        self.health_always = None
        self.health_seen = False
        self.single_chunk = False
        self.shapes = ()

    def serve(self):
        app = FastAPI()
        endpoint = plugin.LivePlugin()
        with patch.object(plugin, "read_token", return_value=b"Bearer " + SECRET.encode()):
            endpoint.attach_router(app)
        self.client = Client(endpoint.gate, self.shapes)
        asyncio.run(endpoint.init_state(self.client, NS(), NS(host="127.0.0.1")))
        self.control = endpoint.control

        @app.post("/v1/completions")
        async def inference(request: Request):
            data = await request.json()
            self.streams += 1
            index = self.streams
            for rank in self.client.workers:
                rank.step(0)
            return StreamingResponse(self.frames(data, index), media_type="text/event-stream")

        async def with_health(scope, receive, send):
            if scope.get("path") == "/health":
                self.health_seen = True
                status = self.health_prefix.pop(0) if self.health_prefix else self.health_always
                if status is not None:
                    return await Response(status_code=status)(scope, receive, send)
            await app(scope, receive, send)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        self.url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(
            with_health, log_config=None, log_level="error", access_log=False, lifespan="off", ws="none", http="h11"
        ))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()

        def shutdown():
            server.should_exit = True
            thread.join(5)
            self.assertFalse(thread.is_alive())

        self.addCleanup(shutdown)
        deadline = time.monotonic() + 5
        while not server.started:
            self.assertTrue(thread.is_alive() and time.monotonic() < deadline)
            time.sleep(0.01)

    async def frames(self, data, index):
        n = data["max_tokens"]
        size = n if self.single_chunk else 1
        for step in range(0, n, size):
            key = "token_id:42"
            probability = -0.75 if index == self.corrupt_stream else -0.5
            lp = {"tokens": [key] * size, "token_logprobs": [probability] * size, "top_logprobs": [
                {key: probability, "token_id:43": -2.0, "token_id:44": -3.0}
            ] * size}
            frame = dict(model="qwen4", choices=[dict(index=0, token_ids=[42] * size, logprobs=lp)])
            yield "data: " + json.dumps(frame) + "\n\n"
            if not step and index == self.overlap_index:
                # Hold the old stream open until the competing request was
                # refused. If the fence is absent, the test fails boundedly.
                deadline = time.monotonic() + 2
                while not (self.control.gate.rejected or (self.health_always is not None and self.health_seen)) \
                        and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
        frame = dict(model="qwen4", choices=[dict(index=0, finish_reason="length")],
                     usage=dict(prompt_tokens=len(data["prompt"]), completion_tokens=n))
        yield "data: " + json.dumps(frame) + "\n\n"
        if index != self.truncate:
            yield "data: [DONE]\n\n"

    def run_trial(self, inject=False, expected=0):
        self.overlap_index = 3 if inject else 2
        argv = ["--url", self.url, "--model", "qwen4", "--token-file", str(self.token),
                "--output", str(self.report), "--tokens", "6", "--timeout", "5"]
        out = StringIO()
        with redirect_stdout(out):
            code = live_faults.main(argv + (["--test-faults"] if inject else []))
        text = self.report.read_text(encoding="utf-8")
        self.assertNotIn(SECRET, out.getvalue() + text)
        self.assertNotIn(self.token.name, out.getvalue() + text)
        self.assertEqual(code, expected, text)
        report = json.loads(text)
        self.assertEqual(report["ok"], expected == 0)
        return report

    def test_eager_full_fault_scenario(self):
        self.serve()
        report = self.run_trial(inject=True)
        events = {item["event"]: item for item in report["events"]}
        self.assertEqual(events["partial_install_restored"]["rank"], 1)
        self.assertEqual(events["sse_overlap"]["concurrent_http"], 409)
        self.assertEqual(events["sse_overlap"]["new_request_http"], 503)
        self.assertGreater(events["sse_overlap"]["overlap_s"], 0)
        self.assertEqual(events["disconnected_commit"]["request_id"], events["idempotent_replay"]["request_id"])
        for name in ("wrong_instance", "unknown_site", "id_conflict", "stale_revision", "wrong_rollback"):
            self.assertEqual(events[name]["http"], 409)
        self.assertEqual(self.client.calls["abort"], 1)
        self.assertEqual(self.client.calls["commit"], 2)
        self.assertEqual(self.control.epoch, 2)
        self.assertFalse(self.control.history)
        self.assertEqual(events["baseline"]["output"], events["after_rollback"]["output"])

    def test_brief_200_before_503_requires_a_later_token(self):
        self.health_prefix = [200, 200]
        self.serve()
        report = self.run_trial()
        overlap = next(e for e in report["events"] if e["event"] == "sse_overlap")
        self.assertEqual(overlap["early_health_200"], 2)
        self.assertEqual(overlap["new_request_http"], 503)
        self.assertGreater(overlap["post_fence_s"], 0)

    def test_health_remaining_open_fails_with_expected_and_actual_status(self):
        self.health_always = 200
        self.serve()
        with patch.object(live_faults, "FENCE_TIMEOUT_S", 0.2):
            report = self.run_trial(expected=1)
        self.assertIn("/health expected HTTP 503, got HTTP 200", report["error"])
        self.assertEqual(report["cleanup"], "own_change_reverted")

    def test_health_timeout_preserves_last_observation_and_never_proves_a_fence(self):
        trial = object.__new__(live_faults.Trial)
        trial.client = NS(host="127.0.0.1", port=1, timeout=5)
        with patch.object(live_faults, "HTTPConnection") as client:
            connection = client.return_value
            connection.getresponse.return_value.__enter__.return_value.status = 200
            connection.request.side_effect = [None, TimeoutError(), TimeoutError()]
            with self.assertRaisesRegex(live_faults.Failed, "/health expected HTTP 503, got HTTP 200 before socket timeout"):
                trial.auth_and_admission("/health", {}, 503)
            with self.assertRaisesRegex(live_faults.Failed, "got no response before socket timeout"):
                trial.auth_and_admission("/health", {}, 503)
            self.assertEqual(connection.close.call_count, 3)

    def test_unexpected_health_status_cannot_be_retried(self):
        self.health_prefix = [502, 200]
        self.health_always = 200
        self.serve()
        report = self.run_trial(expected=1)
        self.assertIn("/health expected HTTP 503, got HTTP 502", report["error"])
        self.assertEqual(self.health_prefix, [200])

    def test_generic_503_without_admission_header_does_not_pass(self):
        self.health_always = 503
        self.serve()
        report = self.run_trial(expected=1)
        self.assertEqual(report["error"], "missing admission fence")
        self.assertEqual(report["cleanup"], "own_change_reverted")

    def test_done_and_usage_after_fence_do_not_count_as_tokens(self):
        self.single_chunk = True
        self.serve()
        report = self.run_trial(expected=1)
        self.assertEqual(report["error"], "no token observed after the admission fence")
        self.assertEqual(report["cleanup"], "own_change_reverted")

    def test_graph_mode_without_opt_in_never_injects(self):
        self.shapes = (1, 2)
        self.serve()
        report = self.run_trial()
        self.assertFalse(report["inject"])
        self.assertEqual(self.client.calls["abort"], 0)
        self.assertEqual([r.participant.graphs.rebuilds for r in self.client.workers], [2, 2])
        self.assertFalse(self.control.history)

    def test_testing_disabled_on_one_rank_refuses_before_install(self):
        self.serve()
        self.client.workers[1].participant.testing = False
        report = self.run_trial(inject=True, expected=1)
        self.assertEqual(report["phase"], "partial_install")
        self.assertEqual(self.client.calls["install"], 0)
        self.assertFalse(self.control.history)

    def test_truncated_sse_never_counts_as_success(self):
        self.serve()
        self.truncate = 1
        report = self.run_trial(expected=1)
        self.assertEqual(report["phase"], "baseline")
        self.assertEqual(self.client.calls["install"], 0)

    def test_active_probability_drift_restores_only_our_commit(self):
        self.serve()
        self.corrupt_stream = 3
        report = self.run_trial(expected=1)
        self.assertEqual(report["phase"], "active")
        self.assertEqual(report["cleanup"], "own_change_reverted")
        self.assertEqual(self.control.epoch, 2)
        self.assertFalse(self.control.history)

    def test_unknown_receipt_cannot_authorize_cleanup(self):
        self.serve()
        original = live_faults._Client.call

        def mismatched(client, action, payload=None):
            code, result = original(client, action, payload)
            if action == "receipt" and code == 200:
                result["request_id"] = "different"
            return code, result

        with patch.object(live_faults._Client, "call", mismatched):
            report = self.run_trial(expected=1)
        self.assertEqual(report["cleanup"], "unconfirmed")
        self.assertEqual(self.client.calls["commit"], 1)
        self.assertTrue(self.control.history)

    def test_existing_change_never_undone_by_preflight(self):
        self.serve()
        self.control.history.append(("existing", dict(live_faults.SPEC)))
        report = self.run_trial(expected=1)
        self.assertEqual(report["cleanup"], "no_writes")
        self.assertEqual(self.streams, 0)
        self.assertEqual(self.control.history[0][0], "existing")

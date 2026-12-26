"""Deterministic OpenAI completions fixtures. No model, network or NPU required."""

import asyncio
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from benchmarks.live_load import main, run
from benchmarks.live_metrics import compare, compare_cycle, summarize


def _choice(index, tokens, finish=None):
    names = [f"token_id:{t}" for t in tokens]
    return dict(index=index, token_ids=tokens, finish_reason=finish, logprobs={
        "tokens": names,
        "token_logprobs": [-0.25] * len(tokens),
        "top_logprobs": [{key: -0.25, "token_id:999": -2.2} for key in names],
    })


def _frames(request):
    body = json.loads(request.content)
    batch = body["prompt"]
    if isinstance(batch[0], int):
        batch = [batch]
    model = body["model"]
    steps = body["max_tokens"]
    usage = dict(prompt_tokens=sum(map(len, batch)), completion_tokens=steps * len(batch))
    if not body["stream"]:
        choices = [_choice(i, list(range(10 + i, 10 + i + steps)), "length") for i in reversed(range(len(batch)))]
        return [dict(model=model, choices=choices, usage=usage)]
    frames = []
    for n in range(steps):
        for i in reversed(range(len(batch))):
            frames.append(dict(model=model, choices=[_choice(i, [10 + i + n])]))
    for i in range(len(batch)):
        frames.append(dict(model=model, choices=[_choice(i, [], "length")]))
    frames.append(dict(model=model, choices=[], usage=usage))
    return frames


def _response(request, *, change=None, done=True):
    frames = _frames(request)
    if change:
        change(frames)
    if not json.loads(request.content)["stream"]:
        return httpx.Response(200, json=frames[0])
    data = ": keepalive\n\n" + "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    if done:
        data += "data: [DONE]\n\n"
    return httpx.Response(200, text=data, headers={"Content-Type": "text/event-stream"})


def _run(handler=_response, **options):
    defaults = dict(lengths=(11,), max_tokens=3, top_k=2)
    return run("http://localhost:9000/v1", "synthetic", transport=httpx.MockTransport(handler),
               **{**defaults, **options})


class LiveLoad(unittest.TestCase):
    def test_identity_batching_and_timings(self):
        received = []

        def handle(request):
            self.assertEqual(request.url.path, "/v1/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer dummy-secret")
            body = json.loads(request.content)
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(body["return_tokens_as_token_ids"] and body["ignore_eos"])
            for prompt in body["prompt"]:
                self.assertTrue(all(100 < token < 20000 for token in prompt))
            received.append(body["prompt"])
            return _response(request)

        params = dict(lengths=(5, 11), batch_size=2, repeats=2, api_key="dummy-secret")
        buffered = _run(handle, **params)
        streamed = _run(handle, stream=True, **params)
        self.assertEqual(received[:2] * 4, received)
        self.assertNotIn("dummy-secret", json.dumps(buffered))
        self.assertTrue(compare(buffered, streamed)["ok"])
        self.assertEqual(buffered["summary"]["ttft_ms"]["n"], 0)
        self.assertEqual(streamed["summary"]["ttft_ms"]["n"], 8)
        self.assertEqual(streamed["summary"]["tpot_ms"]["n"], 8)
        self.assertEqual(streamed["summary"]["latency_ms"]["n"], 4)
        self.assertEqual(streamed["summary"]["output_tokens"], 24)
        self.assertIsNone(streamed["summary"]["ttft_ms"]["p99"])
        self.assertGreater(streamed["summary"]["throughput_tokens_s"], 0)
        self.assertEqual(streamed["records"][0]["choices"][1]["tokens"], [11, 12, 13])

    def test_tail_minimums_and_goodput(self):
        record = _run()["records"][0]
        failed = {"ok": False}
        report = summarize([record] * 19 + [failed], 3)
        self.assertEqual(report["throughput_tokens_s"], 19)
        self.assertIsNone(report["latency_ms"]["p95"])
        self.assertIsNotNone(summarize([record] * 20, 1)["latency_ms"]["p95"])
        self.assertIsNone(summarize([record] * 99, 1)["latency_ms"]["p99"])
        self.assertIsNotNone(summarize([record] * 100, 1)["latency_ms"]["p99"])

    def test_timeout_and_recovery(self):
        count = 0

        async def handle(request):
            nonlocal count
            count += 1
            if count == 1:
                await asyncio.sleep(1)
            if count == 2:
                return httpx.Response(503, text="private error")
            return _response(request)

        report = _run(handle, repeats=3, timeout=0.05)
        self.assertFalse(report["ok"])
        self.assertEqual([r.get("error") for r in report["records"]], ["timeout", "HTTP 503", None])
        self.assertEqual(report["summary"]["failed_requests"], 2)
        self.assertEqual(report["summary"]["error_counts"], {"timeout": 1, "HTTP 503": 1})
        self.assertEqual(report["summary"]["output_tokens"], 3)
        self.assertNotIn("private error", json.dumps(report))
        self.assertFalse(compare(report, report)["ok"])

    def test_concurrency_is_bounded(self):
        active = peak = 0

        async def handle(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return _response(request)

        report = _run(handle, concurrency=2, repeats=5)
        self.assertTrue(report["ok"])
        self.assertEqual(peak, 2)
        self.assertEqual([r["id"] for r in report["records"]], list(range(5)))

    def test_sse_incomplete_error_and_empty_tail(self):
        self.assertTrue(_run(stream=True)["ok"])
        for broken in (
            lambda req: _response(req, done=False),
            lambda req: _response(req, change=lambda frames: frames.pop(-2)),
            lambda req: _response(req, change=lambda frames: frames.pop(0)),
            lambda req: _response(req, change=lambda frames: frames.append({"error": {"message": "bad"}})),
            lambda req: _response(req, change=lambda frames: frames.append(frames[0])),
            lambda req: httpx.Response(200, text="data: {\n\ndata: [DONE]\n\n"),
        ):
            report = _run(broken, stream=True)
            self.assertFalse(report["ok"])
            self.assertEqual(report["summary"]["output_tokens"], 0)

    def test_coalesced_first_chunk_has_no_tpot(self):
        def merge(frames):
            frames[:3] = [dict(model="synthetic", choices=[_choice(0, [10, 11, 12])])]

        report = _run(lambda req: _response(req, change=merge), stream=True)
        self.assertTrue(report["ok"])
        self.assertEqual(report["summary"]["ttft_ms"]["n"], 1)
        self.assertEqual(report["summary"]["tpot_ms"]["n"], 0)

    def test_wrong_model_usage_indices_or_ids_are_rejected(self):
        for corrupt in (
            lambda f: f[0].update(model="unknown"),
            lambda f: f[0]["usage"].update(prompt_tokens=999),
            lambda f: f[0]["choices"][0].update(index=0),
            lambda f: f[0]["choices"][0].update(token_ids=[1, 2, 3]),
            lambda f: f[0]["choices"][0].update(prompt_token_ids=[1]),
            lambda f: f[0]["choices"][0].update(finish_reason="stop"),
            lambda f: f[0]["choices"][0]["logprobs"].update(top_logprobs=[]),
        ):
            report = _run(lambda req: _response(req, change=corrupt), batch_size=2)
            self.assertFalse(report["ok"])

    def test_inputs_are_reproducible_and_configurable(self):
        first = _run(prompts=[[12, 543, 767]])
        second = _run(prompts=[[12, 543, 768]])
        self.assertFalse(compare(first, second)["ok"])
        self.assertTrue(compare(first, json.loads(json.dumps(first)))["ok"])
        for invalid in ({"lengths": []}, {"prompts": [[-1]]}, {"prompts": [[1]], "batch_size": 2},
                        {"batch_size": 0}, {"timeout": float("nan")}, {"concurrency": False}):
            with self.assertRaises(ValueError):
                _run(**invalid)


class Comparison(unittest.TestCase):
    def test_changes_are_visible_even_if_tokens_match(self):
        a = _run()
        b = copy.deepcopy(a)
        choice = b["records"][0]["choices"][0]
        choice["top_logprobs"][1]["999"] -= 0.125
        result = compare(a, b)
        self.assertFalse(result["ok"])
        self.assertEqual(result["token_mismatches"], 0)
        self.assertEqual(result["max_abs_topk_logprob"], 0.125)
        self.assertEqual(result["first_difference"]["position"], 1)
        self.assertTrue(compare(a, b, atol=0.125)["ok"])
        choice["top_logprobs"][1]["998"] = choice["top_logprobs"][1].pop("999")
        self.assertEqual(compare(a, b, atol=1)["topk_mismatches"], 1)

    def test_wrong_tokens_and_failed_rollback(self):
        a = _run()
        b = copy.deepcopy(a)
        choice = b["records"][0]["choices"][0]
        choice["tokens"][0] = 73
        choice["top_logprobs"][0]["73"] = choice["top_logprobs"][0].pop("10")
        self.assertEqual(compare(a, b)["token_mismatches"], 1)
        self.assertFalse(compare_cycle(a, b, a, a, a)["ok"])
        self.assertFalse(compare_cycle(a, a, b, a, a, equivalent=False)["ok"])
        self.assertTrue(compare_cycle(a, a, b, b, a, equivalent=False)["ok"])
        self.assertFalse(compare_cycle(a, a, a, a, a, equivalent=False)["ok"])
        mismatch = _run(seed=3)
        self.assertFalse(compare_cycle(a, a, mismatch, mismatch, a, equivalent=False)["ok"])
        self.assertFalse(compare_cycle(a, a, b, b, a)["ok"])
        self.assertFalse(compare_cycle(a, a, a, a, b)["checks"]["restored"]["ok"])

    def test_lost_and_malformed_records(self):
        a = _run(repeats=2)
        for corrupt in (
            lambda r: r["records"].pop(),
            lambda r: r["config"].pop("model"),
            lambda r: r["records"][1].update(id=0),
            lambda r: r["records"][0]["choices"].clear(),
            lambda r: r["records"][0]["choices"][0]["top_logprobs"][1].update({"999": float("nan")}),
            lambda r: r["records"][0]["choices"][0]["logprobs"].pop(),
            lambda r: r.update(ok=False),
        ):
            broken = copy.deepcopy(a)
            corrupt(broken)
            self.assertFalse(compare(a, broken)["ok"])
        with self.assertRaises(ValueError):
            compare(a, a, atol=float("nan"))

    def test_compare_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", new_callable=io.StringIO):
            a, b = (Path(tmp) / name for name in ("a.json", "b.json"))
            a.write_text(json.dumps(_run()), encoding="utf-8")
            b.write_text(json.dumps(_run(seed=88)), encoding="utf-8")
            for path, expected in ((a, 0), (b, 1)):
                with patch("sys.argv", ["live_load", "compare", str(a), str(path)]):
                    self.assertEqual(main(), expected)
                with patch("sys.argv", ["live_load", "cycle", str(a), str(a), str(a), str(a), str(path)]):
                    self.assertEqual(main(), expected)

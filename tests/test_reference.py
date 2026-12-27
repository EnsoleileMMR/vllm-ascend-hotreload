"""Synthetic OpenAI and AsyncLLM responses for a teacher-forced stock gate."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.managed import cli
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.reference import capture, scores, compare, confirmed, validate
from vllm_ascend_hotreload.managed.reference import check_engine, measure


def complete(body):
    ids = body["prompt"]
    rows = [None] + [{"99": {"logprob": -0.01}, str(t): {"logprob": -i - 2.0}}
                    for i, t in enumerate(ids[1:])]
    return {"choices": [{"prompt_token_ids": ids, "prompt_logprobs": rows}]}


def reference():
    return capture(complete, "stock", [[2, 4, 8], [1, 2, 3]], rounds=3, atol=0.125, max_bias=0.03125)


class Reference(unittest.TestCase):
    def test_stock_repeats_and_selects_actual_not_top_token(self):
        calls = []

        def stock(body):
            calls.append(body)
            return complete(body)

        ref = capture(stock, "test", [[7, 5, 4], [8, 8]], rounds=3, atol=0)
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(x["return_token_ids"] and x["prompt_logprobs"] == 1
                            and not x["add_special_tokens"] and not x["stream"] for x in calls))
        self.assertEqual(ref["logprobs"], [-2.0, -3.0, -2.0])
        self.assertEqual(ref["stock_spread"], 0)
        self.assertEqual(validate(ref), 3)
        args = cli.parse(["reference", "--base-url", "http://localhost:8000", "--model", "dev",
                          "--tokens", "tokens.json", "--atol", "0.01", "--json"])
        self.assertEqual((args.action, args.rounds), ("reference", 3))

    def test_rejects_unstable_stock_without_relaxing_the_threshold(self):
        changes = iter((0, 0.25, 0))

        def stock(body):
            data = complete(body)
            data["choices"][0]["prompt_logprobs"][1]["4"]["logprob"] += next(changes)
            return data

        with self.assertRaises(Rejected) as ctx:
            capture(stock, "test", [[2, 4]], rounds=3, atol=0.01)
        self.assertEqual(ctx.exception.code, "UNSTABLE_REFERENCE")

    def test_per_replica_bias_and_outlier_verdicts(self):
        ref = reference()
        values = ref["logprobs"]
        clean = [x + y for x, y in zip(values, [0.125, -0.125, 0, 0])]
        self.assertTrue(compare(ref, [values, clean])["passed"])
        biased = [x + 0.0625 for x in values]
        bad = compare(ref, [values, biased])
        self.assertFalse(bad["passed"])
        self.assertEqual([r["passed"] for r in bad["replicas"]], [True, False])
        self.assertEqual(bad["replicas"][1]["mean_signed"], 0.0625)
        outlier = [x + y for x, y in zip(values, [0, -0.25, 0.25, 0])]
        self.assertFalse(compare(ref, [outlier])["passed"])

    def test_engine_format_requires_exact_ids_and_alignment(self):
        rows = [None, {99: NS(logprob=-0.01), 4: NS(logprob=-2.0)}]
        self.assertEqual(scores([2, 4], [2, 4], rows), [-2.0])
        for ids, data in (([4, 2], rows), ([2, 4], [None]), ([2, 4], None), ([2, 4], [None, {}]),
                          ([2, 4], [None, {4: NS(logprob=float("nan"))}])):
            with self.assertRaises(Rejected):
                scores([2, 4], ids, data)

    def test_confirmation_checks_every_phase_replica_and_reference(self):
        from copy import deepcopy
        ref = reference()
        phase = compare(ref, [ref["logprobs"]] * 2)
        report = {"before": phase, "candidate": phase}
        self.assertTrue(confirmed(ref, report, "apply", 2))
        self.assertFalse(confirmed(ref, report, "trial", 2))
        self.assertFalse(confirmed(ref, report, "apply", 1))
        self.assertFalse(confirmed(dict(ref, atol=0.25), report, "apply", 2))
        self.assertFalse(confirmed(ref, {"restored": phase}, "apply", 2))
        for delta in ({"dp": 0}, {"positions": 1}, {"mean_signed": 0.125}, {"passed": 1}, {"max_abs": 0.5}):
            bad = deepcopy(phase)
            bad["replicas"][1].update(delta)
            self.assertFalse(confirmed(ref, {"restored": bad}, "rollback", 2))

    def test_cli_against_loopback_stock_fixture(self):
        from contextlib import redirect_stdout
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from threading import Thread
        from vllm_ascend_hotreload.live_cli import main

        calls = []

        class Stock(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers.get("Authorization"), request))
                data = json.dumps(complete(request)).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Stock) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                path = Path(tmp) / "ids.json"
                path.write_text("[[2,4,8],[1,2,3]]", encoding="utf8")
                url = "http://127.0.0.1:" + str(server.server_port) + "/v1"
                with redirect_stdout(io.StringIO()) as output:
                    code = main(["reference", "--base-url", url, "--model", "stock", "--tokens", str(path),
                                 "--atol", "0.125", "--max-bias", "0.03125", "--json"])
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(output.getvalue()), reference())
                self.assertEqual(len(calls), 6)
                self.assertTrue(all(p == "/v1/completions" and h is None for p, h, _ in calls))
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_invalid_parameters_never_contact_the_endpoint(self):
        for ids in ([], [[4]], [[1, True]], [[1, 3.0]], [[1, -2]], [[1, 2]] * 17, [[2] * 514]):
            with self.assertRaises(Rejected):
                capture(self.fail, "model", ids, rounds=3, atol=0)
        for fields in ({"atol": float("inf")}, {"max_bias": -1}, {"stock_spread": 1},
                       {"rounds": 0}, {"logprobs": [0]}, {"file": "should-not-open"}):
            with self.assertRaises(Rejected):
                validate(dict(reference(), **fields))


class Measurements(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = NS(cache_config=NS(), model_config=NS(max_model_len=20, get_vocab_size=lambda: 10))
        self.control = NS(gate=NS(open=False), group=NS(dp=2), client=NS(vllm_config=self.config))

    def test_checks_capabilities_before_scheduling(self):
        ref = reference()
        check_engine(self.control, ref)
        self.config.cache_config.kv_sharing_fast_prefill = True
        with self.assertRaisesRegex(Rejected, "KV-sharing"):
            check_engine(self.control, ref)
        self.config.cache_config.kv_sharing_fast_prefill = False
        self.config.model_config.max_model_len = 3
        with self.assertRaisesRegex(Rejected, "context"):
            check_engine(self.control, ref)
        self.config.model_config.max_model_len = 15
        self.config.model_config.get_vocab_size = lambda: 8
        with self.assertRaisesRegex(Rejected, "vocabulary"):
            check_engine(self.control, ref)

    def test_lmhead_tp_blocks_scoring_only_at_plan_and_execution(self):
        from vllm_ascend_hotreload.managed.reference import scoring_blocker
        from vllm_ascend_hotreload.managed.planner import Plan

        ref = reference()
        for fine in ({"lmhead_tensor_parallel_size": 2}, NS(lmhead_tensor_parallel_size=4)):
            self.config.additional_config = {"finegrained_tp_config": fine}
            with self.assertRaisesRegex(Rejected, "LM-head TP"):
                check_engine(self.control, ref)
            frontend = dict(instance="a", revision=0, topology={"tp": 4},
                            features={"prompt_scoring_blocker": scoring_blocker(self.config)})
            runtime = {"levels": ["L0"], "site": "runner.sample"}
            self.assertIsInstance(Plan.create(frontend, {}, runtime, "L0"), Plan)
            with self.assertRaisesRegex(Rejected, "LM-head TP"):
                Plan.create(frontend, {}, runtime, "L0", logprob_ref=ref)
        for width in (0, 1):
            self.config.additional_config = {"finegrained_tp_config": {"lmhead_tensor_parallel_size": width}}
            check_engine(self.control, ref)

    async def test_all_cores_must_return_the_aligned_scores(self):
        from vllm_ascend_hotreload.live import transaction
        missing = False

        async def batch(control, prompts, count, *, prompt_scores):
            self.assertTrue(prompt_scores)
            ids, = prompts
            rows = [None, {ids[1]: NS(logprob=-2.)}, {ids[2]: NS(logprob=-3.)}]
            item = NS(prompt_token_ids=ids, prompt_logprobs=rows)
            return [item] if missing else [item, item]

        with patch.object(transaction, "_batch", batch), patch.object(transaction, "resume", AsyncMock()), \
                patch.object(transaction, "pause", AsyncMock()) as drain:
            result = await measure(self.control, reference())
            self.assertEqual(len(result["replicas"]), 2)
            self.assertTrue(result["passed"])
            missing = True
            with self.assertRaises(transaction.Refused):
                await measure(self.control, reference())
            self.assertEqual(drain.await_count, 2)
            self.control.gate.open = True
            with self.assertRaises(transaction.Uncertain):
                await measure(self.control, reference())
            self.assertEqual(drain.await_count, 2)

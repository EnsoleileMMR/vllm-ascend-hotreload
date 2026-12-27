import copy
import json
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from benchmarks import managed_idle as idle

CONFIG = {"model": "test", "profile": "dev-tp2", "seed": 1234, "requests": 20, "concurrency": 4,
          "rounds": 5, "warmup": 1, "tokens": 3, "prompt_tokens": 8, "timeout": 10}


def phase(uid, speed=100, lat=10):
    record = dict.fromkeys(idle.METRICS, lat)
    record.update(tokens_s=speed, inputs="f"*64, outputs="e"*64)
    return {"kind": "managed" if uid == "b" else "native", "capture_id": uid, "format": 1,
            "idle_session": "1"*64 if uid == "b" else None,
            "rounds": [dict(record) for _ in range(5)], "config": dict(CONFIG)}


class Evidence(TestCase):
    def test_tail_latency_must_be_reported_consistently(self):
        a, b, c = (phase(label) for label in "abc")
        for run in (a, b, c):
            for row in run["rounds"]:
                row.update(dict.fromkeys(idle.TAIL, 10))
        for row in b["rounds"]:
            row["latency_p99_ms"] = 20
        self.assertEqual(idle.compare(a, b, c)["metrics"]["latency_p99_ms"]["verdict"], "REGRESSION")
        del b["rounds"][0]["tpot_p99_ms"]
        with self.assertRaises(ValueError):
            idle.compare(a, b, c)

    def test_correct_and_regression(self):
        result = idle.compare(phase("a"), phase("b", 99, 10.1), phase("c"))
        self.assertEqual(result["verdict"], "WITHIN_TOLERANCE")
        for candidate in [phase("b", 96), phase("b", 101, 11)]:
            self.assertEqual(idle.compare(phase("a"), candidate, phase("c"))["verdict"], "REGRESSION")
        self.assertEqual(idle.compare(phase("a"), phase("b"), phase("c", 106))["verdict"], "INCONCLUSIVE")

    def test_bad_evidence(self):
        for change in [lambda r: r["rounds"].pop(), lambda r: r["rounds"][4].update(tokens_s=float("nan")),
                       lambda r: r.update(idle_session=""), lambda r: r["rounds"][1].update(inputs="a"*64),
                       lambda r: r["config"].update(tokens=8)]:
            candidate = phase("b")
            change(candidate)
            with self.assertRaises(ValueError):
                idle.compare(phase("a"), candidate, phase("c"))
        with self.assertRaises(ValueError):
            idle.compare(phase("a"), phase("b"), phase("a"))

    def test_wrong_output_takes_priority_over_speed(self):
        b = phase("b", 180)
        b["rounds"][0].update(outputs="b"*64)
        self.assertEqual(idle.compare(phase("a"), b, phase("c"))["verdict"], "OUTPUT_MISMATCH")

    def test_packed_native_drift_does_not_hide_managed_mismatches(self):
        runs = [phase(label) for label in "abc"]
        for run in runs:
            run["config"]["packed"] = True
            for row in run["rounds"]:
                row["sequence_hashes"] = ["a"*64]*20
                row["outputs"] = idle.digest(row["sequence_hashes"])
        for i in (1, 2):
            row = runs[i]["rounds"][0]
            row["sequence_hashes"][i] = "e"*64
            row["outputs"] = idle.digest(row["sequence_hashes"])
        report = idle.compare(*runs)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")
        self.assertEqual(report["agreement"]["stable_native"], 99)
        self.assertEqual(report["agreement"]["managed_mismatch_on_stable_native"], 1)
        runs[1]["rounds"][3]["sequence_hashes"].pop()
        with self.assertRaises(ValueError):
            idle.compare(*runs)


class Measurements(IsolatedAsyncioTestCase):
    async def test_packed_interleaving_does_not_reorder_sequences(self):
        import httpx
        calls = []

        def respond(req):
            prompts = json.loads(req.content)["prompt"]
            self.assertEqual(list(map(len, prompts)), [8]*4)
            calls.append(prompts)
            lines = []
            for i in range(3):
                for j in (2, 1, 3, 0):
                    data = {"model": "test", "choices": [{"index": j, "token_ids": [i + j],
                            "finish_reason": "length" if i == 2 else None}]}
                    lines.append("data: " + json.dumps(data) + "\n\n")
            lines.append('data: {"model":"test","choices":[],"usage":{"prompt_tokens":32,"completion_tokens":12}}\n\n')
            return httpx.Response(200, text="".join(lines) + "data: [DONE]\n\n")

        config = dict(CONFIG, packed=True)
        report = await idle.capture("http://127.0.0.1:8000", config, transport=httpx.MockTransport(respond))
        self.assertEqual(len(calls), 30)
        expected = [idle.digest([i, i+1, i+2]) for i in range(4)]*5
        self.assertEqual(report["rounds"][0]["sequence_hashes"], expected)
        self.assertEqual(report["rounds"][0]["outputs"], idle.digest(expected))
        with self.assertRaisesRegex(ValueError, "complete"):
            await idle.capture("http://127.0.0.1:8000", dict(config, requests=21),
                               transport=httpx.MockTransport(respond))

    async def test_stock_stream_has_no_logprob_overhead_or_user_text_in_report(self):
        import httpx
        requests = []

        def respond(req):
            payload = json.loads(req.content)
            self.assertTrue(payload["stream"])
            self.assertNotIn("logprobs", payload)
            requests.append(payload["prompt"])
            lines = []
            for i in range(3):
                data = {"model": "test", "choices": [{"index": 0, "token_ids": [i], "text": "dummy",
                        "finish_reason": "length" if i == 2 else None}]}
                if i == 2:
                    data["usage"] = {"prompt_tokens": 8, "completion_tokens": 3}
                lines.append("data: " + json.dumps(data) + "\n\n")
            return httpx.Response(200, text="".join(lines) + "data: [DONE]\n\n")

        report = await idle.capture("http://127.0.0.1:8000", CONFIG, transport=httpx.MockTransport(respond))
        self.assertEqual(len(requests), 120)
        self.assertEqual(len(report["rounds"]), 5)
        self.assertNotIn("dummy", json.dumps(report))
        self.assertNotIn(json.dumps(requests[0]), json.dumps(report))
        self.assertEqual(len(set(map(tuple, requests))), 120)

    async def test_a_restored_trial_or_restart_cannot_count_as_idle(self):
        clean = {"code": "GROUP_READY", "frontends": [{"revision": 0, "instance": "p", "topology": {"api": 1},
                 "serving_port": 8000, "requests": 0, "code": "API_ONLY"}], "session": "a",
                 "transactions_started": 0}
        for corrupt in [lambda r: r.update(transactions_started=1), lambda r: r.update(session="b"),
                        lambda r: r["frontends"][0].update(serving_port=8123)]:
            end = copy.deepcopy(clean)
            corrupt(end)
            with (patch.object(idle, "request", side_effect=[clean, end]),
                  patch.object(idle, "_round", return_value={}), self.assertRaises(ValueError)):
                await idle.capture("http://127.0.0.1:8000", CONFIG, target="dev")

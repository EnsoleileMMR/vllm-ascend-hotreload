"""CPU-only chat protocol and transaction tests using in-memory HTTP responses."""

import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from benchmarks import live_chat as chat
from tests.test_live_summary import Engine, HOST, KV, OUTSIDE, SCHED


MODEL = "private-model"
PROMPT = "private-prompt"
GRAPH = dict(kind="python", site="model.forward", variant="observe")
SCHEDULE = dict(kind="python", site="engine.scheduler.schedule", variant="observe")


class Control(Engine):
    def __init__(self):
        super().__init__()
        self.writes, self.receipts = [], {}
        self.lose_ack = set()
        self.bad_ack = self.reject = self.miss_sse = False
        self.lost_rollback = None
        self.samples = 0

    def status(self, served):
        state = super().status(served)
        if self.active and served:
            self.samples += 1
            n = 0 if self.miss_sse else self.samples
            for worker in state["workers"]:
                if worker["active"]:
                    worker["active"]["stats"]["calls"] += n
                    worker["graph"]["replays"]["1"] += n
            if state["host"]:
                state["host"]["stats"]["calls"] += n
            if state["quota"]:
                state["quota"]["metrics"]["issued_blocks"] += n
            for key in ("steps", "total_scheduled_tokens"):
                state["scheduler"]["metrics"][key] += n
        return state

    def call(self, action, body=None):
        if action == "status":
            return super().call(action)
        if action == "receipt":
            return self.receipts.get(body["request_id"], (404, dict(code="UNKNOWN_REQUEST")))
        self.writes.append(action)
        assert body["expected_epoch"] == self.epoch and body["instance"] == "private-engine"
        if action == "rollback":
            assert self.target and body["target_request_id"] == self.target
            if self.lost_rollback == {}:
                self.lost_rollback = body.copy()
                raise TimeoutError("private-rollback-lost")
            if self.lost_rollback:
                assert self.lost_rollback == body
        if self.reject and action == "apply":
            return 409, dict(code="REJECTED", reason="private-server-error")
        self.samples = 0
        status, reply = self.receipts[body["request_id"]] = super().call(action, body)
        if action in self.lose_ack:
            raise TimeoutError("private-http-error")
        if self.bad_ack and action == "apply":
            reply = dict(reply, request_id="private-wrong-id")
        return status, reply


class ScheduleControl(Control):
    """Exercise a scheduler-owned Python method with independent code generation."""

    def status(self, served):
        state = super().status(served)
        binding = state["host"]
        state["host"] = None
        if binding:
            binding["site"] = SCHEDULE["site"]
            binding["stats"]["errors"] = 0
        state["scheduler"].update(schedule_patch=binding, schedule_generation=self.epoch)
        return state

    def call(self, action, body=None):
        if action not in ("apply", "rollback"):
            return super().call(action, body)
        if action == "apply":
            self.last_site = body["site"]
            body = dict(body, site=HOST["site"])
        status, reply = super().call(action, body)
        reply["plan"]["site"] = self.last_site
        reply.pop("host", None)
        reply["scheduler"] = self.status(False)["scheduler"]
        return status, reply


def _scores(token):
    top = [dict(token=f"token_id:{token + k}", logprob=-0.5 - k, bytes=[49, 50]) for k in range(5)]
    return dict(top[0], bytes=[65], top_logprobs=top)


def _response(payload, alternate):
    stream, n = payload["stream"], payload["max_tokens"]
    prompt = payload["messages"][0]["content"]
    scores = [_scores(9000 + i + len(prompt)) for i in range(n)]
    reason = "reasoning" if alternate else "reasoning_content"
    usage = dict(prompt_tokens=len(prompt), completion_tokens=n, total_tokens=n + len(prompt))
    # Modes may serialize the same engine output differently. Never mix their references.
    text = "private-visible" + ("流" if stream else "普通")
    if not stream:
        msg = dict(role="assistant", content=text, **{reason: "private-reasoning"})
        choice = dict(index=0, message=msg, logprobs=dict(content=scores), finish_reason="length")
        return [dict(id="private-id", model=MODEL, choices=[choice], usage=usage)]

    def frame(msg, steps=None, finish=None):
        lp = None if steps is None else dict(content=steps)
        return dict(model=MODEL, choices=[dict(index=0, delta=msg, logprobs=lp, finish_reason=finish)])

    split = 1 if alternate else n - 1
    return [
        frame(dict(role="assistant", content="")), frame({reason: "private-"}, scores[:split]),
        frame({reason: "reasoning", "content": text}, scores[split:]),
        frame({}, [], "length"), dict(model=MODEL, choices=[], usage=usage),
    ]


class Chat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(url="http://127.0.0.1:8000/v1", timeout=2, tokens=3, rounds=None,
                                    token_file=root / "private-token", output=root / "chat.json",
                                    specs=root / "specs.json", prompts=root / "prompts.json", model=MODEL)
        self.args.prompts.write_text(json.dumps([PROMPT]))
        self.control = Control()
        self.change = None
        self.requests = []

    def serve(self, request):
        self.assertEqual(request.url.path, "/v1/chat/completions")
        self.assertNotIn("authorization", request.headers)
        payload = json.loads(request.content)
        self.requests.append(payload)
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_logprobs"], 5)
        for key in ("logprobs", "ignore_eos", "return_tokens_as_token_ids"):
            self.assertIs(payload[key], True)
        if payload["stream"]:
            self.assertEqual(payload["stream_options"], {"include_usage": True})
        frames = _response(payload, len(self.requests) % 4 < 2)
        done = "[DONE]"
        if self.change is not None:
            result = self.change(len(self.requests), frames)
            if isinstance(result, httpx.Response):
                return result
            if isinstance(result, str):
                done = result
        if not payload["stream"]:
            return httpx.Response(200, json=frames[0])
        data = ": ping\n\n" + "".join("data: " + json.dumps(f) + "\n\n" for f in frames)
        if done:
            data += "data: " + done + "\n\n"
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream; charset=utf-8"})

    def exercise(self, specs=(OUTSIDE,)):
        self.args.specs.write_text(json.dumps(specs))
        self.requests.clear()
        with patch.object(chat, "_Client", return_value=self.control):
            report = asyncio.run(chat.run(self.args, transport=httpx.MockTransport(self.serve)))
        for private in ("private-", "token_id:", '"token_ids":', '"scores":', '"top_logprobs": ['):
            self.assertNotIn(private, json.dumps(report))
        return report

    def test_all_owners_two_modes_per_prompt_each_cycle(self):
        self.args.prompts = None
        specs = [GRAPH, HOST, OUTSIDE, KV, SCHED, dict(kind="native", site="model.forward", variant="copy"),
                 dict(kind="triton", site="sample.token_ranks", variant="tile4096")]
        report = self.exercise(specs)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["completed_requests"], 16 * len(specs))
        self.assertEqual(report["checked_tokens"], 16 * 3 * len(specs))
        self.assertEqual(self.control.writes, ["apply", "rollback"] * len(specs))
        self.assertEqual([r["messages"][0]["content"] for r in self.requests], chat.PROMPTS * (len(specs) * 8))
        for row in report["cycles"]:
            self.assertTrue(row["execution_verified"])
            self.assertGreater(row["apply_s"], 0)
            self.assertGreater(row["rollback_s"], 0)
            self.assertEqual(row["rollback"], "verified")
            expected = [r["sha256"] for r in row["phases"]["baseline"]]
            self.assertEqual(len(set(expected)), 4)
            for records in row["phases"].values():
                self.assertEqual([r["sha256"] for r in records], expected)
                for r in records:
                    self.assertEqual(r["completion_tokens"], 3)
                    self.assertTrue(r["latency_ms"] >= 0 and r["reasoning_bytes"] and r["visible_bytes"])
                    self.assertEqual(r["stream"], r["ttft_ms"] is not None)

    def test_reasoning_only_and_visible_only_messages(self):
        def change(i, frames):
            if len(frames) == 1:
                frames[0]["choices"][0]["message"]["content"] = None
            else:
                for f in frames[:-1]:
                    delta = f["choices"][0]["delta"]
                    delta.pop("reasoning", None)
                    delta.pop("reasoning_content", None)
        self.change = change
        result = self.exercise()
        self.assertTrue(result["ok"], result)
        a, b = result["cycles"][0]["phases"]["hot"]
        self.assertEqual(a["visible_bytes"], 0)
        self.assertEqual(b["reasoning_bytes"], 0)

    def test_baseline_drift_does_not_write(self):
        def drift(i, frames):
            if i == 3:
                frames[0]["choices"][0]["message"]["content"] += " "
        self.change = drift
        report = self.exercise()
        self.assertFalse(report["ok"])
        self.assertEqual(self.control.writes, [])
        self.assertEqual(report["cycles"][0]["errors"][0]["phase"], "repeat")

    def test_hidden_reasoning_or_top_probability_drift_rolls_back(self):
        for what in ("reason", "top", "bytes", "token"):
            with self.subTest(what=what):
                def drift(i, frames):
                    if i == 6:
                        choice = frames[1]["choices"][0]
                        if what == "reason":
                            choice["delta"]["reasoning_content"] += "!"
                        elif what == "top":
                            choice["logprobs"]["content"][0]["top_logprobs"][-1]["logprob"] -= 1e-6
                        elif what == "bytes":
                            choice["logprobs"]["content"][0]["bytes"] = [66]
                        else:
                            choice["logprobs"]["content"][0] = _scores(8888)
                self.change = drift
                report = self.exercise()
                self.assertFalse(report["ok"])
                row = report["cycles"][0]
                self.assertEqual(row["errors"], [dict(phase="hot", reason="chat output drift")])
                self.assertEqual(row["rollback"], "verified")
                self.assertTrue(all(r["ok"] for r in row["phases"]["restored"]))

    def test_protocol_or_timeout_failure_restores_before_returning(self):
        for fault in ("missing_done", "after_done", "usage", "duplicated", "incomplete", "missing",
                      "finish", "role", "timeout", "error", "redirect", "alias"):
            with self.subTest(fault=fault):
                def corrupt(i, frames):
                    if i != 6:
                        return None
                    choice = frames[1]["choices"][0]
                    step = choice["logprobs"]["content"][0]
                    if fault == "missing_done":
                        return ""
                    if fault == "after_done":
                        return "[DONE]\n\ndata: [DONE]"
                    if fault == "usage":
                        frames[-1]["usage"]["completion_tokens"] -= 1
                    if fault == "duplicated":
                        step["top_logprobs"][-1] = step["top_logprobs"][0]
                    if fault == "incomplete":
                        step["top_logprobs"].pop()
                    if fault == "missing":
                        choice["logprobs"]["content"].pop()
                    if fault == "finish":
                        frames[-2]["choices"][0]["finish_reason"] = "stop"
                    if fault == "role":
                        frames[0]["choices"][0]["delta"]["role"] = "user"
                    if fault == "timeout":
                        raise httpx.ReadTimeout("private-debug")
                    if fault == "error":
                        frames[1] = dict(error="private-error")
                    if fault == "redirect":
                        return httpx.Response(307, headers={"location": "http://invalid.example/private"})
                    if fault == "alias":
                        choice["delta"]["reasoning"] = "private-conflict"
                self.change = corrupt
                report = self.exercise()
                self.assertFalse(report["ok"])
                row = report["cycles"][0]
                self.assertEqual(row["errors"][0]["phase"], "hot")
                self.assertEqual(row["rollback"], "verified")
                self.assertIsNone(self.control.target)

    def test_each_mode_must_execute_candidate(self):
        self.control.miss_sse = True
        report = self.exercise()
        self.assertFalse(report["ok"])
        self.assertEqual(self.control.writes, ["apply", "rollback"])
        self.assertEqual(report["cycles"][0]["errors"][0]["phase"], "hot")

    def test_engine_schedule_counters_advance_each_mode(self):
        self.control = ScheduleControl()
        report = self.exercise([SCHEDULE])
        self.assertTrue(report["ok"], report)
        self.assertEqual((self.control.epoch, self.control.code, self.control.schedule), (2, 0, 0))
        self.control.miss_sse = True
        report = self.exercise([SCHEDULE])
        self.assertFalse(report["ok"], report)
        self.assertEqual(report["cycles"][0]["errors"][0]["phase"], "hot")
        self.assertEqual(report["cycles"][0]["rollback"], "verified")

    def test_ambiguous_write_recovered_by_receipt_without_resubmission(self):
        self.control.lose_ack = {"apply", "rollback"}
        report = self.exercise()
        self.assertTrue(report["ok"], report)
        self.assertEqual(self.control.writes, ["apply", "rollback"])

    def test_lost_rollback_retries_with_identical_guards(self):
        self.control.lost_rollback = {}
        report = self.exercise()
        self.assertTrue(report["ok"], report)
        self.assertEqual(self.control.writes, ["apply", "rollback", "rollback"])
        self.assertEqual(self.control.epoch, 2)

    def test_unrelated_budget_drift_cannot_pass(self):
        original = self.control.status

        def drift(served):
            state = original(served)
            if self.control.active and served:
                state["scheduler"]["max_num_scheduled_tokens"] -= 1
            return state
        with patch.object(self.control, "status", side_effect=drift):
            result = self.exercise([GRAPH])
        self.assertFalse(result["ok"])
        self.assertEqual(result["cycles"][0]["rollback"], "verified")
        self.assertEqual(result["cycles"][0]["errors"][0]["phase"], "hot")

    def test_bad_acknowledgement_undo_is_guarded_by_target(self):
        self.control.bad_ack = True
        self.assertFalse(self.exercise()["ok"])
        self.assertEqual(self.control.writes, ["apply", "rollback"])
        self.assertIsNone(self.control.target)

    def test_rejected_write_or_untrusted_fields_do_not_trigger_rollback(self):
        for extra in (dict(path="private-filename"), dict(request_id="private-id")):
            self.assertFalse(self.exercise([dict(OUTSIDE, **extra)])["ok"])
        self.assertEqual(self.control.writes, [])
        self.control.reject = True
        self.assertFalse(self.exercise()["ok"])
        self.assertEqual(self.control.writes, ["apply"])

    def test_restored_drift_is_a_failed_cycle(self):
        def change(i, frames):
            if i == 7:
                frames[0]["choices"][0]["message"]["content"] = "private-after"
        self.change = change
        self.args.rounds = 2
        report = self.exercise()
        self.assertFalse(report["ok"])
        self.assertEqual(report["cycles"][0]["errors"][0]["phase"], "restored")
        self.assertEqual(report["completed_cycles"], 0)
        self.assertEqual(self.control.writes, ["apply", "rollback"])

    def test_cli_writes_only_one_independent_file(self):
        self.args.specs.write_text(json.dumps([HOST]))
        argv = ["--url", self.args.url, "--model", MODEL, "--token-file", str(self.args.token_file),
                "--prompts", str(self.args.prompts), "--output", str(self.args.output), "--specs", str(self.args.specs)]
        client = httpx.AsyncClient

        def setup(**kwargs):
            self.assertFalse(kwargs["trust_env"] or kwargs["follow_redirects"])
            return client(**dict(kwargs, transport=httpx.MockTransport(self.serve)))

        with (patch.object(chat, "_Client", return_value=self.control),
              patch.object(chat.httpx, "AsyncClient", side_effect=setup), redirect_stdout(StringIO()) as output):
            self.assertEqual(chat.main(argv), 0)
        report = self.args.output.read_text()
        self.assertTrue(json.loads(report)["ok"])
        self.assertEqual(json.loads(report)["tokens"], 12)
        self.assertNotIn("private-", report + output.getvalue())
        self.assertFalse((self.args.output.parent / "cycles.jsonl").exists())

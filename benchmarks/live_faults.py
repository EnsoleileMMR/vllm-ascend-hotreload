"""Exercise a dedicated live vLLM instance over real loopback HTTP.

    python -m benchmarks.live_faults --url http://127.0.0.1:22149 \
        --token-file FILE --model qwen4 --output result.json --test-faults

The optional rank rejection needs TP >= 2 and RSI_LIVE_TESTING=1 at launch.
Use a fresh report path. A failed or incomplete trial never counts as a pass.
"""

import argparse
import asyncio
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import time
import uuid

import httpx

from vllm_ascend_hotreload.live_cli import _Client
from . import live_cycle, live_load, live_metrics


SPEC = {"kind": "python", "site": "model.forward", "variant": "observe"}
FENCE_TIMEOUT_S = 5.0


class Failed(Exception):
    """Only local messages and numeric HTTP statuses may be reported."""


def check(condition, reason):
    if not condition:
        raise Failed(reason)


def expect_http(path, expected, actual):
    check(actual == expected, f"{path} expected HTTP {expected}, got HTTP {actual}")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def guards(state):
    return {"instance": state["instance"], "expected_epoch": state["epoch"], "request_id": uuid.uuid4().hex}


def check_receipt(body, reply, code):
    check(reply.get("code") == code and reply.get("request_id") == body["request_id"]
          and reply.get("instance") == body["instance"]
          and reply.get("expected_epoch") == body["expected_epoch"]
          and reply.get("epoch") == body["expected_epoch"] + 1, "mismatched write receipt")
    if code == "ROLLED_BACK":
        check(reply.get("target_request_id") == body["target_request_id"], "wrong rollback target")
    else:
        check(all(reply["plan"][k] == body[k] for k in SPEC), "receipt refers to another candidate")


class Trial:
    def __init__(self, args, report, save):
        self.args, self.report, self.save = args, report, save
        self.client = _Client(args)
        self.initial = None
        self.submitted = {}
        self.started = time.monotonic()

    def record(self, name, **fields):
        self.report["events"].append(dict(event=name, at_s=round(time.monotonic() - self.started, 4), **fields))
        self.save()

    def auth_and_admission(self, path, headers, expected):
        # BUSY is visible as soon as the transaction owns the lock. Gate
        # closure can follow later, after the workers have checked the plan.
        probing = path == "/health" and expected == 503
        budget = min(self.client.timeout, FENCE_TIMEOUT_S) if probing else self.client.timeout
        deadline = time.monotonic() + budget
        early_ok = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                actual = "HTTP 200" if early_ok else "no response"
                raise Failed(f"{path} expected HTTP {expected}, got {actual} until deadline")
            conn = HTTPConnection(self.client.host, self.client.port, timeout=remaining)
            try:
                conn.request("GET", path, headers=headers)
                with conn.getresponse() as response:
                    status = response.status
                    if not probing or status != 200:
                        expect_http(path, expected, status)
                        if probing:
                            check(response.getheader("Retry-After") == "1", "missing admission fence")
                        observed = time.monotonic()
                        check(observed <= deadline, f"{path} expected HTTP {expected}, got HTTP {status} after deadline")
                        return observed, early_ok
            except TimeoutError as exc:
                if not probing:
                    raise
                # A final GET can exhaust a fraction of a millisecond left
                # after earlier responses. Retain the last observed status,
                # without claiming the fence was seen or extending the budget.
                actual = "HTTP 200" if early_ok else "no response"
                raise Failed(f"{path} expected HTTP {expected}, got {actual} before socket timeout") from exc
            finally:
                conn.close()
            early_ok += 1
            time.sleep(min(0.02, max(0, deadline - time.monotonic())))

    def wait(self, action, payload=None):
        deadline = time.monotonic() + self.client.timeout
        while True:
            status, reply = self.client.call(action, payload)
            if status != 409 or reply.get("code") != "BUSY":
                expect_http(action, 200, status)
                return reply
            check(time.monotonic() < deadline, "engine remained busy")
            time.sleep(0.1)

    def status(self):
        state = self.wait("status")
        workers = state["workers"]
        check(state["code"] == "READY" and workers and all(
            type(w["rank"]) is int and w["rank"] == i and w["epoch"] == state["code_epoch"]
            and w["stage"] == "clean" and w["graph"]["ready"]
            and w["resources"]["weights"]["count"] and w["resources"]["kv"]["count"]
            for i, w in enumerate(workers)), "incomplete or dirty participant set")
        scheduler = state["scheduler"]
        check(scheduler["ok"] and not scheduler["drained"] and not scheduler["metrics"]["limit_violations"]
              and not scheduler["metrics"]["observation_errors"], "scheduler is not healthy")
        if self.initial is not None:
            live_cycle.same_owner(self.initial, state)
            for field in ("max_num_active_reqs", "max_num_scheduled_tokens", "epoch", "depth"):
                check(scheduler[field] == self.initial["scheduler"][field], "non-target scheduler changed")
        return state

    def clean(self, delta=0):
        s = self.status()
        check(s["rollback_target"] is None and not any(w["active"] for w in s["workers"]),
              "an active change is present")
        if self.initial is not None:
            for key in ("epoch", "code_epoch"):
                check(s[key] == self.initial[key] + delta, "unexpected revision")
            if not delta:
                check(all(a["graph"]["rebuilds"] == b["graph"]["rebuilds"]
                          for a, b in zip(s["workers"], self.initial["workers"])),
                      "rejected update changed graph")
        return s

    def reject(self, name, action, body, reason):
        if action == "apply":
            self.submitted.setdefault(body["request_id"], body)
        status, reply = self.client.call(action, body)
        expect_http(action, 409, status)
        check(reply.get("code") == "REJECTED" and reason in reply.get("reason", ""),
              "missing or unexpected rejection")
        self.record(name, http=status, request_id=body["request_id"])
        return reply

    def exercise_rank(self):
        check(len(self.initial["workers"]) >= 2, "partial rank refusal needs TP >= 2")
        # This plan is never installed. Each worker only advertises zero_test
        # in the isolated testing profile. The coordinator checks its own flag.
        status, preview = self.client.call("plan", {**SPEC, "variant": "zero_test"})
        expect_http("plan", 200, status)
        check(preview["plan"]["variant"] == "zero_test", "testing disabled on server")
        body = {**guards(self.initial), **SPEC, "reject_rank": 1}
        result = self.reject("install_rejected", "apply", body, "injected rank rejection")
        timings = result["timings"]
        check("rank 1 " in result["reason"] and {"prepare", "install", "abort"} <= timings.keys()
              and "commit" not in timings and "rebuild" not in timings, "rank fault hit the wrong stage")
        before, restored = result["before"], result["restored"]
        check(len(before["logits"]) == len(self.initial["workers"])
              and all(before[k] and before[k] == restored[k] for k in ("output", "logits")),
              "unverified rank recovery")
        self.clean()
        self.record("partial_install_restored", rank=1, output=before["output"], logits=before["logits"])

    def disconnect(self, body):
        """Close only after BUSY confirms the request made it to the server."""
        conn = HTTPConnection(self.client.host, self.client.port, timeout=self.client.timeout)
        try:
            conn.request("POST", "/v1/rsi/apply", json.dumps(body).encode(),
                         {"Content-Type": "application/json", "Authorization": "Bearer " + self.client.secret})
            deadline = time.monotonic() + min(self.client.timeout, 5)
            while True:
                status, data = self.client.call("receipt", {"request_id": body["request_id"]})
                if status == 409 and data.get("code") == "BUSY":
                    break
                check(status == 404 and data.get("code") == "UNKNOWN_REQUEST" and time.monotonic() < deadline,
                      f"receipt expected HTTP 409 BUSY, got HTTP {status}")
                time.sleep(0.01)
        finally:
            conn.close()
        closed = time.monotonic()
        # A concurrent, distinct write. Even if it runs late, this random
        # rollback target cannot undo the in-flight update.
        conflict = {**guards(self.initial), "target_request_id": uuid.uuid4().hex}
        status, reply = self.client.call("rollback", conflict)
        expect_http("concurrent rollback", 409, status)
        check(reply.get("code") == "BUSY", "concurrent write was not fenced")
        fenced, early_ok = self.auth_and_admission("/health", {}, 503)
        return closed, fenced, early_ok

    async def stream(self, body=None):
        """Keep reading SSE while a separate connection starts the mutation."""
        model, count = self.args.model, self.args.tokens
        prompt = [101, 103, 109, 117, 131, 146, 158, 167, 188, 190, 212]
        payload = dict(model=model, prompt=prompt, seed=1729, temperature=0, n=1, ignore_eos=True,
                       add_special_tokens=False, max_tokens=count, stream=True, logprobs=3,
                       return_tokens_as_token_ids=True, return_token_ids=True, stream_options={"include_usage": True})
        host = "[::1]" if self.client.host == "::1" else self.client.host
        url = f"http://{host}:{self.client.port}/v1/completions"
        choice = dict(index=0, tokens=[], logprobs=[], top_logprobs=[], finish_reason=None,
                      ttft_ms=None, tpot_ms=None, chunks=[])
        start = time.monotonic()
        usage = disconnect = last = None
        done = False
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=self.client.timeout) as client:
                async with client.stream("POST", url, json=payload) as response:
                    expect_http("/v1/completions", 200, response.status_code)
                    async for event in live_load._events(response):
                        check(not done, "SSE data after DONE")
                        if event == "[DONE]":
                            done = True
                            continue
                        now = time.monotonic()
                        n = len(choice["tokens"])
                        new = live_load._each_choice(json.loads(event), ([choice], [prompt], payload),
                                                     (now - start) * 1000)
                        if new is not None:
                            usage = new
                        if len(choice["tokens"]) > n:
                            last = now
                            if body is not None and disconnect is None:
                                disconnect = asyncio.create_task(asyncio.to_thread(self.disconnect, body))
        finally:
            if disconnect is not None:
                closed, fenced, early_ok = await disconnect
        check(done and usage and usage["completion_tokens"] == count and usage["prompt_tokens"] == len(prompt),
              "truncated stream or wrong usage")
        live_metrics.validate_choice(choice, count, 3)
        if body is not None:
            check(disconnect is not None and last > fenced, "no token observed after the admission fence")
            self.overlap = last - closed
            self.record("sse_overlap", tokens=count, overlap_s=self.overlap, concurrent_http=409,
                        new_request_http=503, early_health_200=early_ok, post_fence_s=last - fenced)
        return digest([choice["tokens"], choice["logprobs"], choice["top_logprobs"]])

    def probe(self, phase, body=None):
        self.report["phase"] = phase
        result = asyncio.run(asyncio.wait_for(self.stream(body), timeout=self.client.timeout))
        if phase == "baseline":
            self.reference = result
        check(result == self.reference, "SSE tokens or probabilities changed")
        self.record(phase, output=result, tokens=self.args.tokens)

    def undo(self, current, applied):
        body = {**guards(current), "target_request_id": applied["request_id"]}
        status, receipt = self.client.call("rollback", body)
        expect_http("rollback", 200, status)
        check_receipt(body, receipt, "ROLLED_BACK")
        restored = self.clean(2)
        live_cycle.check_restored(self.initial, applied, restored)
        self.record("restored", epoch=restored["epoch"], request_id=body["request_id"])

    def recover(self):
        """Never infer ownership from an epoch, a timeout or a bare request ID."""
        if not self.submitted:
            return "no_writes"
        current = self.status()
        rid = current["rollback_target"]
        if rid is None:
            return "no_active_change"
        if rid not in self.submitted:
            return "foreign_change_untouched"
        applied = self.wait("receipt", {"request_id": rid})
        check_receipt(self.submitted[rid], applied, "COMMITTED")
        check(applied["epoch"] == current["epoch"] and applied["instance"] == current["instance"],
              "unconfirmed active owner")
        self.undo(current, applied)
        return "own_change_reverted"

    def run(self):
        self.report["phase"] = "preflight"
        self.initial = start = self.clean()
        self.record("start", instance=start["instance"], epoch=start["epoch"], ranks=len(start["workers"]),
                    resources=digest([w["resources"] for w in start["workers"]]))
        self.report["phase"] = "authentication"
        self.auth_and_admission("/v1/rsi/status", {}, 401)
        self.auth_and_admission("/v1/rsi/status", {"Authorization": "Bearer invalid"}, 401)
        self.record("unauthorized", missing_http=401, invalid_http=401)
        status, preview = self.client.call("plan", SPEC)
        expect_http("plan", 200, status)
        check(all(preview["plan"][k] == v for k, v in SPEC.items()), "unsupported trial site")
        self.probe("baseline")
        self.report["phase"] = "precondition_rejections"
        self.reject("wrong_instance", "apply", {**guards(start), **SPEC, "instance": uuid.uuid4().hex},
                    "stale version or instance")
        self.reject("unknown_site", "apply", {**guards(start), **SPEC, "site": "model.unregistered_probe.forward"},
                    "unsupported call target")
        self.clean()
        if self.args.test_faults:
            self.report["phase"] = "partial_install"
            self.exercise_rank()
            self.probe("after_partial_install")
        body = {**guards(start), **SPEC}
        rid = body["request_id"]
        self.submitted[rid] = body
        self.record("trial", request_id=rid)
        self.probe("in_flight", body)
        self.report["phase"] = "receipt"
        applied = self.wait("receipt", {"request_id": rid})
        check_receipt(body, applied, "COMMITTED")
        check(applied["timings"]["drain"] + 0.1 >= self.overlap, "drain ended before the in-flight stream")
        self.record("disconnected_commit", request_id=rid, epoch=applied["epoch"], drain_s=applied["timings"]["drain"])
        self.report["phase"] = "deduplication"
        status, again = self.client.call("apply", body)
        expect_http("duplicate apply", 200, status)
        check(again == {**applied, "replayed": True}, "duplicate write did not replay")
        self.record("idempotent_replay", request_id=rid)
        self.reject("id_conflict", "apply", {**body, "variant": "clone"}, "request ID conflict")
        self.reject("stale_revision", "apply", {**guards(start), **SPEC}, "stale version or instance")
        self.reject("wrong_rollback", "rollback", {**guards(applied), "target_request_id": uuid.uuid4().hex},
                    "not the latest update")
        self.probe("active")
        self.report["phase"] = "active_state"
        current = self.status()
        live_cycle.check_active(start, applied, current, SPEC)
        check(current["rejected_requests"] > start["rejected_requests"], "no rejected traffic recorded")
        self.report["phase"] = "rollback"
        self.undo(current, applied)
        self.probe("after_rollback")
        self.clean(2)
        self.report.update(ok=True, phase="complete", cleanup="restored")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-faults", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args(argv)
    report = dict(schema=1, ok=False, inject=args.test_faults, phase="init", events=[], cleanup="not_started")
    try:
        with args.output.open("x", encoding="utf-8") as output:
            def save():
                output.seek(0)
                json.dump(report, output, allow_nan=False)
                output.truncate()
                output.flush()
                os.fsync(output.fileno())

            trial = None
            try:
                check(2 <= args.tokens <= 4096, "invalid stream length")
                trial = Trial(args, report, save)
                trial.run()
            except (Exception, KeyboardInterrupt) as exc:
                report["error"] = str(exc) if isinstance(exc, Failed) else type(exc).__name__
                if trial:
                    try:
                        report["cleanup"] = trial.recover()
                    except Exception as recovery:
                        report.update(cleanup="unconfirmed", cleanup_error=type(recovery).__name__)
            save()
    except OSError:
        report.update(ok=False, error="cannot create or persist a fresh report")
    print(json.dumps({k: v for k, v in report.items() if k != "events"}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Check chat completions across A/A, a live candidate and its rollback.

    python -m benchmarks.live_chat --url http://127.0.0.1:8000 --model MODEL \
        --token-file TOKEN --specs specs.json --output chat.json --tokens 12

Use a dedicated instance. --prompts accepts a UTF-8 JSON list of strings. Each mode
has its own exact reference per prompt. Only counts, timings and response digests
are published. The management token never goes to the chat endpoint.
"""

import argparse
import asyncio
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import httpx

from vllm_ascend_hotreload.live_cli import _Client, _address, _spec
from vllm_ascend_hotreload.live.schedule_control import SITE as SCHEDULE
from .live_cycle import check_active, check_restored, same_owner
from .live_faults import guards
from .live_load import _events, _token


PROMPTS = ["Explain a cache in a sentence.", "7 加 5 等于几？"]
TOP = 5


class Failed(Exception):
    """Only static diagnostics may be published."""


def check(condition, message):
    if not condition:
        raise Failed(message)


def _reason(error):
    if isinstance(error, Failed):
        return str(error)
    if isinstance(error, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(error, httpx.HTTPError):
        return "HTTP transport failed"
    return "invalid or incomplete evidence"


def _canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _parse(text):
    def unique(pairs):
        data = dict(pairs)
        check(len(data) == len(pairs), "duplicate JSON field")
        return data

    return json.loads(text, object_pairs_hook=unique)


def _score(item):
    try:
        token = _token(item["token"])
    except (ValueError, KeyError):
        raise Failed("missing token ID") from None
    lp, raw = item["logprob"], item.get("bytes")
    check(type(lp) in (float, int) and math.isfinite(lp) and -9999 < lp <= 0, "invalid logprob")
    check(raw is None or (isinstance(raw, list) and all(type(b) is int and 0 <= b <= 255 for b in raw)),
          "invalid token bytes")
    return token, lp, raw


def _position(item):
    selected = _score(item)
    candidates = item["top_logprobs"]
    check(isinstance(candidates, list) and len(candidates) == TOP, "missing top-5")
    top = [_score(entry) for entry in candidates]
    lookup = {token: lp for token, lp, _ in top}
    # vLLM can return decoded bytes for the sample and placeholder bytes for top-k.
    check(len(lookup) == TOP and lookup.get(selected[0]) == selected[1], "inconsistent sampled token or top-5")
    return selected, top


class Answer:
    def __init__(self, model, stream, tokens):
        self.model, self.stream, self.tokens = model, stream, tokens
        self.visible, self.reasoning, self.scores = [], [], []
        self.role = self.finished = False
        self.usage = self.ttft = None

    def frame(self, frame, elapsed):
        check("error" not in frame and frame["model"] == self.model, "server error or wrong model")
        choices, usage = frame["choices"], frame.get("usage")
        check(isinstance(choices, list) and self.usage is None, "unexpected frame after usage")
        if choices:
            check(len(choices) == 1 and not self.finished, "extra choice or data after finish")
            choice = choices[0]
            check(type(choice["index"]) is int and choice["index"] == 0, "wrong choice index")
            msg = choice["delta" if self.stream else "message"]
            if msg.get("role") is not None:
                check(not self.role and msg["role"] == "assistant", "wrong or repeated assistant role")
                self.role = True
            check(self.role and not any(msg.get(k) for k in ("tool_calls", "function_call", "refusal", "audio")),
                  "expected a text response")
            parts = [msg[k] for k in ("reasoning", "reasoning_content") if msg.get(k) is not None]
            content = msg.get("content")
            check((content is None or isinstance(content, str)) and all(isinstance(p, str) for p in parts)
                  and len(set(parts)) <= 1, "invalid or conflicting message fields")
            self.visible.append(content or "")
            self.reasoning.append(parts[0] if parts else "")
            lp = choice.get("logprobs")
            entries = [] if lp is None else lp["content"]
            check(isinstance(entries, list), "invalid token scores")
            positions = [_position(item) for item in entries]
            ids = choice.get("token_ids")
            if ids is not None:
                check(_canonical(ids) == _canonical([p[0][0] for p in positions]), "token IDs disagree")
            if positions and self.stream and self.ttft is None:
                self.ttft = elapsed
            self.scores.extend(positions)
            check(len(self.scores) <= self.tokens, "too many token scores")
            finish = choice.get("finish_reason")
            check(finish in (None, "length") and choice.get("stop_reason") is None, "unexpected finish reason")
            self.finished = finish == "length"
        else:
            check(self.stream and self.finished and usage is not None, "unexpected empty choice list")
        if usage is not None:
            prompt, generated = usage["prompt_tokens"], usage["completion_tokens"]
            total = usage.get("total_tokens", prompt + generated)
            check(self.finished and type(prompt) is int and prompt > 0 and type(generated) is int
                  and generated == self.tokens and type(total) is int and total == prompt + generated,
                  "inconsistent token usage")
            self.usage = prompt

    def result(self, elapsed):
        check(self.finished and self.usage is not None and len(self.scores) == self.tokens,
              "missing finish, usage or token scores")
        text, reasoning = "".join(self.visible), "".join(self.reasoning)
        check(text or reasoning, "empty chat answer")
        canonical = _canonical(dict(visible=text, reasoning=reasoning, scores=self.scores, prompt_tokens=self.usage))
        return canonical, dict(sha256=sha256(canonical).hexdigest(), prompt_tokens=self.usage,
                               completion_tokens=self.tokens, visible_bytes=len(text.encode()),
                               reasoning_bytes=len(reasoning.encode()), latency_ms=elapsed, ttft_ms=self.ttft)


async def _request(http, model, prompt, stream, tokens):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=tokens,
                   n=1, stream=stream, logprobs=True, top_logprobs=TOP, ignore_eos=True,
                   return_tokens_as_token_ids=True)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    answer = Answer(model, stream, tokens)
    start = time.perf_counter()
    async with http.stream("POST", "/v1/chat/completions", json=payload) as response:
        check(response.status_code == 200, "chat HTTP failure")
        if stream:
            check(response.headers.get("content-type", "").split(";")[0].strip() == "text/event-stream",
                  "expected event stream")
            done = False
            async for event in _events(response):
                elapsed = (time.perf_counter() - start) * 1000
                check(not done, "SSE data after DONE")
                if event == "[DONE]":
                    done = True
                else:
                    answer.frame(_parse(event), elapsed)
            check(done, "missing SSE DONE")
        else:
            answer.frame(_parse(await response.aread()), None)
    return answer.result((time.perf_counter() - start) * 1000)


def _validate(spec):
    # Use the management client's installed-site allowlist. Never merge arbitrary
    # manifest fields into a write containing transaction guards.
    check(isinstance(spec, dict) and spec["kind"] in ("scheduler", "python", "native", "triton"), "bad candidate")
    opts = argparse.Namespace(kind=spec["kind"], site=spec.get("site"), variant=spec.get("variant"),
                              **spec.get("limits", {}))
    validated = _spec(opts)
    check(_canonical(spec) == _canonical(validated)
          and all(type(n) is int for n in spec.get("limits", {}).values()), "invalid candidate fields")
    return validated


def _revisions(before, state, spec, changes):
    """Only the owner of this candidate should advance its local version."""
    site = spec.get("site", "")
    budget = spec["kind"] == "scheduler" and "kv_allocatable_blocks" not in spec["limits"]
    worker = spec["kind"] != "scheduler" and site != SCHEDULE and not site.startswith("api.")
    old, current = before["scheduler"], state["scheduler"]
    check(state["code_epoch"] == before["code_epoch"] + changes * worker
          and current["epoch"] == old["epoch"] + changes * budget
          and current.get("schedule_generation", 0) == old.get("schedule_generation", 0) + changes * (site == SCHEDULE),
          "unexpected owner revision")
    if changes != 1 or site != SCHEDULE:
        check(current.get("schedule_patch") is None, "unexpected scheduler binding")
    changeset = spec["limits"] if changes == 1 and budget else {}
    for key in ("max_num_active_reqs", "max_num_scheduled_tokens", "long_prefill_token_threshold"):
        check(current.get(key) == changeset.get(key, old.get(key)), "unexpected scheduler budget change")


def _duration(receipt):
    value = receipt["elapsed_s"]
    check(type(value) in (int, float) and math.isfinite(value) and value >= 0, "missing transaction duration")
    return value


class Trial:
    def __init__(self, args, prompts, http):
        self.args, self.prompts, self.http = args, prompts, http
        self.client = _Client(args)
        self.initial = None

    def _get(self, action="status", params=None):
        deadline = time.monotonic() + self.args.timeout
        while True:
            status, reply = self.client.call(action, params)
            if status != 409 or reply.get("code") != "BUSY":
                check(status == 200, "management read failed")
                return reply
            check(time.monotonic() < deadline, "management timeout")
            time.sleep(0.1)

    def status(self):
        state = self._get()
        check(state["code"] == "READY" and state["workers"] and all(
            type(w["rank"]) is int and w["rank"] == i and w["ok"] is True and w["epoch"] == state["code_epoch"]
            for i, w in enumerate(state["workers"])), "unhealthy participant set")
        sched = state["scheduler"]
        check(sched["ok"] is True and not sched["metrics"]["limit_violations"]
              and not sched["metrics"]["observation_errors"], "unhealthy scheduler")
        if self.initial is None:
            self.initial = state
        same_owner(self.initial, state)
        return state

    def write(self, action, body):
        undo = action == "rollback"
        try:
            status, reply = self.client.call(action, body)
        except Exception:
            # A disconnected caller cannot infer whether the server committed.
            try:
                reply = self._get("receipt", {"request_id": body["request_id"]})
                status = 200
            except Exception:
                if not undo:
                    raise
                # A lost rollback may never have reached the server. Retry the
                # identical idempotent request once, preserving every guard.
                status, reply = self.client.call(action, body)
        check(status == 200 and reply["code"] == ("ROLLED_BACK" if undo else "COMMITTED")
              and reply["instance"] == body["instance"] and reply["request_id"] == body["request_id"]
              and reply["expected_epoch"] == body["expected_epoch"] and reply["epoch"] == body["expected_epoch"] + 1
              and (not undo or reply["target_request_id"] == body["target_request_id"]), "unconfirmed management write")
        return reply

    def active(self, before, applied, spec):
        serving = self.status()
        check_active(before, applied, serving, spec)
        _revisions(before, serving, spec, 1)
        if spec["kind"] == "scheduler" and "kv_allocatable_blocks" not in spec["limits"]:
            last = applied["after"]["metrics"]
            current = serving["scheduler"]["metrics"]
            check(all(current[k] > last[k] for k in ("steps", "total_scheduled_tokens")), "no new scheduler work")
            applied["after"] = {"metrics": current}
        # Next mode must advance counters again, independently of the first.
        applied.update({k: serving[k] for k in ("workers", "host", "quota", "scheduler") if k in serving})

    def restored(self, before, applied, spec):
        state = self.status()
        check_restored(before, applied, state)
        _revisions(before, state, spec, 2)

    async def phase(self, name, reference=None, verify=None):
        self.stage = name
        self.row["phases"][name] = samples = []
        answers = {}
        for stream in (False, True):
            for index, prompt in enumerate(self.prompts):
                sample = dict(stream=stream, index=index, ok=False)
                samples.append(sample)
                result, metrics = await asyncio.wait_for(
                    _request(self.http, self.args.model, prompt, stream, self.args.tokens), self.args.timeout)
                sample.update(metrics)
                key = stream, index
                answers[key] = result
                check(reference is None or result == reference[key], "chat output drift")
                sample["ok"] = True
            if verify:
                verify()
        return answers

    def fail(self, error):
        self.row["errors"].append(dict(phase=self.stage, reason=_reason(error)))

    async def cycle(self, index, spec):
        self.stage = "initial"
        start = self.status()
        check(start["rollback_target"] is None and start["epoch"] == self.initial["epoch"] + index * 2
              and not start.get("host") and not any(w["active"] for w in start["workers"])
              and start["scheduler"].get("schedule_patch") is None
              and not (start.get("quota") or {}).get("held_blocks"), "not a clean starting state")
        reference = await self.phase("baseline")
        await self.phase("repeat", reference)
        self.stage = "apply"
        before = self.status()
        check(before["epoch"] == start["epoch"] and before["rollback_target"] is None, "changed during baseline")
        _revisions(start, before, spec, 0)
        body = {**guards(before), **spec}
        applied = None
        self.row["rollback"] = "unconfirmed"
        try:
            applied = self.write("apply", body)
            self.row["apply_s"] = _duration(applied)
            plan = applied["plan"]
            check(plan["kind"] == spec["kind"] and (spec["kind"] == "scheduler" or
                  all(plan[k] == v for k, v in spec.items())), "wrong candidate")
            counters = applied.copy()
            await self.phase("hot", reference, lambda: self.active(before, counters, spec))
            self.row["execution_verified"] = True
        except Exception as error:
            self.fail(error)
        finally:
            self.stage = "rollback"
            # Even an invalid acknowledgement can follow a real commit. Only undo
            # this request on this instance, guarded by its exact expected revision.
            owned = applied is not None
            if not owned:
                current = self._get()
                check(current["instance"] == before["instance"], "instance changed during apply")
                owned = current["rollback_target"] == body["request_id"] and current["epoch"] == before["epoch"] + 1
                if current["rollback_target"] is None and current["epoch"] == before["epoch"]:
                    self.row["rollback"] = "no_change_observed"
            if owned:
                guard = guards(dict(instance=before["instance"], epoch=before["epoch"] + 1))
                undo = self.write("rollback", dict(guard, target_request_id=body["request_id"]))
                self.row["rollback"] = "acknowledged"
                self.row["rollback_s"] = _duration(undo)
                if applied is not None:
                    self.restored(before, applied, spec)
                    self.row["rollback"] = "verified"
                await self.phase("restored", reference)
                if applied is not None:
                    self.restored(before, applied, spec)


async def run(args, *, transport=None):
    report = dict(ok=False, cycles=[], completed_cycles=0, completed_requests=0, checked_tokens=0)
    try:
        host, port = _address(args.url)
        base = f"http://{'[::1]' if host == '::1' else host}:{port}"
        prompts = PROMPTS if args.prompts is None else _parse(args.prompts.read_bytes())
        specs = _parse(args.specs.read_bytes())
        check(isinstance(prompts, list) and prompts and all(isinstance(p, str) and p.strip() for p in prompts),
              "expected nonempty text prompts")
        check(isinstance(specs, list) and specs, "expected nonempty candidate list")
        specs = [_validate(spec) for spec in specs]
        rounds = len(specs) if args.rounds is None else args.rounds
        check(rounds >= len(specs) and args.tokens > 0 and args.model.strip(), "invalid workload")
        report.update(rounds=rounds, prompt_count=len(prompts), tokens=args.tokens, top_logprobs=TOP,
                      expected_requests=rounds * len(prompts) * 8,
                      model_sha256=sha256(args.model.encode()).hexdigest(),
                      prompts_sha256=sha256(_canonical(prompts)).hexdigest())
        async with httpx.AsyncClient(base_url=base, timeout=args.timeout, trust_env=False, follow_redirects=False,
                                     transport=transport) as http:
            trial = Trial(args, prompts, http)
            for index in range(rounds):
                spec = specs[index % len(specs)]
                trial.row = row = dict(index=index, spec=spec, phases={}, errors=[], rollback="not_attempted")
                report["cycles"].append(row)
                try:
                    await trial.cycle(index, spec)
                except Exception as error:
                    trial.fail(error)
                report["completed_requests"] += sum(s["ok"] for phase in row["phases"].values() for s in phase)
                report["checked_tokens"] = report["completed_requests"] * args.tokens
                row["ok"] = not row["errors"] and row["rollback"] == "verified" and row.get("execution_verified", False)
                if not row["ok"]:
                    return report
                report["completed_cycles"] += 1
        report["ok"] = report["completed_requests"] == report["expected_requests"]
    except Exception as error:
        report["error"] = _reason(error)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("url", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("token-file", "specs", "output", "prompts"):
        parser.add_argument("--" + name, type=Path, required=name != "prompts")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    try:
        with args.output.open("x", encoding="utf-8") as f:
            report = asyncio.run(run(args))
            json.dump(report, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    except OSError:
        parser.error("cannot write a fresh chat report")
    summary = {k: v for k, v in report.items() if k != "cycles"}
    if report["cycles"] and not report["ok"]:
        summary.update({k: report["cycles"][-1][k] for k in ("index", "rollback", "errors")})
    print(json.dumps(summary))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

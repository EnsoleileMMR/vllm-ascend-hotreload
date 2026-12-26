"""Fail closed on RPC uncertainty. The public ASGI gate stays closed even during local canaries."""
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
import uuid

from .plan import classify
from . import host, quota_control, schedule_control
from .reference import reference


_THRESHOLD = "long_prefill_token_threshold"
_BASIC = ("max_num_active_reqs", "max_num_scheduled_tokens")


class Refused(Exception):
    """A known precondition failure or a reversible candidate failure."""


class Uncertain(Exception):
    """Engine state cannot be proven. Do not resume user traffic."""


def _require(condition, message):
    if not condition:
        raise Refused(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


async def ranks(c, action, data=None):
    reply = await asyncio.wait_for(c.client.collective_rpc(
        "live_reload_action", timeout=180, args=(action, data or {})), timeout=200)
    if any(type(r.get("rank")) is not int or type(r.get("ok")) is not bool for r in reply):
        raise Uncertain("invalid participant identity")
    results = sorted(reply, key=lambda r: r["rank"])
    if [r["rank"] for r in results] != list(range(c.tp)):
        raise Uncertain("incomplete rank set")
    failed = [f'rank {r["rank"]} {r["error"]}' for r in results if not r["ok"]]
    if failed:
        if action in ("prepare", "install", "rebuild", "plan"):
            raise Refused("; ".join(failed))
        raise Uncertain("; ".join(failed))
    return results


async def sched(c, action="status", **options):
    payload = {"action": action, **options}
    result = await asyncio.wait_for(
        c.client.engine_core.call_utility_async("rsi_scheduler", payload), timeout=45)
    if result.get("code") == "QUARANTINED":
        raise Uncertain("scheduler state drifted")
    _require(result["ok"], "scheduler: " + result["code"])
    if action in ("apply", "rollback", "status", "reset_metrics") or action.startswith("schedule_"):
        schedule_control.confirm(c, action, result, options.get("variant"))
        seen = {k: result[k] for k in ("epoch", "depth", "capacity", *_limits(result))}
        previous = c.scheduler_state
        if previous is None:
            if (seen["depth"] != 0 or seen["epoch"] != 0
                    or {k: seen[k] for k in _BASIC} != seen["capacity"]):
                raise Uncertain("scheduler not at startup limits")
        elif action in ("apply", "rollback"):
            if (seen["epoch"] != previous["epoch"]+1 or seen["capacity"] != previous["capacity"]
                    or seen["depth"] != previous["depth"]+(1 if action == "apply" else -1)):
                raise Uncertain("unrecognized scheduler transition")
        elif seen != previous:
            raise Uncertain("unexpected scheduler version or limits")
        c.scheduler_state = seen
    return result


async def pause(c):
    await asyncio.wait_for(c.client.pause_generation(mode="wait", clear_cache=False), 90)
    try:
        state = await sched(c)
    except Refused as exc:
        raise Uncertain("cannot confirm scheduler pause") from exc
    if not state["drained"]:
        raise Uncertain("engine failed to drain")
    return state


async def resume(c):
    await asyncio.wait_for(c.client.resume_generation(), 30)


def _stable(workers):
    for w in workers:
        if w["graph"]["shapes"] != workers[0]["graph"]["shapes"]:
            raise Uncertain("rank graph plans differ")
        if not w["graph"]["ready"] or not w["resources"]["weights"]["count"] or not w["resources"]["kv"]["count"]:
            raise Uncertain("unexpected model, graph or KV state")
    return [(w["resources"], w["graph"]["shapes"]) for w in workers]


def _check(workers, original, *, epoch, stage, digest):
    if _stable(workers) != original:
        raise Uncertain("process, weight storage, process group, KV storage or graph plan drift")
    for w in workers:
        version = w["active"]
        key = version["digest"] if version else "base"
        if w["epoch"] != epoch or w["stage"] != stage or key != digest:
            raise Uncertain("inconsistent participants")
        if version and version["stats"].get("errors") and stage == "clean":
            raise Uncertain("committed target no longer supports this output")
        if version and not version["stats"]["current"]:
            raise Uncertain("binding drift")


def _healthy(c, workers):
    host.status(c)
    if c.baseline is None:
        c.baseline = _stable(workers)
    _check(workers, c.baseline, epoch=c.code_epoch, stage="clean", digest=c.active_digest)


def _answer(result, count):
    if result is None or not result.finished or len(result.outputs[0].token_ids) != count:
        raise Uncertain("incomplete internal probe")
    out = result.outputs[0]
    return [list(out.token_ids), [sorted((k, v.logprob, v.rank) for k, v in group.items())
                                 for group in out.logprobs]]


async def _batch(c, prompts, count):
    """Queue an entire wave under KEEP, then release it together.

    Concurrent generate calls alone race against the scheduler: a nominal
    batch of eight can prefill as 1+7, causing a different MoE reduction.
    """
    from vllm import SamplingParams
    def params():
        return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, logprobs=3)
    if not hasattr(c.client, "add_request"):
        # Minimal adapters with only generate may verify serial requests.
        answers = []
        for prompt in prompts:
            result = None
            async for item in c.client.generate({"prompt_token_ids": prompt}, params(),
                                                 "rsi-" + uuid.uuid4().hex):
                result = item
            answers.append(_answer(result, count))
        return answers
    await c.client.pause_generation(mode="keep", clear_cache=False)
    queues = []
    try:
        for prompt in prompts:
            queues.append(await c.client.add_request("rsi-" + uuid.uuid4().hex,
                                                      {"prompt_token_ids": prompt}, params()))
        # Ordered EngineCore utility after all ADDs and before resuming step().
        try:
            await sched(c)
        except Refused as exc:
            raise Uncertain("cannot confirm probe wave admission") from exc
        await resume(c)
        answers = []
        for queue in queues:
            while True:
                item = await queue.get()
                if item.finished:
                    answers.append(_answer(item, count))
                    break
        return answers
    except BaseException:
        await asyncio.wait_for(asyncio.gather(
            *(c.client.abort(q.request_id, internal=True) for q in queues),
            return_exceptions=True), timeout=15)
        raise
    finally:
        for q in queues:
            q.close()


async def verify(c, shapes, *, long_prefill=False):
    await ranks(c, "probe")
    await resume(c)
    answers = []
    for n in sorted(set(shapes) | {1}):
        # Single-sequence Eager also needs to exercise a larger prefill.
        # A tiny prompt + decode alone can miss the large-row kernel path.
        base = [101, 103, 109, 117, 131, 146, 158, 167, 188, 190, 212]
        if n == 1:
            length = min(64, c.client.vllm_config.model_config.max_model_len - 3)
            if length < 1:
                raise Uncertain("context too short for probe")
            base = (base * 6)[:length - 1]
        prompts = [base + [195 + i] for i in range(n)]
        answers.append(await asyncio.wait_for(_batch(c, prompts, 3), timeout=180))
    if long_prefill:
        rng = random.Random(1729)
        size = min(1377, c.client.vllm_config.model_config.max_model_len-6)
        prompts = [[rng.randrange(101, 20000) for _ in range(n)] for n in (size, 61)]
        answers.append(await asyncio.wait_for(_batch(c, prompts, 6), timeout=180))
    await pause(c)
    seen = await ranks(c, "scores")
    for w in seen:
        if not w["scores"] or "nonfinite" in w["scores"]:
            raise Refused("empty or nonfinite logits")
        missing = [n for n in shapes if not w["graph"]["replays"].get(str(n))]
        _require(not missing, f"rank {w['rank']} did not replay shapes {missing}")
    return {"output": _digest(answers), "logits": [_digest(w["scores"]) for w in seen],
            "waves": [_digest(a) for a in answers], "steps": [w["scores"] for w in seen],
            "replay": [w["graph"]["replays"] for w in seen]}


def _graph_scope(c, workers):
    if workers[0]["graph"].get("kind") == "segmented":
        _require(c.testing and os.getenv("RSI_LIVE_EXPERIMENTAL_SEGMENTS") == "1",
                 "segmented graphs disabled after restoration drift")


def _golden(c, before, undo, out):
    if c.golden is None:
        c.golden = before
    if not _same(c.golden, before):
        if not undo:
            raise Uncertain("previously verified canary changed before apply")
        out["drift_before_rollback"] = True
    return c.golden


def _same(a, b):
    return all(a[k] == b[k] for k in ("output", "logits"))


async def describe(c, spec):
    if spec.get("site") == schedule_control.SITE:
        return await schedule_control.describe(c, spec)
    if spec.get("site", "").startswith("api."):
        return host.plan(c, spec)
    if spec["kind"] == "scheduler":
        limits = spec.get("limits")
        if type(limits) is dict and quota_control.FIELD in limits:
            return await quota_control.describe(c, spec)
        _require(type(limits) is dict and 1 <= len(limits) <= 2 and
                 (set(limits) <= set(_BASIC) or set(limits) == {_THRESHOLD}),
                 "provide step/admission limits or an independent long prefill threshold")
        s = await sched(c)
        await sched(c, "plan", expected_epoch=s["epoch"], **limits)
        return classify("scheduler", "scheduler.limits", "limits", in_model=False, graphs=False).to_dict()
    plans = await ranks(c, "plan", spec)
    plans = [{k: v for k, v in p.items() if k not in ("rank", "ms", "ok")} for p in plans]
    _require(all(p == plans[0] for p in plans), "different rank capabilities")
    return plans[0]


def _spec(body):
    kind = body.get("kind")
    if kind == "scheduler":
        _require(set(body) == {"kind", "limits"}, "invalid limit change fields")
    else:
        _require(set(body) == {"kind", "site", "variant"}
                 and all(type(v) is str and 0 < len(v) <= 512 for v in body.values()),
                 "expected kind/site/variant")
    return body


async def _change_code(c, spec, undo, reject_rank, out):
    tick = time.perf_counter
    data = dict(tx=uuid.uuid4().hex, spec=spec, undo=undo, epoch=c.code_epoch)
    if reject_rank is not None:
        data["reject_rank"] = reject_rank
    before = await ranks(c, "status")
    _healthy(c, before)
    _graph_scope(c, before)
    old, baseline = c.active_digest, c.baseline
    shapes = before[0]["graph"]["shapes"]
    _require(not shapes or max(shapes) <= min(16, (await sched(c))["max_num_active_reqs"]),
             "cannot verify the configured capture shapes")
    start = tick()
    try:
        base = await verify(c, shapes)
    except Refused as exc:
        raise Uncertain("baseline probe failed") from exc
    out["before"] = base
    expected = _golden(c, base, undo, out)
    out["timings"]["baseline"] = tick()-start

    async def phase(action):
        t = tick()
        try:
            return await ranks(c, action, data)
        finally:
            out["timings"][action] = tick()-t

    try:
        prepared = await phase("prepare")
        digest = prepared[0]["digest"]
        _require(all(p["digest"] == digest and p["plan"] == prepared[0]["plan"]
                     for p in prepared), "candidate identity or plan mismatch")
        out["plan"] = plan = prepared[0]["plan"]
        c.journal.record("prepared", out["request_id"], digest=digest, ranks=c.tp, tx=data["tx"])
        await phase("install")
        data["building"] = True
        built = await phase("rebuild")
        _check(built, baseline, epoch=c.code_epoch, stage="built", digest=digest)
        start = tick()
        got = await verify(c, shapes)
        out["after"] = got
        out["timings"]["verify"] = tick()-start
        _require(_same(expected, got), "canary tokens, probabilities or full logits differ")
        snapshot = await ranks(c, "status")
        _check(snapshot, baseline, epoch=c.code_epoch, stage="built", digest=digest)
        for a, b, w in zip(before, built, snapshot):
            _require(w["graph"]["rebuilds"]-a["graph"]["rebuilds"] == int(plan["recapture"]),
                     "unexpected graph rebuild count")
            if not undo:
                if w.get("rss_limit_kb"):
                    _require(w["memory"]["rss_kb"] < w["rss_limit_kb"], "Worker RSS limit reached")
                stats = w["active"]["stats"]
                _require(not stats.get("errors"), "unsupported output at call site")
                if plan["kind"] == "triton":
                    _require(stats.get("jit") and not stats.get("unidentified_jit_launches"),
                             "cannot identify the running JIT specialization")
                if plan["recapture"]:
                    _require(w["capture_hits"] > 0, "no candidate calls during capture")
                    captures = stats.get("capture_calls")
                    _require(type(captures) is int and len(shapes) <= captures <= stats["calls"],
                             "insufficient on-stream graph recording evidence")
                    if w["graph"].get("kind") == "full":
                        recorded = w.get("recordings") or {}
                        _require(set(recorded) == set(map(str, shapes))
                                 and all(type(v) is int and v > 0 for v in recorded.values())
                                 and sum(recorded.values()) <= min(captures, w["capture_hits"]),
                                 "candidate missed one or more full graph buckets")
                else:
                    _require(stats["calls"] > b["active"]["stats"]["calls"], "candidate not reached")
    except Refused as exc:
        try:
            c.journal.record("abort", out["request_id"], tx=data["tx"], digest=old)
            restored = await phase("abort")
            _check(restored, baseline, epoch=c.code_epoch, stage="clean", digest=old)
            out["restored"] = await verify(c, shapes)
            _healthy(c, await ranks(c, "status"))
        except Refused as failure:
            raise Uncertain("cannot verify recovery") from failure
        if not _same(expected, out["restored"]):
            raise Uncertain("failed restoration check") from exc
        raise
    await _confirm_drain(c)
    c.journal.record("commit", out["request_id"], tx=data["tx"], digest=digest,
                     output=got["output"], logits=got["logits"])
    result = await phase("commit")
    _check(result, baseline, epoch=c.code_epoch+1, stage="clean", digest=digest)
    c.code_epoch += 1
    c.active_digest = digest
    out["workers"] = result


def _limits(state):
    return {k: state[k] for k in (*_BASIC, _THRESHOLD) if k in state}


async def _verify_limits(c, prior, target):
    """Use the same workload across a boundary even when the actual batching changes."""
    waves = []
    capacity = c.client.vllm_config.model_config.max_model_len
    if prior["max_num_active_reqs"] != target["max_num_active_reqs"]:
        n = max(prior["max_num_active_reqs"], target["max_num_active_reqs"])
        _require(n <= 32 and capacity >= 67, "unverified concurrent workload size")
        waves.append([[111 + 9*j + k for k in range(61)] for j in range(n)])
    if prior["max_num_scheduled_tokens"] != target["max_num_scheduled_tokens"]:
        low, high = sorted((prior["max_num_scheduled_tokens"], target["max_num_scheduled_tokens"]))
        length = min(capacity-6, max(low+1, 1377), high)
        _require(low < length <= 8192, "cannot verify a changed chunk boundary")
        rng = random.Random(1729)
        waves.append([[rng.randrange(101, 20000) for _ in range(length)]])
    threshold = prior.get(_THRESHOLD, 0) != target.get(_THRESHOLD, 0)
    if threshold:
        high = max(prior[_THRESHOLD], target[_THRESHOLD])
        length = min(capacity-6, prior["max_num_scheduled_tokens"], 8192, max(high+1, 1377))
        _require(length > high and prior["max_num_active_reqs"] >= 2,
                 "cannot exercise contended prefill")
        rng = random.Random(9847)
        waves.append([[rng.randrange(101, 20000) for _ in range(length)] for _ in range(2)])
    start = await sched(c)
    await sched(c, "reset_metrics", expected_epoch=start["epoch"])
    await resume(c)
    outputs = []
    for wave in waves:
        outputs.append(await asyncio.wait_for(_batch(c, wave, 6), timeout=180))
    state = await pause(c)
    metrics = state["metrics"]
    expected_tokens = sum(len(prompt)+5 for wave in waves for prompt in wave)
    if (metrics["observation_errors"] or metrics["limit_violations"]
            or not metrics["steps"] or metrics["total_scheduled_tokens"] != expected_tokens
            or any(state[k] != start[k] for k in ("depth", "epoch", *prior))):
        raise Uncertain("scheduler evidence invalid")
    if prior["max_num_active_reqs"] != target["max_num_active_reqs"]:
        _require(metrics["peak_active_reqs"] == start["max_num_active_reqs"],
                 "probe did not exercise admission limit")
    if prior["max_num_scheduled_tokens"] != target["max_num_scheduled_tokens"]:
        _require(metrics["peak_scheduled_tokens"] == min(start["max_num_scheduled_tokens"],
                  max(sum(map(len, wave)) for wave in waves)), "probe did not exercise token limit")
    if threshold:
        cap = start[_THRESHOLD]
        _require(metrics["peak_contended_prefill_tokens"] == (cap or length)
                 and not metrics["prefill_limit_violations"] and (not cap or metrics["prefill_limit_hits"]),
                 "contended prefill threshold not observed")
    # A different batch layout makes a single hash over all logits incomparable.
    # Compare sampled tokens, ranks and top logprobs by original request instead.
    return {"output": _digest(outputs), "logits": [], "waves": [_digest(w) for w in outputs],
            "tokens": [[_digest(item[0]) for item in w] for w in outputs], "metrics": metrics}


async def _change_limits(c, spec, undo, settings, out):
    before = await ranks(c, "status")
    _healthy(c, before)
    _graph_scope(c, before)
    current = _limits(settings)
    if c.startup_settings is None:
        c.startup_settings = current
    target = c.startup_settings if undo else {**current, **spec["limits"]}
    prior, desired = (target, current) if undo else (current, target)
    original = await _verify_limits(c, prior, desired)
    out["before"] = original
    request = {} if undo else spec["limits"]
    c.journal.record("limits_trial", out["request_id"], target=target)
    state = await sched(c, "rollback" if undo else "apply",
                        expected_epoch=settings["epoch"], **request)
    if (_limits(state) != target or state["epoch"] != settings["epoch"]+1
            or state["depth"] != int(not undo)):
        raise Uncertain("unexpected scheduler acknowledgment")
    try:
        out["after"] = trial = await _verify_limits(c, prior, desired)
        matches = _same(trial, c.limit_reference if undo else original)
        out["matches_reference"] = matches
        out["policy"] = "restore-startup" if undo else "unchanged"
        if not undo and not matches and c.limit_pins:
            evidence = reference(c, before, prior, desired, trial)
            if evidence["pin"] in c.limit_pins:
                out.update(policy="approved-cold-target", reference_pin=evidence["pin"])
                matches = True
        _require(matches, "changed scheduling alters reference answers or probabilities")
    except Refused as exc:
        if undo:
            raise Uncertain("original scheduling accuracy not restored") from exc
        try:
            c.journal.record("limits_abort", out["request_id"], target=current)
            restored = await sched(c, "rollback", expected_epoch=state["epoch"])
            out["restored"] = await _verify_limits(c, prior, desired)
            if (_limits(restored) != current or restored["depth"] != 0
                    or restored["epoch"] != state["epoch"]+1 or not _same(out["restored"], original)):
                raise Uncertain("scheduler rollback mismatch")
            _healthy(c, await ranks(c, "status"))
        except Refused as failure:
            raise Uncertain("scheduler rollback failed") from failure
        raise
    after = await ranks(c, "status")
    _healthy(c, after)
    if [w["graph"]["rebuilds"] for w in before] != [w["graph"]["rebuilds"] for w in after]:
        raise Uncertain("unexpected graph change during scheduler update")
    c.limit_reference = None if undo else original
    c.journal.record("limits_commit", out["request_id"], policy=out["policy"], output=trial["output"])
    out["scheduler"] = state


async def _release(c):
    """Keep admission closed until both the client and EngineCore confirm resume."""
    await resume(c)
    if await asyncio.wait_for(c.client.is_paused(), timeout=30):
        raise Uncertain("engine did not resume")
    try:
        state = await sched(c)
    except Refused as exc:
        raise Uncertain("unable to verify resumed scheduler") from exc
    if state["drained"]:
        raise Uncertain("scheduler still drained after resume")


async def _drain(c):
    c.gate.open = False
    try:
        await asyncio.wait_for(c.gate.idle.wait(), 60)
    except asyncio.TimeoutError:
        c.gate.open = True
        raise Refused("client drain timeout") from None
    if await asyncio.wait_for(c.client.is_paused(), timeout=30):
        c.gate.open = True
        raise Refused("another owner paused the engine")
    return await pause(c)


async def _calibrate(c, body):
    _require(c.profile and not c.history and not c.epoch and not c.code_epoch,
             "calibrate only an unchanged cold deployment with a profile ID")
    prior = body.get("prior")
    _require(set(body) == {"prior"} and type(prior) is dict
             and set(_BASIC) <= set(prior) <= {*_BASIC, _THRESHOLD}
             and all(type(v) is int and v >= int(k != _THRESHOLD) for k, v in prior.items()),
             "provide exact prior limits")
    settings = await sched(c)
    target = _limits(settings)
    if _THRESHOLD in target:
        prior = {_THRESHOLD: target[_THRESHOLD], **prior}
    _require(settings["epoch"] == 0 and prior != target and prior.keys() == target.keys() and
             (prior.get(_THRESHOLD) == target.get(_THRESHOLD) or all(prior[k] == target[k] for k in _BASIC)),
             "require distinct cold target and prior")
    await _drain(c)
    try:
        workers = await ranks(c, "status")
        _healthy(c, workers)
        _graph_scope(c, workers)
        first = await _verify_limits(c, prior, target)
        repeat = await _verify_limits(c, prior, target)
        _require(_same(first, repeat), "unstable cold target")
        _healthy(c, await ranks(c, "status"))
        result = reference(c, workers, prior, target, repeat)
    except Refused:
        await _release(c)
        c.gate.open = True
        raise
    await _release(c)
    c.gate.open = True
    return {**result, "code": "REFERENCE", "first": first, "repeat": repeat}


async def _confirm_drain(c):
    try:
        state = await sched(c)
    except Refused as exc:
        raise Uncertain("no final scheduler acknowledgment") from exc
    if not state["drained"]:
        raise Uncertain("not drained at decision")


async def _change(c, spec, undo, reject_rank, out):
    settings = await _drain(c)
    c.journal.record("begin", out["request_id"], spec=spec, undo=undo, epoch=c.epoch)
    out["timings"]["drain"] = time.perf_counter()-out.pop("_start")
    try:
        if spec["kind"] == "scheduler":
            if quota_control.FIELD in spec["limits"]:
                await quota_control.change(c, spec, undo, settings, out)
            else:
                await _change_limits(c, spec, undo, settings, out)
        elif spec["site"] == schedule_control.SITE:
            await schedule_control.change(c, spec, undo, settings, out)
        elif spec["site"].startswith("api."):
            await host.change(c, spec, undo, out)
        else:
            await _change_code(c, spec, undo, reject_rank, out)
        await _confirm_drain(c)
    except Refused as exc:
        if undo and "restored" not in out:
            raise Uncertain("rollback rejected without verified recovery") from exc
        _healthy(c, await ranks(c, "status"))
        await _confirm_drain(c)
        c.journal.record("rejected", out["request_id"], epoch=c.epoch)
        await _release(c)
        c.gate.open = True
        raise
    c.journal.record("verified", out["request_id"], epoch=c.epoch+1)
    await _release(c)
    if undo:
        c.history.pop()
    else:
        c.history.append((out["request_id"], spec))
    c.epoch += 1
    c.journal.record("resumed", out["request_id"], epoch=c.epoch)
    c.gate.open = True


async def handle(c, action, body):
    if c.lock.locked():
        return 409, {"code": "BUSY", "epoch": c.epoch}
    async with c.lock:
        info = {"instance": c.instance, "epoch": c.epoch}
        if action == "receipt":
            item = c.receipts.get(body.get("request_id"))
            return item[1:] if item else (404, {"code": "UNKNOWN_REQUEST"})
        if c.quarantined:
            return 503, {**info, "code": "QUARANTINED", "reason": c.quarantined}
        start = time.perf_counter()
        out = {**info, "_start": start, "timings": {}}
        rid = None
        try:
            if action == "kv":
                return 200, {**info, "quota": await quota_control.status(c)}
            if action == "status":
                workers = await ranks(c, "status")
                _healthy(c, workers)
                return 200, {**info, "code": "READY", "scheduler": await sched(c),
                             "workers": workers, "code_epoch": c.code_epoch, "host": host.status(c),
                             "quota": None if c.quota is None else await quota_control.status(c),
                             "rollback_target": c.history[-1][0] if c.history else None,
                             "rejected_requests": c.gate.rejected}
            if action == "sites":
                _require(set(body) <= {"prefix", "after"} and all(
                    isinstance(s, str) and len(s) <= 512 and re.fullmatch(r"[A-Za-z0-9_.]*", s)
                    for s in body.values()), "invalid selector")
                data = await ranks(c, "sites", {"prefix": body.get("prefix", ""),
                                               "after": body.get("after", "")})
                sites = {k: v.describe() for k, v in host.discover(c.client).items()
                         if k.startswith(body.get("prefix", "")) and k > body.get("after", "")}
                engine = {}
                key = schedule_control.SITE
                if (key.startswith(body.get("prefix", "")) and key > body.get("after", "")
                        and "schedule_generation" in await sched(c)):
                    engine[key] = {"method": "schedule", "in_model": False,
                                   "contract": "single call, read-only output summary"}
                return 200, {**info, "ranks": data, "api": sites, "engine": engine}
            if action == "audit":
                _require(not body and c.audit, "full weight audit disabled or unexpected input")
                await _drain(c)
                _healthy(c, await ranks(c, "status"))
                content = await ranks(c, "audit")
                _healthy(c, await ranks(c, "status"))
                await _confirm_drain(c)
                await _release(c)
                c.gate.open = True
                return 200, {**info, "code": "AUDITED", "weights": content,
                             "elapsed_s": time.perf_counter()-start}
            if action == "reference":
                return 200, {**info, **await _calibrate(c, body)}
            if action == "plan":
                _graph_scope(c, await ranks(c, "status"))
                return 200, {**info, "plan": await describe(c, _spec(body))}
            undo = action == "rollback"
            _require(action == "apply" or undo, "unknown action")
            rid = body.get("request_id")
            _require(type(rid) is str and re.fullmatch(r"[\w.-]{1,72}", rid), "bad request_id")
            try:
                fingerprint = _digest([action, body])
            except (ValueError, TypeError, RecursionError, OverflowError):
                raise Refused("invalid JSON value") from None
            if rid in c.receipts:
                cached, status, result = c.receipts[rid]
                _require(cached == fingerprint, "request ID conflict")
                return status, {**result, "replayed": True}
            _require(body.get("instance") == c.instance and type(body.get("expected_epoch")) is int
                     and body["expected_epoch"] == c.epoch, "stale version or instance")
            out["request_id"] = rid
            out["expected_epoch"] = c.epoch
            if undo:
                out["target_request_id"] = body.get("target_request_id")
            operation = {k: v for k, v in body.items() if k not in
                         ("instance", "expected_epoch", "request_id")}
            reject_rank = operation.pop("reject_rank", None)
            _require(reject_rank is None or (c.testing and type(reject_rank) is int and
                     0 <= reject_rank < c.tp and not undo and operation.get("kind") != "scheduler"),
                     "invalid failure injection")
            if undo:
                _require(c.history and operation == {"target_request_id": c.history[-1][0]},
                         "not the latest update")
                spec = c.history[-1][1]
            else:
                spec = _spec(operation)
                _require(reject_rank is None or not spec.get("site", "").startswith(("api.", "engine.")),
                         "cannot reject a rank for non-Worker changes")
                _require(not c.history, "roll back the previous trial before a new candidate")
                out["plan"] = await describe(c, spec)
            await _change(c, spec, undo, reject_rank, out)
            status = 200
            out.update(code="ROLLED_BACK" if undo else "COMMITTED", epoch=c.epoch)
        except Refused as exc:
            status = 409
            out.update(code="REJECTED", reason=str(exc))
        except (Exception, asyncio.CancelledError) as exc:
            logging.getLogger(__name__).exception("Live engine state unconfirmed")
            c.gate.open = False
            c.quarantined = f"{type(exc).__name__}: {exc}"[:350]
            try:
                c.journal.record("quarantined", out.get("request_id"), epoch=c.epoch)
            except Exception:
                logging.getLogger(__name__).exception("journal unavailable")
            status = 503
            out.update(code="QUARANTINED", reason=c.quarantined)
        out.pop("_start", None)
        out["elapsed_s"] = time.perf_counter()-start
        if "request_id" in out:
            c.receipts[rid] = (fingerprint, status, out)
            if len(c.receipts) > 256:
                # The active trial's ID may not be replayed as a different
                # operation even after a flood of rejected requests.
                protected = c.history[-1][0] if c.history else None
                del c.receipts[next(key for key in c.receipts if key != protected)]
        return status, out

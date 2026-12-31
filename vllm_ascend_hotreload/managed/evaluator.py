"""Optional A/B/A measurement for one stream or one synchronized stream per DP replica."""

import asyncio
import math
import re
from statistics import median
import time
import uuid

from .planner import digest


def _summary(samples):
    values = [v for v in samples if v is not None]
    if len(values) != len(samples):
        return None
    return {"median": median(values), "min": min(values), "max": max(values)}


async def _stream(client, tokens):
    from vllm import SamplingParams
    params = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True)
    prompt = {"prompt_token_ids": [123, 139, 131, 157, 167, 179, 191, 199] * 8}
    rid = "rsi-measure-" + uuid.uuid4().hex
    final = None
    first = first_n = None
    started = time.perf_counter()
    async for item in client.generate(prompt, params, rid):
        final = item
        n = len(item.outputs[0].token_ids)
        if n and first is None:
            first, first_n = time.perf_counter(), n
    elapsed = time.perf_counter() - started
    if not final or not final.finished or first is None or elapsed <= 0:
        raise RuntimeError("benchmark stream incomplete")
    output = list(final.outputs[0].token_ids)
    if len(output) != tokens:
        raise RuntimeError("benchmark token count changed")
    # Aggregating several tokens in the first response is not a TTFT observation.
    ttft = first - started if first_n == 1 else None
    return output, {"elapsed_ms": elapsed * 1000, "tokens_s": tokens / elapsed,
                    "ttft_ms": None if ttft is None else 1000 * ttft,
                    "tpot_ms": None if ttft is None else 1000 * (elapsed - ttft) / (tokens - 1)}


async def _replica(queue, started, tokens, workload=None):
    first = None
    while True:
        item = await queue.get()
        current = time.perf_counter() - started
        ids = item.outputs[0].token_ids
        if first is None and ids:
            first = current if len(ids) == 1 else False
        if item.finished:
            if len(ids) != tokens or current <= 0:
                raise RuntimeError("incomplete replica benchmark stream")
            if workload is not None:
                from .workload import answer
                return answer(item, workload), current, first
            return list(ids), current, first


async def _group_stream(c, tokens, workload=None):
    from vllm import SamplingParams
    from ..live.transaction import _routed_wave

    size = getattr(getattr(c, "group", None), "dp", 1)
    prompts = workload["prompts"] if workload else [[123, 139, 131, 157, 167, 179, 191, 199] * 8]

    async def consume(queues, started):
        if len(queues) != size * len(prompts):
            raise RuntimeError("incomplete benchmark placement")
        tasks = [asyncio.create_task(_replica(q, started, tokens, workload)) for q in queues]
        try:
            results = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        # Time the slowest completion, including resume but excluding request
        # staging. The digest preserves rank order, even for identical prompts.
        outputs, durations, first = zip(*results)
        elapsed = max(durations)
        ttft = max(first) if all(first) else None
        tpot = max((t - f) / (tokens - 1) for t, f in zip(durations, first)) if ttft and tokens > 1 else None
        items = list(outputs)
        if workload:
            items = [items[i:i + len(prompts)] for i in range(0, len(items), len(prompts))]
        return items, {"elapsed_ms": elapsed * 1000, "tokens_s": tokens * len(results) / elapsed,
                       "ttft_ms": ttft * 1000 if ttft else None,
                       "tpot_ms": 1000 * tpot if tpot is not None else None}

    def params():
        if workload:
            from .workload import parameters
            return parameters(workload)
        return SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True)

    return await _routed_wave(c, prompts, params, consume)


async def measure(c, repeats, *, tokens=16, workload=None):
    from ..live.transaction import pause, resume, _digest, _confirm_drain
    if c.gate.open:
        raise RuntimeError("benchmark needs closed admission")
    await _confirm_drain(c)
    await resume(c)
    group = getattr(c, "group", None)
    prompt_tokens = 64
    concurrency = group.dp if group else 1
    if workload:
        tokens = workload["max_tokens"]
        prompt_tokens = sum(map(len, workload["prompts"]))
        concurrency *= len(workload["prompts"])
    rows, hashes = [], []
    replicas = {}
    try:
        for i in range(repeats + 1):
            if i and getattr(c, "_trial_buffers", None) is not None:
                # Restore between complete requests, outside the timed stream.
                from ..live import trial_state
                from ..live.transaction import Uncertain
                try:
                    await pause(c)
                    await trial_state.reset(c, "benchmark_sample")
                    await resume(c)
                except Exception as exc:
                    raise Uncertain("benchmark state reset failed") from exc
            if workload:
                task = _group_stream(c, tokens, workload)
            else:
                task = _group_stream(c, tokens) if group else _stream(c.client, tokens)
            output, metrics = await asyncio.wait_for(task, 60)
            if workload:
                from .workload import summarize
                parts, first = summarize(output, workload)
                if not i:
                    replicas = {"replica_output_digests": parts, "workload_id": digest(workload),
                                "first_replica": first}
                hashes.append(digest(parts))
            elif group and not i:
                replicas = {"replica_output_digests": [_digest(ids) for ids in output]}
            if not workload:
                hashes.append(_digest(output))
            if i:
                rows.append(metrics)
    finally:
        await pause(c)
    return {"samples": rows, "summary": {k: _summary([row[k] for row in rows]) for k in (rows[0] if rows else {})},
            "tokens": tokens, "warmups": 1, "prompt_tokens": prompt_tokens, "concurrency": concurrency,
            **replicas,
            "output_digest": hashes[0], "stable_output": len(set(hashes)) == 1}


def evaluate(original, candidate, restored, *, legacy=False, operator_only=False, unexercised=()):
    """Require separation from both baseline ranges. No statistical significance claim."""
    runs = (original, candidate, restored)
    base, new, end = [x["summary"]["tokens_s"] for x in runs]
    reference = median([base["median"], end["median"]])
    gain = 100 * (new["median"] / reference - 1)
    drift = 100 * abs(end["median"] / base["median"] - 1)
    # A disjoint range over just three measurements gave a +0.68% win
    # that failed all five longer repetitions. Treat short runs as screens.
    small = len(original.get("samples", [])) < 5
    floor = max(drift, 1.0 if small else 0.0)
    recovery_ok = original["stable_output"] and restored["stable_output"] and (
        original["output_digest"] == restored["output_digest"]
    )
    ok = recovery_ok and candidate["stable_output"] and candidate["output_digest"] == original["output_digest"]
    if not ok:
        verdict = "OUTPUT_MISMATCH"
    elif unexercised or operator_only or drift > 5 or (not legacy and abs(gain) <= floor):
        verdict = "INCONCLUSIVE"
    elif new["min"] > max(base["max"], end["max"]):
        verdict = "IMPROVEMENT"
    elif new["max"] < min(base["min"], end["min"]):
        verdict = "REGRESSION"
    else:
        verdict = "INCONCLUSIVE"
    reason = "BRANCH_NOT_EXERCISED" if unexercised else "OPERATOR_NOT_ON_SERVING_PATH"
    return {"before": original, "candidate": candidate, "restored": restored, "output_match": ok,
            **({"reason": reason} if ok and (unexercised or operator_only) else {}),
            "recovery_match": recovery_ok, "baseline_drift_pct": drift, "gain_pct": gain,
            **({} if legacy else {"min_effect_pct": floor}),
            "metric": ("workload_wave_tokens_s" if "workload_id" in original else
                       "dp_wave_tokens_s" if "replica_output_digests" in original else "single_stream_tokens_s"),
            "verdict": verdict}


def confirmed_group(report, repeats, replicas, workload=None, *, single=False, operator_only=False, unexercised=()):
    """Recompute an all-core benchmark verdict before using the leader's receipt."""
    metric = "workload_wave_tokens_s" if workload else "single_stream_tokens_s" if single else "dp_wave_tokens_s"
    if type(report) is not dict or report.get("metric") != metric:
        return False
    try:
        tokens, inputs, concurrent = 16, 64, replicas
        if workload:
            tokens, inputs = workload["max_tokens"], sum(map(len, workload["prompts"]))
            concurrent *= len(workload["prompts"])
        phases = [report[k] for k in ("before", "candidate", "restored")]
        for row in phases:
            digests = [row["output_digest"]] if single else row["replica_output_digests"]
            if workload and (row["workload_id"] != digest(workload) or row["output_digest"] != digest(digests)
                             or not digests or digest(row["first_replica"]) != digests[0]):
                return False
            if (row["concurrency"] != concurrent or row["tokens"] != tokens or row["prompt_tokens"] != inputs
                    or row["warmups"] != 1 or row["stable_output"] is not True
                    or type(digests) is not list or len(digests) != replicas
                    or not all(re.fullmatch("[0-9a-f]{64}", s) for s in digests)
                    or (not single and digests != phases[0]["replica_output_digests"])):
                return False
            samples = row["samples"]
            if type(samples) is not list or len(samples) != repeats:
                return False
            speeds = [item["tokens_s"] for item in samples]
            keys = {"tokens_s", "elapsed_ms", "ttft_ms", "tpot_ms"}
            if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in speeds)
                    or row["summary"] != {k: _summary([x[k] for x in samples]) for k in keys}):
                return False
            for sample in samples:
                elapsed = sample["elapsed_ms"]
                if (type(elapsed) not in (int, float) or not math.isclose(
                        elapsed * sample["tokens_s"], tokens * concurrent * 1000)):
                    return False
                for k in ("ttft_ms", "tpot_ms"):
                    v = sample[k]
                    if v is not None and (type(v) not in (int, float) or not 0 <= v <= elapsed):
                        return False
        return (report["output_match"] is True and
                evaluate(*phases, operator_only=operator_only, unexercised=unexercised) == report)
    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False

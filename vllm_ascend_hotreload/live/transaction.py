"""Fail closed on RPC uncertainty. The public ASGI gate stays closed even during local canaries."""
import asyncio
import hashlib
import json
import logging
import math
import os
import random
import re
import time
import uuid

from . import tx_metrics, trial_state
from .activation import SAMPLING_PROBES
from .plan import classify
from .graph_runtime import CAPTURE_DRIVER, Verification, capture_keys, capture_ok, plan_transition
from . import host, quota_control, schedule_control
from .reference import approval, limit_difference, reference, valid_prior
from ..managed import progress


_THRESHOLD = "long_prefill_token_threshold"
_BASIC = ("max_num_active_reqs", "max_num_scheduled_tokens")


class Refused(Exception):
    """A known precondition failure or a reversible candidate failure."""

    def __init__(self, message="", *, outcome=None):
        super().__init__(message)
        self.outcome = outcome


class Uncertain(Exception):
    """Engine state cannot be proven. Do not resume user traffic."""


def isolate(c, reason):
    c.gate.quarantine()
    c.quarantined = str(reason)[:280] or "unconfirmed management operation"


class _Unexercised(Refused):
    """No worker ran the entry. Eligible only after a verified abort."""

    def __init__(self, reason, missing, rows):
        super().__init__(str(reason), outcome="NOT_HIT")
        self.missing, self.rows = missing, rows


class _ExpandGraphs(Refused):
    """A newly observed capture plan requires a wider baseline before it can be verified."""

    def __init__(self, transition, waves):
        super().__init__("new graph buckets require additional baseline requests", outcome="GRAPH_COVERAGE")
        self.transition, self.waves = transition, waves


def _require(condition, message, *, outcome=None):
    if not condition:
        raise Refused(message, outcome=outcome)


def _resource_delta(before, after):
    """Compare the two already collected Worker snapshots. Never poll live traffic."""
    if not before or len(before) != len(after):
        return {}
    result = {}
    for key in ("rss_kb", "rss_anon_kb", "fds", "allocated", "reserved", "resident_extensions",
                "resident_image_bytes", "failed_extensions"):
        if all(type(w.get("memory", {}).get(key)) is int for w in (*before, *after)):
            result[key] = sum(b["memory"][key] - a["memory"][key] for a, b in zip(before, after))
    if all("programs" in w for w in (*before, *after)):
        for field in ("opened", "closed", "live", "pending"):
            result["programs_" + field] = sum(
                sum(b["programs"][field].values()) - sum(a["programs"][field].values())
                for a, b in zip(before, after))
        result["device_code_bytes"] = sum(
            b["programs"]["device_code_bytes"] - a["programs"]["device_code_bytes"] for a, b in zip(before, after))
    return result


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


@tx_metrics.event("rpc")
async def ranks(c, action, data=None):
    group = getattr(c, "group", None)
    if group:
        reply = await group.workers(action, data or {})
        expected = group.dp * group.width
    else:
        ack = ({"call": uuid.uuid4().hex, "instance": c.instance, "action": action}
               if getattr(c, "managed", False) else None)
        args = (action, data or {}, ack) if ack else (action, data or {})
        from ..managed.worker_rpc import method
        reply = await asyncio.wait_for(c.client.collective_rpc(
            method() if ack else "live_reload_action", timeout=180, args=args), timeout=200)
        if ack:
            if any(not isinstance(r, dict) or r.get("rsi_ack") != ack for r in reply):
                raise Uncertain("missing or late Worker acknowledgment")
            reply = [{k: v for k, v in r.items() if k != "rsi_ack"} for r in reply]
        expected = c.tp
    return _results(reply, expected, action)


def _results(reply, expected, action):
    if any(type(r.get("rank")) is not int or type(r.get("ok")) is not bool for r in reply):
        raise Uncertain("invalid participant identity")
    results = sorted(reply, key=lambda r: r["rank"])
    if [r["rank"] for r in results] != list(range(expected)):
        raise Uncertain("incomplete rank set")
    failed = [f'rank {r["rank"]} {r["error"]}' for r in results if not r["ok"]]
    if failed:
        if action in ("prepare", "install", "rebuild", "plan", "seal", "exercise", "collect", "boot_targets"):
            outcome = "ACCURACY_FAILED" if any("direct operator output changed" in s
                                               or "operator boundary check failed" in s for s in failed) else None
            if action == "rebuild" and not outcome and all(
                    r.get("outcome") == "PARTIAL_HIT" for r in results if not r["ok"]):
                outcome = "PARTIAL_HIT"
            raise Refused("; ".join(failed), outcome=outcome)
        raise Uncertain("; ".join(failed))
    return results


async def _cores(c, action, data=None):
    row = await sched(c, "source_phase", phase=action, body=data or {})
    return _results(row["owners"], c.group.dp if getattr(c, "group", None) else 1, action)


async def sched(c, action="status", **options):
    payload = {"action": action, **options}
    if getattr(c, "group", None):
        result = await c.group.scheduler(action, options)
    else:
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


async def _clear_prefix(c):
    if not c.client.vllm_config.cache_config.enable_prefix_caching:
        return True
    # Only after an acknowledged drain. Do not abort requests, touch a remote
    # connector, or reuse KV blocks across candidate and baseline boundaries.
    return await asyncio.wait_for(
        c.client.reset_prefix_cache(reset_running_requests=False, reset_connector=False), 30
    ) is True


async def pause(c, *, starting=False):
    await asyncio.wait_for(c.client.pause_generation(mode="wait", clear_cache=False), 90)
    try:
        state = await sched(c)
    except Refused as exc:
        raise Uncertain("cannot confirm scheduler pause") from exc
    if not state["drained"]:
        raise Uncertain("engine failed to drain")
    if not await _clear_prefix(c):
        if starting:
            await _release(c)
            c.gate.open = True
            raise Refused("cannot reset local prefix cache before update")
        raise Uncertain("prefix cache not cleared at verification boundary")
    return state


async def resume(c):
    await asyncio.wait_for(c.client.resume_generation(), 30)


def _stable(workers):
    def signature(row):
        graph = row["graph"]
        return (graph["shapes"], graph.get("kind"), graph.get("descriptors"), graph.get("owners"),
                graph.get("unverified_owners"))

    for w in workers:
        if signature(w) != signature(workers[0]):
            raise Uncertain("rank graph plans differ")
        if not w["graph"]["ready"] or not w["resources"]["weights"]["count"] or not w["resources"]["kv"]["count"]:
            raise Uncertain("unexpected model, graph or KV state")
    return [(w["resources"], signature(w)) for w in workers]


def _check(workers, original, *, epoch, stage, digest):
    if _stable(workers) != original:
        raise Uncertain("process, weight storage, process group, KV storage or graph plan drift")
    _check_version(workers, epoch, stage, digest)


def _check_version(owners, epoch, stage, digest):
    for w in owners:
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
    if c.managed and any(w.get("lineage") != c.code_stack for w in workers):
        raise Uncertain("worker publication lineage mismatch")


def _answer(result, count):
    if result is None or not result.finished or len(result.outputs[0].token_ids) != count:
        raise Uncertain("incomplete internal probe")
    out = result.outputs[0]
    if (any(type(t) is not int or t < 0 for t in out.token_ids)
            or not out.logprobs or len(out.logprobs) != count or any(
                not group or any(type(k) is not int or k < 0 or not math.isfinite(v.logprob)
                                 for k, v in group.items()) for group in out.logprobs)):
        raise Refused("missing tokens or nonfinite sample scores", outcome="ACCURACY_FAILED")
    return [list(out.token_ids), [sorted((k, v.logprob, v.rank) for k, v in group.items())
                                 for group in out.logprobs]]


@tx_metrics.event("wave")
async def _batch(c, prompts, count, *, prompt_scores=False, light=False, scores=False, seed=None,
                 ignore_eos=True, terminations=None, token_ids=(), sampling_penalties=False):
    """Queue an entire wave under KEEP, then release it together.

    Concurrent generate calls alone race against the scheduler: a nominal
    batch of eight can prefill as 1+7, causing a different MoE reduction.
    """
    from vllm import SamplingParams
    penalties = ({"repetition_penalty": 1.125, "frequency_penalty": 0.25, "presence_penalty": 0.125}
                 if sampling_penalties else {})

    def params():
        if light:
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=ignore_eos, logprobs=1 if scores else None,
                                  **({"seed": seed} if seed is not None else {}))
        if prompt_scores:
            return SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, prompt_logprobs=1)
        custom = {"logprob_token_ids": list(token_ids)} if token_ids else {}
        request = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, logprobs=3,
                                 **custom, **penalties)
        if sampling_penalties and any(getattr(request, key, None) != value for key, value in penalties.items()):
            raise Refused("sampling parameters discarded requested penalties", outcome="NOT_HIT")
        return request

    def answer(item):
        if light:
            from ..verifier.light import answer as short_answer
            if terminations is not None:
                out = item.outputs[0] if item and item.outputs else None
                reason = getattr(out, "finish_reason", None)
                n = len(out.token_ids) if out else 0
                terminations.append(dict(length=n, finish_reason=reason))
                if not ignore_eos and reason == "stop" and 0 < n < count:
                    return short_answer(item, n, scores)
            return short_answer(item, count, scores)
        if prompt_scores:
            if item is None or not item.finished:
                raise Refused("incomplete teacher-forced probe")
            return item
        result = _answer(item, count)
        if token_ids and (len(result[1]) != count or
                          any(not set(token_ids) <= {k for k, _, _ in row} for row in result[1])):
            raise Refused("sampling did not return requested token probabilities", outcome="ACCURACY_FAILED")
        if sampling_penalties and (len(result[1]) != count or
                                   any(token not in {k for k, _, _ in row}
                                       for token, row in zip(*result))):
            raise Refused("missing sampled probabilities for penalties", outcome="ACCURACY_FAILED")
        return result

    if not hasattr(c.client, "add_request") or (
            light and len(prompts) == 1 and not getattr(c, "group", None) and hasattr(c.client, "generate")):
        # Minimal adapters with only generate may verify serial requests.
        answers = []
        for prompt in prompts:
            result = None
            async for item in c.client.generate({"prompt_token_ids": prompt}, params(),
                                                 "rsi-" + uuid.uuid4().hex):
                result = item
            answers.append(answer(result))
        return answers
    async def consume(queues, started):
        answers = []
        for queue in queues:
            while True:
                item = await queue.get()
                if item.finished:
                    answers.append(answer(item))
                    break
        return answers

    return await _routed_wave(c, prompts, params, consume)


async def _routed_wave(c, prompts, params, consume):
    """Hold admission until every replica's requests are enqueued and acknowledged."""
    await c.client.pause_generation(mode="keep", clear_cache=False)
    queues = []
    try:
        group = getattr(c, "group", None)
        for index in range(group.dp if group else 1):
            placement = {"data_parallel_rank": index} if group and group.dp > 1 else {}
            for prompt in prompts:
                queues.append(await c.client.add_request("rsi-" + uuid.uuid4().hex,
                                                          {"prompt_token_ids": prompt}, params(), **placement))
        # Ordered EngineCore utility after all ADDs and before resuming step().
        try:
            await sched(c)
        except Refused as exc:
            raise Uncertain("cannot confirm probe wave admission") from exc
        started = time.perf_counter()
        await resume(c)
        return await consume(queues, started)
    except BaseException:
        await asyncio.wait_for(asyncio.gather(
            *(c.client.abort(q.request_id, internal=True) for q in queues),
            return_exceptions=True), timeout=15)
        raise
    finally:
        for q in queues:
            q.close()


def _check_shapes(c, shapes, settings):
    if not shapes:
        return
    # The legacy lab never ran a larger wave. Managed verification is bounded
    # by the actual active sequence capacity and one-token decode step quota.
    active = settings["max_num_active_reqs"]
    tokens = settings.get("max_num_scheduled_tokens", active)
    limit = min(active, tokens) if getattr(c, "managed", False) else min(active, 16)
    _require(all(type(n) is int and 0 < n <= limit for n in shapes),
             f"cannot verify capture shapes up to {max(shapes)} with a {limit}-sequence decode step")


def verification_plan(c, graph, settings, *, extra=()):
    limit = c.client.vllm_config.model_config.max_model_len - 3
    _require(limit > 0, "context too short for probe")
    try:
        plan = Verification.plan(graph, limit).including(getattr(c, "_graph_waves", ())).including(extra)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if graph["shapes"]:
        _check_shapes(c, [n for n, _ in plan.waves], settings)
        budget = settings.get("max_num_scheduled_tokens")
        _require(not budget or all(tokens <= budget for _, tokens in plan.waves),
                 "prefill verification exceeds the scheduled token budget")
    return plan


def _prompts(c, n, prefill=0):
    base = [101, 103, 109, 117, 131, 146, 158, 167, 188, 190, 212]
    model = c.client.vllm_config.model_config
    limit = model.max_model_len - 3
    if limit < 1:
        raise Uncertain("context too short for probe")
    if prefill:
        # Use distinct first tokens so two requests cannot share a cached prefix.
        width, extra = divmod(prefill, n)
        if not 1 <= width <= width + bool(extra) <= limit:
            raise Uncertain("invalid prefill wave")
        body = base * (1 + width // len(base))
        return [[195 + i] + body[:width - 1 + (i < extra)] for i in range(n)]
    if n == 1:
        base = (base * 6)[:min(64, limit) - 1]
    elif getattr(c, "managed", False):
        # Fit a single prefill step wherever possible. Partial chunks can
        # split the decode wave and leave a large graph bucket unverified.
        config = getattr(c, "scheduler_state", None) or {}
        step = config.get("max_num_scheduled_tokens", n * 12)
        base = base[:max(0, min(limit, step // n) - 1)]
    return [base + [195 + i] for i in range(n)]


async def _samples(c, waves, *, long_prefill=False, rows=(), custom_logprobs=False, sampling_penalties=False,
                   admit=False, numeric=None):
    await ranks(c, "probe", numeric or ({"rows": rows} if rows else None))
    try:
        await resume(c)
        answers = []
        for n, prefill in waves:
            # Single-sequence Eager also needs to exercise a larger prefill.
            # A tiny prompt + decode alone can miss the large-row kernel path.
            prompts = _prompts(c, n, prefill)
            answers.append(await asyncio.wait_for(_batch(c, prompts, 3), timeout=180))
        if custom_logprobs:
            # Keep the ordinary path in the same comparison. A top-k-only
            # request skips the custom token packing kernel in vLLM V2.
            prompts = _prompts(c, 1, min(3, rows[-1]))
            answers.append(await asyncio.wait_for(_batch(c, prompts, 3, token_ids=(101, 103, 109)), timeout=180))
        if sampling_penalties:
            # Ordinary greedy sampling can entirely skip the penalties launcher.
            # Exercise both prompt history and generated-token counts on decode.
            prompts = _prompts(c, 1, min(3, rows[-1]))
            answers.append(await asyncio.wait_for(_batch(c, prompts, 3, sampling_penalties=True), timeout=180))
        if long_prefill:
            rng = random.Random(1729)
            size = min(1377, c.client.vllm_config.model_config.max_model_len-6)
            prompts = [[rng.randrange(101, 20000) for _ in range(n)] for n in (size, 61)]
            answers.append(await asyncio.wait_for(_batch(c, prompts, 6), timeout=180))
    finally:
        await pause(c)
        seen = await ranks(c, "scores", {"admit": True} if admit else None)
    for w in seen:
        if not w["scores"] or "nonfinite" in w["scores"]:
            raise Refused("empty or nonfinite logits")
    return answers, seen


async def _branch_probe(c, evidence, stage):
    """Keep extra branch probes independent of the pinned baseline and benchmark."""
    if not evidence:
        return
    progress.mark(c, "verify_branches_" + stage)
    features = {k: True for k in SAMPLING_PROBES if evidence.get(k)}
    answers, seen = await _samples(c, [(1, n) for n in evidence["rows"]], rows=evidence["rows"], **features)
    reports = [w.get("branch_calls", {}) for w in seen]
    if any(reports):
        evidence.setdefault("execution", {})[stage] = reports
    evidence[stage] = _digest([answers, [w["scores"] for w in seen]])
    # Only supplemental observations may differ. The candidate must agree
    # with itself after removing probes, and undo must recover A exactly.
    expected = evidence["before"]
    if stage == "after":
        expected = evidence.get("restore_target", evidence[stage] if evidence.get("compare_only") else expected)
    elif stage == "unwrapped":
        expected = evidence["after"]
    _require(evidence[stage] == expected, "branch canary differs at " + stage,
             outcome="ACCURACY_FAILED")
    if stage == "unwrapped":
        from .branch_calls import consistent
        _require(consistent(evidence.get("execution", {}), "after", "unwrapped") is not False,
                 "Triton dispatch changed after removing temporary probes", outcome="NOT_HIT")


@tx_metrics.event("verify")
async def verify(c, workload, *, long_prefill=False, admit=False, numeric=None, graph_evidence=None):
    answers, seen = await _samples(c, workload.waves, long_prefill=long_prefill, admit=admit, numeric=numeric)
    for w in seen:
        graph = w["graph"]
        _require(graph["ready"] and workload.check(graph), "graph plans changed during verification")
        missing = sorted(n for n in workload.expected if not graph["replays"].get(n))
        _require(not missing, f"rank {w['rank']} did not replay shapes {missing}")
    details = {}
    if numeric:
        window = _digest(numeric["numeric"])
        details.update(values=answers, values_id=_digest(answers), numeric_window=window)
        details["numeric"] = [{**row["numeric"], "rank": row["rank"]} for row in seen]
        if (any(row["window"] != window for row in details["numeric"]) or
                not numeric.get("compare") and any(row["status"] != "PASS" for row in details["numeric"])):
            await ranks(c, "discard_numeric")
            raise Refused("missing ranked FP32 reference or insufficient reference budget", outcome="NOT_APPLIED")
    if graph_evidence is not None:
        graph_evidence.update(graph_generations=[w["graph"]["rebuilds"] for w in seen],
                              graph_entries=[w["graph"].get("entries") for w in seen])
    from .resource_budget import summarize
    return {**({"resource_budget": summarize(seen)} if admit else {}),
            "output": _digest(answers), "logits": [_digest(w["scores"]) for w in seen],
            "tokens": _digest([[answer[0] for answer in wave] for wave in answers]),
            "sample_scores": _digest([[answer[1] for answer in wave] for wave in answers]),
            "waves": [_digest(a) for a in answers], "steps": [w["scores"] for w in seen],
            "replay": [w["graph"]["replays"] for w in seen], **details}


def _graph_scope(c, workers, *, spec=None, plan=None):
    kinds = {w["graph"].get("kind") for w in workers}
    if kinds & {"segmented", "mixed"}:
        _require(len(kinds) == 1, "rank graph modes differ")
        # Managed definitions can run outside the graph. Each Worker resolves
        # ownership at prepare. Recheck the actual plan before any installation.
        if getattr(c, "managed", False) and spec:
            definitions = spec.get("targets") and spec.get("site", "").startswith("definitions.")
            _require(all(w["graph"].get("ready") and w["graph"].get("shapes") for w in workers),
                     "segmented replay needs a complete capture plan")
            if not definitions:
                # A single managed sampling kernel may live entirely outside
                # the captured model. Admit discovery, then require the plan
                # resolved by *all* participants to leave every graph intact.
                _require(all(w["graph"].get("descriptors") and not w["graph"].get("unverified_owners")
                             for w in workers) and (plan is None or (
                                 plan.get("recapture") is False and plan.get("levels")
                                 and set(plan["levels"]) <= {"L0", "L1"})),
                         "segmented graph update needs a verified graph-external plan")
                return
            if plan is not None and (plan.get("recapture") or "L2" in plan["levels"]):
                _require(all(w["graph"].get("descriptors") for w in workers)
                         and os.getenv("RSI_LIVE_EXPERIMENTAL_SEGMENTS") == "1",
                         "segmented recapture requires descriptor evidence and experimental opt-in")
            return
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
    from .family import source_owner
    if spec.get("kind") == "batch":
        from . import batch
        return await batch.describe(c, spec)
    if spec.get("site") == schedule_control.SITE:
        return await schedule_control.describe(c, spec)
    if spec.get("site", "").startswith("api."):
        return host.plan(c, spec)
    if spec["kind"] == "scheduler":
        limits = spec.get("limits")
        if type(limits) is dict and quota_control.FIELD in limits:
            return await quota_control.describe(c, spec)
        _require(type(limits) is dict and limits and set(limits) <= {*_BASIC, _THRESHOLD},
                 "provide scheduler admission, token or prefill limits")
        s = await sched(c)
        await sched(c, "plan", expected_epoch=s["epoch"], **limits)
        return classify("scheduler", "scheduler.limits", "limits", in_model=False, graphs=False).to_dict()
    owner = source_owner(spec)
    variants = {}
    for role, dispatch in _participants(owner).items():
        replies = await dispatch(c, "plan", spec)
        plans = [{k: v for k, v in p.items() if k not in ("rank", "ms", "ok")} for p in replies]
        _require(all(p == plans[0] for p in plans), "different rank capabilities")
        variants[role] = plans[0]
    return _combined_plan(owner, variants)


def _combined_plan(owner, variants):
    # Worker plans contain any necessary compilation and graph actions.
    plan = next(iter(variants.values()))
    if owner == "mixed":
        return {**plan, "owner": owner, "levels": sorted({x for p in variants.values() for x in p["levels"]})}
    return {**plan, "owner": owner} if owner != "worker" else plan


def _participants(owner):
    if owner == "mixed":
        return {"worker": ranks, "engine": _cores}
    return {owner: _cores if owner == "engine" else ranks}


def _spec(body):
    _require(type(body) is dict, "expected a change object")
    kind = body.get("kind")
    if kind == "batch":
        _require(set(body) == {"kind", "changes"} and type(body["changes"]) is list
                 and 2 <= len(body["changes"]) <= 8, "expected 2-8 independent changes")
        for entry in body["changes"]:
            _require(type(entry) is dict and entry.get("kind") != "batch", "nested batch")
            _spec(entry)
    elif kind == "scheduler":
        _require(set(body) == {"kind", "limits"} and type(body["limits"]) is dict, "invalid limit change fields")
    elif "targets" in body:
        from .family import validate_family
        try:
            validate_family(body)
        except ValueError as exc:
            raise Refused(str(exc)) from exc
    else:
        _require(kind in ("python", "triton", "native") and set(body) == {"kind", "site", "variant"}
                 and all(type(v) is str and 0 < len(v) <= 512 for v in body.values()),
                 "expected kind/site/variant")
    return body


def _check_program_evidence(programs, joint):
    """Correlate only observed dispatches. A loaded fallback need never run."""
    if not programs:
        return
    from .programs import verify_bindings
    try:
        sample = verify_bindings(programs["bindings"], joint)
    except ValueError as exc:
        raise Refused(str(exc), outcome="NOT_HIT") from exc
    omitted = programs.get("omitted_bindings", 0)
    if omitted:
        proof = programs.get("evidence") or {}
        _require(not proof.get("error") and
                 proof.get("checked") == programs["active"] == sample["checked"] + omitted and
                 sample["used"] <= proof.get("used", -1) <= sample["used"] + omitted and
                 sample["captured"] <= proof.get("captured", -1) <= min(proof["used"], sample["captured"] + omitted),
                 proof.get("error") or "incomplete device program evidence", outcome="NOT_HIT")


def _check_execution(initial, built, snapshot, plan, engine, undo, *, skipped=()):
    from .family import local_targets
    if not engine and not undo and "recompile_aot" in plan.get("actions", ()):
        from .aot_shapes import consistent
        _require(consistent(snapshot, plan.get("probe_rows", ())), "unverified AOT dispatch or rank disagreement")
    if plan.get("targets"):
        plan = {**plan, "targets": local_targets(plan["targets"], engine)}
    for a, b, w in zip(initial, built, snapshot):
        required = capture_keys(w["graph"], plan.get("capture_owners")) if not engine else set()
        if not engine:
            key = a["graph"].get("retained_baseline") if undo else None
            if key:
                _require(plan["recapture"] and not w["graph"].get("retained_baseline")
                         and w["graph"].get("restored_baseline") == key,
                         "the retained baseline was not restored")
            _require(w["graph"]["rebuilds"]-a["graph"]["rebuilds"] == int(plan["recapture"] and not key),
                     "unexpected graph rebuild count")
        if plan.get("decode_layers"):
            from . import gdn_route
            gdn_route.verify(plan["decode_layers"], plan, w)
        if not undo:
            if w.get("rss_limit_kb"):
                _require(w["memory"]["rss_kb"] < w["rss_limit_kb"], "Worker RSS limit reached")
            stats = w["active"]["stats"]
            _require(not stats.get("errors"), "unsupported output at call site")
            if "link_revision" in plan["actions"]:
                joint = stats.get("joint") or {}
                previous_counts = b["active"]["stats"]["joint"]
                _require(joint and not joint["retired_calls"], "retired kernel still reached", outcome="NOT_HIT")
                _require(not joint["unidentified"], "cannot identify a new compiled kernel", outcome="NOT_HIT")
                _require(not joint.get("parameter_misses"), "launch parameter differs from plan", outcome="NOT_HIT")
                _check_program_evidence(w.get("programs"), joint)
                from .paths import boundary_counts, recording_scope
                try:
                    scope = recording_scope(joint, required, w["graph"]["rebuilds"], skipped=skipped)
                    supplemental, _ = boundary_counts(joint)
                except (ValueError, TypeError, KeyError) as exc:
                    raise Refused("unverified recording: " + str(exc), outcome="NOT_HIT") from exc
                for label in ("helpers", "launches"):
                    for symbol, count in joint[label].items():
                        if symbol in skipped and count == 0:
                            continue
                        driver = joint.get("driver_helpers", {}).get(symbol, 0)
                        traced = (stats.get("aot", {}).get("helpers", {}).get(symbol)
                                  if "recompile_aot" in plan["actions"] and label == "helpers" else 0)
                        hit = bool(scope.get(symbol) or supplemental[symbol] or driver or traced)
                        hit = hit or count > previous_counts[label][symbol]
                        _require(hit, "new implementation not reached: " + symbol, outcome="NOT_HIT")
                _require(sum(joint["binaries"].values()) == sum(joint["launches"].values()),
                         "incomplete compiled kernel evidence")
            if plan.get("targets"):
                from .jit_scope import verified_observers
                n = len(plan["targets"])
                current = stats.get("member_calls", [])
                prior = b["active"]["stats"].get("member_calls", [])
                _require(len(current) == len(prior) == n and sum(current) == stats["calls"],
                         "incomplete model group evidence")
                observers = (not engine and "link_revision" in plan["actions"]
                             and verified_observers(stats, plan["targets"]))
                if observers:
                    _require(all(type(y) is int and y >= x >= 0 for x, y in zip(prior, current)),
                             "invalid JIT caller counts")
                if plan["recapture"]:
                    capture = set(plan.get("capture_targets", plan["targets"]))
                    _require(capture_ok(w, plan["targets"], required, capture,
                                        aot="recompile_aot" in plan["actions"]) and all(
                        key in capture or y > x for key, x, y in zip(plan["targets"], prior, current)),
                             "model group member missed graph capture")
                else:
                    missed = [site for site, x, y in zip(plan["targets"], prior, current) if y <= x]
                    from .branch_calls import dormant_entry
                    if missed and not (observers and (any(y > x for x, y in zip(prior, current))
                                                      or skipped and dormant_entry(stats))):
                        raise Refused(f"model group member not reached: missed={len(missed)}, first={missed[0]}",
                                      outcome="NOT_HIT")
            if plan["kind"] == "triton":
                _require(stats.get("jit") and not stats.get("unidentified_jit_launches"),
                         "cannot identify the running JIT specialization", outcome="NOT_HIT")
                _check_program_evidence(w.get("programs"), {"binaries": stats.get("private_binaries", {})})
            if plan.get("decode_layers"):
                _require(stats["capture_calls"] == 0 and stats["calls"] > b["active"]["stats"]["calls"],
                         "expected standalone GDN launch in prefill and fused gating in decode")
            elif plan["recapture"] and not plan.get("targets"):
                _require(w["capture_hits"] > 0, "no candidate calls during capture")
                captures = stats.get("capture_calls")
                _require(type(captures) is int and len(required) <= captures <= stats["calls"],
                         "insufficient on-stream graph recording evidence")
                if w["graph"].get("kind") in ("full", "segmented", "mixed"):
                    recorded = w.get("recordings") or {}
                    _require(set(recorded) == required
                             and all(type(v) is int and v > 0 for v in recorded.values())
                             and sum(recorded.values()) <= min(captures, w["capture_hits"]),
                             "candidate missed one or more full graph buckets")
            elif not plan["recapture"] and not plan.get("targets"):
                # Groups already checked every counter against its own baseline.
                _require(stats["calls"] > b["active"]["stats"]["calls"], "candidate not reached")


def admit(out, budget, tx):
    out["resource_budget"] = budget
    if budget["blocked"]:
        first = budget["blocked"][0]
        raise Refused(f"rank {first['rank']} resource budget: " + ", ".join(first["blocked"]),
                      outcome="RESOURCE_BUDGET")
    out["activation_tx"] = tx


async def _change_code(c, spec, undo, reject_rank, out, *, immediate=None, work=None, probe_rows=None, trial=False,
                       graph_hint=None, settings=None):
    from .family import local_targets, source_owner
    from ..verifier import session as verification
    from ..verifier.planning import mode, actions
    owner = source_owner(spec)
    dispatch = _participants(owner)
    programs = {role: c.engine_code if role == "engine" else c for role in dispatch}
    program = next(iter(programs.values()))
    tick = time.perf_counter
    started = time.monotonic()
    data = dict(tx=uuid.uuid4().hex, spec=spec, undo=undo)
    if probe_rows:
        data["probe_rows"] = probe_rows
    if reject_rank is not None:
        data["reject_rank"] = reject_rank
    early_budget = not undo and "worker" in dispatch and mode() == "LIGHT"
    before = await ranks(c, "status", {"admit": True} if early_budget else None)
    _healthy(c, before)
    expected_workers = c.baseline
    _graph_scope(c, before, spec=spec)
    old = program.active_digest
    initial = {"worker": before}
    if "engine" in dispatch:
        initial["engine"] = await _cores(c, "status")

    def check(groups, stage, digest, *, committed=False):
        for role, p in programs.items():
            epoch = p.code_epoch + int(committed)
            rows = groups[role]
            if role == "engine":
                if [r["pid"] for r in rows] != [r["pid"] for r in initial[role]]:
                    raise Uncertain("scheduler process changed")
                _check_version(rows, epoch, stage, digest)
            else:
                _check(rows, expected_workers, epoch=epoch, stage=stage, digest=digest)

    if "engine" in dispatch:
        _require(all(p.code_stack == program.code_stack for p in programs.values()),
                 "restore the previous publication before joining process roles")
        check(initial, "clean", old)
        if any(row["lineage"] != program.code_stack for row in initial["engine"]):
            raise Uncertain("scheduler publication lineage mismatch")
    definitions = spec["site"].startswith("definitions.")
    if work and work.coverage == "diff" and definitions and not undo:
        data["diff_coverage"] = True
    approval = None
    if definitions and not undo and owner == "worker":
        from ..managed.restart_reference import expected as cold_target
        approval = cold_target(c, before, spec)
    graph = before[0]["graph"]
    approved_graph = False
    workload = None
    # A trial is one fenced A -> B -> A transaction. The protected parent
    # point survives LRU eviction and is the sole oracle for explicit rollback.
    from ..verifier import light
    from ..contracts.identity import digest as _digest_for_pin
    from ..verifier.planning import scoped_dispatch
    key = _digest_for_pin(spec)
    pinned = key in getattr(c, "light_points", {})
    recorded = key in getattr(getattr(c, "light_references", None), "pins", {})
    if pinned != recorded:
        raise Uncertain("incomplete LIGHT rollback point")
    if undo:
        # The active receipt is independently protected against eviction. A lost
        # pair of caches must never downgrade an applied LIGHT change to FULL,
        # where the currently installed candidate might become the oracle.
        published_receipt = prior = immediate
        target = out.get("target_request_id")
        if target:
            entry = c.receipts.get(target)
            if entry is None:
                raise Uncertain("the active publication receipt was lost")
            published_receipt = prior = entry[2]
            if "published_step" in out:
                index = out["published_step"]
                steps = prior.get("steps", ())
                if (index >= len(steps) or steps[index].get("index") != index
                        or steps[index].get("request_id") != target):
                    raise Uncertain("missing published step for batch rollback")
                published_receipt = prior = steps[index]
        if prior is not None and (prior.get("verification", {}).get("mode") == "LIGHT") != pinned:
            raise Uncertain("unavailable LIGHT rollback point")
        if pinned and prior is not None and prior["light"]["reference_id"] != c.light_points[key]:
            raise Uncertain("rollback point does not belong to the active receipt")
    elif pinned:
        raise Refused("duplicate active LIGHT revision", outcome="NOT_APPLIED")
    use_light = pinned if undo else (
        spec["kind"] in ("python", "triton") and "L3" not in out.get("plan", {}).get("levels", ())
        and not scoped_dispatch(out.get("plan", {}))
        and mode(requested=bool(approval or getattr(c, "restart_target", None)
                                or getattr(c, "pair_probe", None) or out.get("compare_only") or graph_hint
                                or CAPTURE_DRIVER in out.get("plan", {}).get("capture_targets", ()) or work or "logprob" in out)) == "LIGHT")
    data["light"] = use_light
    candidate = getattr(c, "_candidate", None)
    if candidate is not None and (not use_light or undo or candidate.tx_id != out["request_id"]):
        raise Refused("candidate requires an isolated LIGHT install")
    if use_light and hasattr(c, "light_archive"):
        data["verify_inventory"] = True
    numeric = None
    if use_light:
        if early_budget:
            from .resource_budget import summarize
            admit(out, summarize(before), data["tx"])
        try:
            runner = light.Run if candidate is None else candidate.run_type
            run = runner(c, data, out, old, initial, settings or await sched(c), owner)
            parent = program.code_stack[-2] if len(program.code_stack) > 1 else "base"
            await run.begin(parent, immediate)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            raise Refused("invalid LIGHT preconditions: " + str(exc), outcome="NOT_APPLIED") from exc
    else:
        if definitions and not undo and owner == "worker":
            if (c.managed and not approval and probe_rows is None and reject_rank is None
                    and getattr(c, "restart_target", None) is None):
                data["first_wave"] = True
            if trial and c.managed and not approval and not program.code_stack:
                data["trial_graphs"] = True
        if (definitions and not undo and c.managed and owner == "worker" and not graph["shapes"]
                and not approval and getattr(c, "restart_target", None) is None):
            data["device_controls"] = True
        settings = settings or (await sched(c) if graph["shapes"] else {})
        workload = verification_plan(c, graph, settings)
        initial_waves = workload.waves
        start = tick()
        progress.mark(c, "verify_baseline")
        if (not undo and spec["kind"] in ("python", "triton") and not approval
                and not getattr(c, "restart_target", None) and "L3" not in out.get("plan", {}).get("levels", ())
                and not getattr(c, "pair_probe", None) and owner == "worker"):
            from ..verifier.planning import configured
            policy = configured()[0]
            if policy.mode == "tolerant":
                from ..verifier.numeric import request
                numeric = request(data["tx"], workload, policy)
        # Immediate trial reversal is still inside the original closed gate.
        # With no intervening inference the sealed, uninstrumented sample is
        # already the before-undo sample. Still check the committed participants
        # above and always measure the actual restored version below.
        if immediate is not None:
            if (not undo or not definitions or c.gate.open or old != spec["variant"]
                    or immediate["request_id"] != out["request_id"]
                    or not _same(immediate["after"], immediate["unwrapped"])):
                raise Uncertain("trial version changed before immediate undo")
            base = immediate["unwrapped"]
            data["verified_trial"] = True
            out["before_source"] = "trial_unwrapped"
        else:
            try:
                await trial_state.reset(c, "rollback_canary" if undo else "baseline_canary")
                base = await verify(c, workload, numeric=numeric, admit=not undo and "worker" in dispatch)
            except Refused as exc:
                if numeric and exc.outcome == "NOT_APPLIED":
                    raise
                raise Uncertain("baseline probe failed") from exc
        out["before"] = base
        point = getattr(c, "full_points", {}).get(old)
        if point:
            if not _same(point["after"], base):
                if not undo:
                    raise Uncertain("previous FULL sample drifted")
                out["drift_before_rollback"] = True
            expected = point["before"] if undo else base
        elif undo and getattr(c, "restart_target", None) is not None:
            expected = c.golden
            out["drift_before_rollback"] = not _same(c.restart_target, base)
        else:
            expected = _golden(c, base, undo, out)
        if numeric:
            # _golden has checked the previous digest. Only this transaction's
            # freeze operation identifies the ephemeral local FP32 arrays.
            expected = base
        approved_graph = bool(approval and approval.get("graph_extension"))
        if approved_graph or graph_hint:
            # A pinned target already tells us which extra requests to run. Take
            # the old result up front, without a discovery capture and abort.
            if approved_graph:
                target = verification_plan(c, approval["evidence"], settings)
                _require(not graph_hint and set(workload.waves) <= set(target.waves),
                         "cold target is missing baseline requests")
                initial_waves = extra_waves = target.waves
            else:
                extra_waves = graph_hint.waves
            workload = verification_plan(c, graph, settings, extra=extra_waves)
            base = expected = out["before"] = await verify(c, workload, admit=True)
        wanted = approval["evidence"]["canary"] if approval else expected
        if definitions:
            restore_to = "previous" if len(program.code_stack) > 1 else "startup"
            out["validation"] = {"basis": restore_to if undo else "cold_target" if approval else "unchanged_baseline",
                                 "snapshot": spec["site"].split(".")[1],
                                 "pin": approval["pin"] if approval else None}
            if approval:
                out["validation"]["reference"] = approval["evidence"]
        out["timings"]["baseline"] = tick()-start
        if undo and "worker" in dispatch:
            # Rollback has its own transaction ID. Only the outgoing revision
            # identifies the loads to retire, and a rank can own no private code.
            retiring = [{"rank": w["rank"], "tx": tx} for w in before
                        if (tx := w.get("programs", {}).get("active_tx"))]
            if retiring:
                out["retiring"] = retiring
        if not undo and "worker" in dispatch:
            # The existing baseline score barrier drains all ranks after the last
            # inference and before prepare can consume a permanent Host slot.
            admit(out, base.pop("resource_budget"), data["tx"])

    async def phase(action):
        progress.mark(c, action)
        t = tick()
        try:
            # Each role owns its epoch, but all acknowledge one tx and revision.
            # No inference is allowed between roles, even for verification.
            groups = {}
            failed = {}
            for role, call in dispatch.items():
                payload = {**data, "epoch": programs[role].code_epoch}
                try:
                    groups[role] = await call(c, action, payload)
                except Exception as exc:
                    if action != "abort":
                        raise
                    failed[role] = type(exc).__name__
            if action == "abort":
                out["aborted"] = {role: [{k: r[k] for k in ("rank", "pid", "stage", "epoch", "lineage", "programs")
                                          if k in r}
                                         for r in rows] for role, rows in groups.items()}
                if failed:
                    out["abort_errors"] = failed
                    raise Uncertain("cannot verify abort on " + ", ".join(failed))
            return groups
        finally:
            out["timings"][action] = tick()-t

    branches = None
    try:
        await trial_state.reset(c, "before_undo" if undo else "before_install")
        prepared = await phase("prepare")
        plans = {role: rows[0]["plan"] for role, rows in prepared.items()}
        digest = next(iter(prepared.values()))[0]["digest"]
        for role, rows in prepared.items():
            proposal = plans[role]
            _require(all(p["digest"] == digest and p["plan"] == proposal for p in rows),
                     "candidate identity or plan mismatch")
            _require({k: proposal[k] for k in ("kind", "site", "variant", "targets") if k in proposal} == spec,
                     "participant prepared a different change scope")
        if undo:
            prior = program.code_stack[-2] if len(program.code_stack) > 1 else "base"
            _require(program.code_stack and digest == prior, "wrong parent publication")
        plan = _combined_plan(owner, plans)
        if use_light and not undo:
            fields = ("site", "kind", "variant", "recapture", "targets", "capture_targets", "capture_owners", "decode_layers", "levels", "owner")
            if any(out["plan"].get(k) != plan.get(k) for k in fields):
                raise Refused("prepared scope differs from LIGHT request plan", outcome="NOT_APPLIED")
        if use_light:
            run.freeze(prepared)
        out["plan"] = actions(plan) if use_light else plan
        _graph_scope(c, before, spec=spec, plan=plan)
        # Obtain the extra baseline before replacing the driver. Only use
        # it when the actual new graph inventory requires a wider workload.
        preview = None
        if (data.get("first_wave") and not graph_hint and plan.get("recapture")
                and CAPTURE_DRIVER in plan.get("capture_targets", ()) and not plan.get("capture_owners")):
            preview = workload.preview(prepared["worker"])
            if preview:
                preview_base = await verify(c, preview)
        if data.get("first_wave") and any(r.get("expanded_first_wave") for r in prepared["worker"]):
            from .activation import first_wave
            hints = [r.get("probe_candidates", []) for r in prepared["worker"]]
            _require(all(r.get("expanded_first_wave") for r in prepared["worker"])
                     and all(h == hints[0] for h in hints) and first_wave(hints[0]) == plan.get("probe_rows"),
                     "inconsistent runtime inputs")
            out["first_wave"] = hints[0]
        if any(p.get("graph_admission") for p in prepared.get("worker", ())):
            out["graph_admission"] = [p.get("graph_admission") for p in prepared["worker"]]
        if (data.get("trial_graphs") and plan.get("recapture") and prepared.get("worker")
                and CAPTURE_DRIVER not in plan.get("capture_targets", ())
                and all(p.get("retainable") is True for p in prepared["worker"])):
            data["retain"] = True
            out["trial_graphs"] = data["tx"]
        if not use_light and plan.get("probe_rows") and not approval and getattr(c, "restart_target", None) is None:
            limit = _probe_limit(c)
            _require(limit > 0, "insufficient token budget for branch probes")
            branches = out["branches"] = {"rows": sorted({min(n, limit) for n in plan["probe_rows"]})}
            branches.update({k: True for k in SAMPLING_PROBES if plan.get(k)})
            if out.get("compare_only") and not undo:
                branches["compare_only"] = True
            if plan["probe_rows"][-1] > limit:
                branches["limit"] = limit
            if immediate and immediate.get("branches"):
                _require(all(branches.get(k) == immediate["branches"].get(k)
                             for k in ("rows", "limit", *SAMPLING_PROBES)),
                         "branch probe budget changed")
                branches["before"] = immediate["branches"]["unwrapped"]
                if immediate.get("compare_only"):
                    branches["restore_target"] = immediate["branches"]["before"]
                if immediate["branches"].get("execution", {}).get("unwrapped"):
                    branches["execution"] = {"before": immediate["branches"]["execution"]["unwrapped"]}
            else:
                await _branch_probe(c, branches, "before")
        c.journal.record("prepared", out["request_id"], digest=digest,
                         ranks=sum(map(len, prepared.values())), tx=data["tx"],
                         owners={role: len(rows) for role, rows in prepared.items()})
        data["installing"] = True
        await phase("install")
        data["building"] = True
        built = await phase("rebuild")
        candidate_workload = workload
        fresh = built.get("worker", ())
        changed = any(w["graph"].get("descriptors") != graph.get("descriptors")
                      or plan.get("recapture") and w["graph"].get("plan_change") for w in fresh)
        if approved_graph:
            from ..managed.restart_reference import matches_graph_target
            _require(changed and matches_graph_target(approval["evidence"], fresh),
                     "recaptured graph does not match the approved cold target")
        if changed or graph_hint:
            _require(not use_light, "changed graph inventory requires a new verification plan")
            transitions = [plan_transition(a["graph"], w["graph"]) for a, w in zip(before, fresh)]
            _require(c.managed and definitions and owner == "worker"
                     and (not approval or approved_graph)
                     and (undo or not getattr(c, "restart_target", None)) and changed and plan["recapture"]
                     and CAPTURE_DRIVER in plan.get("capture_targets", ()) and not plan.get("capture_owners")
                     and len(fresh) == len(before) and all(not w.get("compiled") for w in fresh)
                     and transitions[0] and all(t == transitions[0] for t in transitions)
                     and (not graph_hint or graph_hint.transition == transitions[0]),
                     "graph dispatch plan changed unexpectedly or differs across ranks")
            if any(a["resources"] != w["resources"] for a, w in zip(before, fresh)):
                raise Uncertain("graph planning changed protected worker resources")
            expected_workers = _stable(fresh)
            if undo:
                frame = getattr(c, "_graph_frames", {}).get(old)
                _require(frame and frame[0] == expected_workers, "previous graph plan not restored")
            candidate_workload = verification_plan(c, fresh[0]["graph"], settings, extra=workload.waves)
            if (preview and candidate_workload.waves != workload.waves
                    and set(candidate_workload.waves) <= set(preview.waves)):
                out["previewed_waves"] = sorted(set(preview.waves) - set(workload.waves))
                workload, initial_waves = preview, preview.waves
                base = expected = wanted = out["before"] = preview_base
                candidate_workload = candidate_workload.including(preview.waves)
            if candidate_workload.waves != workload.waves:
                _require(not undo and not graph_hint and not approval, "unstable graph verification workload")
                raise _ExpandGraphs(transitions[0], candidate_workload.waves)
            out["graph_transition"] = {
                "before": transitions[0][0], "after": transitions[0][1],
                "dispatch": transitions[0][2], "prior_dispatch": transitions[0][3],
                "previous": {k: graph[k] for k in ("shapes", "kind", "descriptors", "owners")},
                "generations": [a["graph"]["rebuilds"] for a in before],
                "initial_waves": list(initial_waves), "waves": list(workload.waves),
            }
        check(built, "built", digest)
        if use_light:
            try:
                await run.run(plans, digest, built, phase, check)
                if undo and published_receipt is not None:
                    from ..verifier.application import reverses
                    _require(reverses(out, published_receipt), "rollback differs from pinned publication")
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
                raise Refused("invalid LIGHT evidence: " + str(exc), outcome="NOT_APPLIED") from exc
        else:
            instrumented = not undo and plan["kind"] in ("python", "triton") and "L3" not in plan["levels"]
            session = None
            if instrumented and not scoped_dispatch(plan):
                try:
                    # Explicit L0 coverage spans both windows. Attribute them
                    # independently below, including zero hits in either.
                    sample = workload.waves
                    custom = work.checks["id"] if work else None
                    if work and work.coverage:
                        sample = {"canary": sample, "workload": custom}
                        custom = None
                    session = verification.Session(data["tx"], old, digest, plans, initial, built, sample,
                                                   custom=custom, started=started)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    raise Refused("incomplete verifier plan: " + str(exc)) from exc
            start = tick()
            await _branch_probe(c, branches, "after")
            progress.mark(c, "verify_candidate")
            await trial_state.reset(c, "restored_canary" if undo else "candidate_canary")
            graph_evidence = {}
            if numeric:
                got = await verify(c, candidate_workload, graph_evidence=graph_evidence, numeric={**numeric, "compare": True})
            else:
                got = await verify(c, candidate_workload, graph_evidence=graph_evidence)
            out["after"] = got
            out["timings"]["verify"] = tick()-start
            if not definitions:
                out["validation"] = {"basis": "startup" if undo and len(c.code_stack) == 1 else "unchanged_baseline"}
            out["validation"].update(matches_baseline=_same(expected, got),
                                     matches_target=_same(wanted, got) if approval else None)
            if numeric:
                from ..verifier.accuracy import compare_sample
                quality = compare_sample(wanted, got, policy)
                out["validation"].update(matches_baseline=quality["status"] == "PASS", accuracy=quality,
                                         exact_match=quality["exact_match"])
                _require(quality["status"] == "PASS", quality["reason"], outcome="ACCURACY_FAILED")
            else:
                _require(_same(wanted, got), "canary tokens, probabilities or full logits differ", outcome="ACCURACY_FAILED")
            prior = None
            if work and (definitions or instrumented) and not undo:
                # Exercise branches missing from fixed canaries before inspecting
                # counters. The timed run after sealing never includes probes.
                start = tick()
                prior = {role: await call(c, "status") for role, call in dispatch.items()}
                check(prior, "built", digest)
                if work.coverage:
                    out["timings"]["coverage_read"] = tick() - start
                    out["phase_coverage"] = {"status": "UNKNOWN"}
                try:
                    await trial_state.reset(c, "instrumented")
                    await work.sample(c, "instrumented")
                except Refused:
                    # Preserve the established failure field. No unwrapped run
                    # takes place if the instrumented candidate already failed.
                    work.checks["candidate"] = {**work.checks["instrumented"], "phase": "instrumented"}
                    raise
            controls = [r.get("device_controls") for r in prepared.get("worker", [])]
            if any(controls):
                from .device_probe import verified as device_verified
                _require(data.get("device_controls") and all(x == controls[0] for x in controls),
                         "direct verification capability differs across ranks")
                snapshot = await phase("exercise")
                scopes = [sorted(w["active"]["stats"].get("device_checks", {})) for w in snapshot["worker"]]
                _require(all(row == scopes[0] for row in scopes), "service path differs across ranks")
                if scopes[0]:
                    _require(all(device_verified(w["active"]["stats"], w["receivers"], scopes[0], sealed=False)
                                 for w in snapshot["worker"]), "unverified direct operator execution")
                    out["operator_only"] = scopes[0]
            else:
                snapshot = {role: await call(c, "status") for role, call in dispatch.items()}
            check(snapshot, "built", digest)
            if prior is not None and work.coverage:
                from .coverage import collect
                out["phase_coverage"] = collect(out, spec, built, prior, snapshot)
                if work.coverage == "diff":
                    from .diff_coverage import collect_points
                    out["diff_coverage"] = collect_points(out["phase_coverage"], prepared, built, prior, snapshot)
            if session:
                try:
                    reference = {**wanted, "basis": "approved_cold_digest"} if approval else wanted
                    report = out["verification"] = session.check(snapshot, reference, {**got, **graph_evidence}, prior)
                except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                    raise Refused("invalid execution evidence: " + str(exc), outcome="NOT_HIT") from exc
            judge_started = tx_metrics.clock()
            skipped = ()
            if (c.managed and definitions and owner == "worker" and not undo and not approval
                    and not getattr(c, "restart_target", None) and "link_revision" in plan["actions"]):
                from .branch_calls import skipped_on_all
                try:
                    skipped = skipped_on_all(snapshot["worker"])
                except ValueError as exc:
                    raise Refused(str(exc), outcome="DISPATCH_MISMATCH") from exc
            try:
                for role in dispatch:
                    _check_execution(initial[role], built[role], snapshot[role], plans[role], role == "engine", undo,
                                     skipped=skipped)
            except Refused as miss:
                if miss.outcome == "NOT_HIT" and not undo and owner == "worker":
                    from .activation import dispatch_sample
                    if observed := dispatch_sample(snapshot["worker"]):
                        out["dispatch_sample"] = observed
                    from .extensions import binding_evidence
                    if bindings := binding_evidence(snapshot["worker"]):
                        out["native_observation"] = bindings
                if (miss.outcome == "NOT_HIT" and c.managed and definitions and not undo
                        and owner == "worker" and not approval and reject_rank is None
                        and getattr(c, "restart_target", None) is None):
                    from .activation import expansion
                    choice = expansion(snapshot["worker"], prepared["worker"], plan.get("probe_rows", ()),
                                       _probe_limit(c), skipped=skipped)
                    if choice:
                        raise _Unexercised(miss, *choice) from miss
                raise
            if session:
                _require(report["status"] == "PASS", "verification failed: " + str(report["first_failure"]), outcome="NOT_HIT")
            out["judge_ns"] = tx_metrics.clock() - judge_started
            if not undo and (definitions or instrumented):
                sealed = await phase("seal")
                check(sealed, "built", digest)
                if out.get("operator_only"):
                    _require(all(device_verified(w["active"]["stats"], w["receivers"],
                                                 out["operator_only"], sealed=True) for w in sealed["worker"]),
                             "unverified direct operator after removing probes")
                _require(all(w["active"]["stats"].get("sealed") is True for rows in sealed.values() for w in rows),
                         "temporary receiver probes are still installed")
                if "link_revision" in plan["actions"]:
                    _require(all(w["active"]["stats"]["joint"]["probes"] == 0 for w in sealed["worker"]),
                             "a temporary declaration probe remains installed")
                progress.mark(c, "verify_unwrapped")
                await trial_state.reset(c, "unwrapped")
                await _branch_probe(c, branches, "unwrapped")
                if skipped:
                    out["unexercised"] = skipped
                out["unwrapped"] = await verify(c, candidate_workload)
                _require(_same(got, out["unwrapped"]), "removing receiver probes changed the result")
                if session:
                    try:
                        verification.finish(report, sealed, out["unwrapped"], got)
                    except ValueError as exc:
                        raise Refused(str(exc)) from exc
                    _require(time.monotonic() - started <= session.plan.budget.seconds, "verification time budget exceeded")
    except Refused as exc:
        progress.remember_error(c, exc)
        try:
            expected_workers = c.baseline
            c.journal.record("abort", out["request_id"], tx=data["tx"], digest=old)
            restored = await phase("abort")
            check(restored, "clean", old)
            if not use_light and undo and definitions and data.get("building") and plan["recapture"]:
                out["recovery_capture"] = []
                for a, w in zip(before, restored["worker"]):
                    stats = w["active"]["stats"]
                    joint = stats.get("joint", {})
                    graph, records = w["graph"], w["recordings"] or {}
                    if (not stats["sealed"] or not stats["current"] or stats["errors"] or joint.get("probes")
                            or not graph["ready"] or graph["rebuilds"] <= a["graph"]["rebuilds"]
                            or not capture_ok(w, local_targets(plan["targets"], False),
                                              capture_keys(graph, plan.get("capture_owners")),
                                              set(plan.get("capture_targets", plan["targets"])),
                                              aot="recompile_aot" in plan["actions"])):
                        raise Uncertain("cannot verify the recovered graph")
                    out["recovery_capture"].append({
                        "rank": w["rank"], "epoch": w["epoch"], "rebuilds": graph["rebuilds"],
                        "recordings": records, "joint": joint.get("recordings", {}), "sealed": True,
                    })
            if c.managed and any(p["lineage"] != program.code_stack for rows in restored.values() for p in rows):
                raise Uncertain("parent lineage not restored")
            if use_light:
                requirements = plans if "plans" in locals() else {role: {"recapture": False} for role in dispatch}
                await run.recover(requirements, restored, phase, check)
            else:
                await trial_state.reset(c, "abort_canary")
                if branches and "before" in branches:
                    await _branch_probe(c, branches, "restored")
                out["restored"] = await verify(c, workload)
                _healthy(c, await ranks(c, "status"))
        except Refused as failure:
            raise Uncertain("cannot verify recovery") from failure
        if not use_light and (not _same(base if undo else expected, out["restored"]) or out.get("drift_before_rollback")):
            raise Uncertain("failed restoration check") from exc
        if spec["kind"] in ("python", "triton"):
            verification.reject(out, exc, restored=True)
            out["verification"].update(active_version=old, clean=True)
        raise
    await _confirm_drain(c)
    c.journal.record("commit", out["request_id"], tx=data["tx"], digest=digest,
                     **({"verification": "LIGHT", "recovery_point": run.point.record(),
                         "proof_id": out["verification"]["proof_id"]} if use_light else
                        {"output": got["output"], "logits": got["logits"]}))
    if candidate is not None:
        candidate.decision = "commit"
    if definitions and not undo and c.history and getattr(c, "history_policy", None) == "single":
        data["retire_after_commit"] = True
    result = await phase("commit")
    check(result, "clean", digest, committed=True)
    if changed:
        if undo:
            c.baseline, c.golden, c._graph_waves = c._graph_frames.pop(old)
        else:
            if not hasattr(c, "_graph_frames"):
                c._graph_frames = {}
            c._graph_frames[digest] = c.baseline, c.golden, getattr(c, "_graph_waves", ())
            c.baseline, c.golden, c._graph_waves = expected_workers, expected, workload.waves
    for state in programs.values():
        state.code_epoch += 1
        state.active_digest = digest
        if undo:
            state.code_stack.pop()
        else:
            state.code_stack.append(digest)
    if use_light:
        run.committed(result)
    elif numeric:
        # Keep exact before/after identities, never the FP32 reference arrays.
        c.full_points[digest] = {side: {k: out[side][k] for k in ("output", "logits", "tokens", "sample_scores")}
                                 for side in ("before", "after")}
    elif undo and getattr(c, "full_points", None):
        c.full_points.pop(old, None)
    if definitions:
        c.restart_target = approval["evidence"]["canary"] if approval else None
    if "engine" in result:
        if any(p["lineage"] != program.code_stack for p in result["engine"]):
            raise Uncertain("scheduler commit lineage mismatch")
        out["engines"] = result["engine"]
    if "worker" in result:
        result = result["worker"]
    else:
        result = await ranks(c, "status")
        if any(w["graph"]["rebuilds"] != a["graph"]["rebuilds"] for w, a in zip(result, before)):
            raise Uncertain("scheduler change invalidated a Worker graph")
    if c.managed:
        _healthy(c, result)
    c.committed_tx = data["tx"] if data.get("retire_after_commit") else None
    out["workers"] = result
    if "verification" in out:
        out["verification"]["active_version"] = digest
    out["resource_delta"] = _resource_delta(before, result)


def _limits(state):
    return {k: state[k] for k in (*_BASIC, _THRESHOLD) if k in state}


async def _verify_limits(c, prior, target):
    """Use the same workload across a boundary even when the actual batching changes."""
    waves = []
    capacity = c.client.vllm_config.model_config.max_model_len
    if prior["max_num_active_reqs"] != target["max_num_active_reqs"]:
        n = max(prior["max_num_active_reqs"], target["max_num_active_reqs"])
        # For large startup capacities test one request above the lower
        # boundary, exercising both policies with the same bounded wave.
        if n > 32:
            n = min(prior["max_num_active_reqs"], target["max_num_active_reqs"]) + 1
        _require(n <= 256 and capacity >= 67, "unverified concurrent workload size")
        waves.append([[111 + 9*j + k for k in range(61)] for j in range(n)])
    if prior["max_num_scheduled_tokens"] != target["max_num_scheduled_tokens"]:
        low, high = sorted((prior["max_num_scheduled_tokens"], target["max_num_scheduled_tokens"]))
        token_length = min(capacity-6, max(low+1, 1377), high)
        _require(low < token_length <= 8192, "cannot verify a changed chunk boundary")
        rng = random.Random(1729)
        waves.append([[rng.randrange(101, 20000) for _ in range(token_length)]])
    threshold = prior.get(_THRESHOLD, 0) != target.get(_THRESHOLD, 0)
    if threshold:
        high = max(prior[_THRESHOLD], target[_THRESHOLD])
        length = min(capacity-6, prior["max_num_scheduled_tokens"], target["max_num_scheduled_tokens"],
                     8192, max(high+1, 1377))
        _require(length > high and min(prior["max_num_active_reqs"], target["max_num_active_reqs"]) >= 2,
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
    expected_tokens = sum(len(prompt)+5 for wave in waves for prompt in wave)
    observations = state.get("per_core_metrics", [state["metrics"]])
    for metrics in observations:
        if (metrics["observation_errors"] or metrics["limit_violations"]
                or not metrics["steps"] or metrics["total_scheduled_tokens"] != expected_tokens
                or any(state[k] != start[k] for k in ("depth", "epoch", *prior))):
            raise Uncertain("scheduler evidence invalid")
        if prior["max_num_active_reqs"] != target["max_num_active_reqs"]:
            _require(metrics["peak_active_reqs"] == min(n, start["max_num_active_reqs"]),
                     "probe did not exercise admission limit")
        if prior["max_num_scheduled_tokens"] != target["max_num_scheduled_tokens"]:
            # A simultaneous prefill cap may split the contended wave. The
            # single-request wave still has to cross the lower token budget.
            budget = start["max_num_scheduled_tokens"]
            peak = metrics["peak_scheduled_tokens"]
            upper = min(budget, max(sum(map(len, wave)) for wave in waves))
            _require(min(budget, token_length) <= peak <= upper if threshold else peak == upper,
                     "probe did not exercise token limit")
        if threshold:
            cap = start[_THRESHOLD]
            _require(metrics["peak_contended_prefill_tokens"] == (cap or length)
                     and not metrics["prefill_limit_violations"] and (not cap or metrics["prefill_limit_hits"]),
                     "contended prefill threshold not observed")
    # A different batch layout makes a single hash over all logits incomparable.
    # Compare sampled tokens, ranks and top logprobs by original request instead.
    return {"output": _digest(outputs), "logits": [], "waves": [_digest(w) for w in outputs],
            "tokens": [[_digest(item[0]) for item in w] for w in outputs], "metrics": observations[0],
            "per_core_metrics": observations}


async def _change_limits(c, spec, undo, settings, out):
    before = await ranks(c, "status")
    _healthy(c, before)
    _graph_scope(c, before)
    current = _limits(settings)
    if c.startup_settings is None:
        c.startup_settings = current
    target = c.startup_settings if undo else {**current, **spec["limits"]}
    prior, desired = (target, current) if undo else (current, target)
    progress.mark(c, "verify_original_limits")
    original = await _verify_limits(c, prior, desired)
    out["before"] = original
    request = {} if undo else spec["limits"]
    c.journal.record("limits_trial", out["request_id"], target=target)
    progress.mark(c, "update_limits")
    state = await sched(c, "rollback" if undo else "apply",
                        expected_epoch=settings["epoch"], **request)
    if (_limits(state) != target or state["epoch"] != settings["epoch"]+1
            or state["depth"] != int(not undo)):
        raise Uncertain("unexpected scheduler acknowledgment")
    try:
        progress.mark(c, "verify_updated_limits")
        out["after"] = trial = await _verify_limits(c, prior, desired)
        baseline = c.limit_reference if undo else original
        matches = _same(trial, baseline)
        out["matches_reference"] = matches
        out["policy"] = "restore-startup" if undo else "unchanged"
        if not matches:
            replicas = getattr(getattr(c, "group", None), "dp", 1)
            out["limit_difference"] = {
                "baseline": "startup" if undo else "pre_change",
                **limit_difference(baseline, trial, replicas),
            }
        if not undo and not matches and (c.limit_pins or c.limit_store) and not getattr(c, "group", None):
            evidence = reference(c, before, prior, desired, trial)
            out["reference_status"] = approval(c, evidence["pin"])
            if out["reference_status"] == "APPROVED":
                out.update(policy="approved-cold-target", reference_pin=evidence["pin"])
                matches = True
        _require(matches, "changed scheduling alters reference answers or probabilities", outcome="ACCURACY_FAILED")
    except Refused as exc:
        progress.remember_error(c, exc)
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
    out["resource_delta"] = _resource_delta(before, after)


async def _release(c):
    """Keep admission closed until both the client and EngineCore confirm resume."""
    progress.mark(c, "resume", phase="release")
    if os.getenv("ASCEND_HOTRELOAD_SESSION"):
        try:
            await sched(c, "end_verification")
        except Refused as exc:
            raise Uncertain("could not release scheduler instrumentation") from exc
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
    c.gate_closed_ns = tx_metrics.clock()
    try:
        await asyncio.wait_for(c.gate.idle.wait(), 60)
    except asyncio.TimeoutError:
        c.gate.open = True
        raise Refused("client drain timeout") from None
    if getattr(c, "managed", False):
        from ..managed.profile import lifecycle_blocker
        blocked = await lifecycle_blocker(c.client)
        if blocked:
            c.gate.open = True
            raise Refused("BUSY: " + blocked)
    if await asyncio.wait_for(c.client.is_paused(), timeout=30):
        c.gate.open = True
        raise Refused("another owner paused the engine")
    return await pause(c, starting=True)


async def _calibrate(c, body, *, on_busy="drain"):
    _require(c.profile and not c.history and not c.epoch and not c.code_epoch,
             "calibrate only an unchanged cold deployment with a profile ID")
    prior = body.get("prior")
    _require(set(body) == {"prior"} and valid_prior(prior), "provide exact prior limits")
    progress.mark(c, "check_cold_limits", phase="reference")
    settings = await sched(c)
    target = _limits(settings)
    if _THRESHOLD in target:
        prior = {_THRESHOLD: target[_THRESHOLD], **prior}
    _require(settings["epoch"] == 0 and prior != target and prior.keys() == target.keys(),
             "require distinct cold target and prior")
    if on_busy == "refuse" and (c.gate.requests or getattr(c.client, "get_num_unfinished_requests", lambda: 0)()):
        raise Refused("BUSY: service has outstanding requests")
    progress.mark(c, "drain", phase="admission")
    drained = await _drain(c)
    try:
        _require(drained["epoch"] == 0 and _limits(drained) == target, "cold limits changed while draining")
        workers = await ranks(c, "status")
        _healthy(c, workers)
        _graph_scope(c, workers)
        progress.mark(c, "first_sample", phase="reference")
        first = await _verify_limits(c, prior, target)
        progress.mark(c, "repeat_sample")
        repeat = await _verify_limits(c, prior, target)
        _require(_same(first, repeat), "unstable cold target")
        _healthy(c, await ranks(c, "status"))
        await _confirm_drain(c)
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


def _probe_limit(c):
    return min(2048, c.client.vllm_config.model_config.max_model_len - 3,
               (getattr(c, "scheduler_state", None) or {}).get("max_num_scheduled_tokens", 2048))


async def _activate(c, spec, undo, reject_rank, out, immediate, work, *, settings=None, trial=False):
    """Keep one admission fence, one request identity and at most three transactions."""
    rows = None
    graph_hint = None
    if (not undo and reject_rank is None and getattr(c, "managed", False) and getattr(c, "receipts", None)
            and spec.get("site", "").startswith("definitions.") and "plan" in out
            and out["plan"].get("owner", "worker") == "worker" and getattr(c, "restart_target", None) is None):
        from .activation import learned
        hint = learned(c.receipts, out["plan"], c.code_stack, _probe_limit(c))
        if hint:
            rows = hint["probe_rows"]
            out["reused_inputs"] = hint
    for attempt in range(1, 4):
        stage = dict(out, timings={})
        if out.get("compare_only"):
            stage["compare_only"] = True
        start = time.perf_counter()
        try:
            await _change_code(c, spec, undo, reject_rank, stage, immediate=immediate, work=work,
                               probe_rows=rows, trial=trial and out.get("graph_scope") != "rebuild",
                               graph_hint=graph_hint, settings=settings)
            return
        except (_ExpandGraphs, _Unexercised) as exc:
            # One attempt budget and one recovery barrier for both kinds of
            # coverage expansion. Never replay an unchanged failed workload.
            graph = isinstance(exc, _ExpandGraphs)
            previous = stage.get("plan", {}).get("probe_rows", rows or ())
            if (attempt >= 3 or not stage.get("before") or not stage.get("restored")
                    or not stage.get("aborted") or (graph and (graph_hint or not exc.waves))
                    or (not graph and not set(previous) < set(exc.rows))
                    or not _same(stage["before"], stage["restored"])):
                raise
            await _confirm_drain(c)
            proof = {"attempt": attempt, "aborted": stage["aborted"],
                     "before": {k: stage["before"][k] for k in ("output", "logits")},
                     "restored": {k: stage["restored"][k] for k in ("output", "logits")},
                     "seconds": round(time.perf_counter() - start, 5)}
            if graph:
                graph_hint = exc.with_traceback(None)
                out["graph_expansion"] = proof
            else:
                rows = exc.rows
                if stage.get("first_wave"):
                    out["first_wave"] = stage["first_wave"]
                out.setdefault("retries", []).append({
                    **proof, "outcome": "NOT_HIT", "missing": exc.missing,
                    "activation_tx": stage.get("activation_tx"), "probe_rows": rows})
            progress.mark(c, "expand_graph_coverage" if graph else "expand_coverage", phase="candidate")
            stage = {}
        finally:
            out["timings"].update(stage.pop("timings", {}))
            out.update(stage)


async def _transition(c, spec, undo, reject_rank, out, settings, *, immediate=None, work=None, trial=False):
    """One verified transition with admission owned by the enclosing operation."""
    progress.mark(c, "inspect", phase="restore" if undo else "candidate")
    if spec["kind"] == "batch":
        from . import batch
        await batch.change(c, spec, undo, out, immediate=immediate)
    elif spec["kind"] == "scheduler":
        if quota_control.FIELD in spec["limits"]:
            await quota_control.change(c, spec, undo, settings, out)
        else:
            await _change_limits(c, spec, undo, settings, out)
    elif spec["site"] == schedule_control.SITE:
        await schedule_control.change(c, spec, undo, settings, out)
    elif spec["site"].startswith("api."):
        await host.change(c, spec, undo, out)
    else:
        await _activate(c, spec, undo, reject_rank, out, immediate, work, settings=settings, trial=trial)
    await _confirm_drain(c)


@tx_metrics.scope
async def _change(c, spec, undo, reject_rank, out, *, trial=False, on_busy="drain", benchmark=0, ref=None, work=None):
    # In this event loop the check and closing admission have no intervening await.
    if on_busy == "refuse" and (c.gate.requests or getattr(c.client, "get_num_unfinished_requests", lambda: 0)()):
        raise Refused("BUSY: service has outstanding requests")
    from .definition_history import protect
    protect(c)
    if not undo and (spec["kind"] in ("python", "triton") or spec["kind"] == "batch"
                     and any(entry["kind"] in ("python", "triton") for entry in spec["changes"])):
        from ..verifier import workloads
        from ..verifier.planning import mode
        try:
            c.light_index = workloads.index(c) if not getattr(c, "_candidate", None) and mode() == "LIGHT" else ()
        except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
            raise Refused("invalid LIGHT request index: " + str(exc)) from exc
    progress.mark(c, "drain", phase="admission")
    fenced_at = time.perf_counter()

    def reopen():
        c.gate.open = True
        out["admission_closed_ns"] = tx_metrics.clock() - c.gate_closed_ns
        out["executor_fence_s"] = time.perf_counter() - fenced_at

    settings = await _drain(c)
    c.journal.record("begin", out["request_id"], spec=spec, undo=undo, epoch=c.epoch)
    out["timings"]["drain"] = time.perf_counter()-out.pop("_start")
    out["prefix_cache_invalidated"] = bool(c.client.vllm_config.cache_config.enable_prefix_caching)
    verified_prior = False
    workload_prior = False
    paired = getattr(c, "pair_probe", None)
    paired_prior = False
    try:
        if (trial or getattr(c, "_candidate", None)) and not undo and getattr(c, "managed", False):
            await trial_state.begin(c, spec, out)
        if (undo or getattr(c, "_candidate", None)) and getattr(c, "managed", False) and getattr(c, "history", None):
            await trial_state.reopen(c, out)
        if ref is not None:
            from ..managed.reference import probe
            if not undo:
                verified_prior = await probe(c, ref, out, "before")
                _require(verified_prior, "baseline probabilities fail the stock reference")
        if paired and not undo:
            paired_prior = await paired.probe(out, "before")
            _require(paired_prior, "P/D baseline lacks a verified transfer")
        if work and not undo:
            if verified_prior:
                await trial_state.reset(c, "before_workload")
            original = await work.sample(c, "before", benchmark)
            workload_prior = True
        elif benchmark:
            from ..managed.evaluator import evaluate, measure
            progress.mark(c, "baseline", phase="benchmark")
            try:
                original = await measure(c, benchmark)
            except (RuntimeError, ValueError, asyncio.TimeoutError) as exc:
                await _confirm_drain(c)
                raise Refused("could not benchmark the original engine") from exc
            _require(original["stable_output"], "unstable benchmark baseline")
        await _transition(c, spec, undo, reject_rank, out, settings, work=work, trial=trial)
    except Refused as exc:
        if undo and "restored" not in out:
            raise Uncertain("rollback rejected without verified recovery") from exc
        progress.remember_error(c, exc)
        if verified_prior:
            await trial_state.reset(c, "abort_reference")
            await probe(c, ref, out, "restored")
        if workload_prior:
            await trial_state.reset(c, "abort_workload")
            await work.sample(c, "restored")
        if paired_prior:
            await paired.probe(out, "restored")
        _healthy(c, await ranks(c, "status"))
        await _confirm_drain(c)
        await trial_state.reset(c, "abort_final", finish=True)
        if ("restored" in out and (getattr(c, "_candidate", None)
                                   or getattr(c, "_tool_reverse", None) == out["request_id"])):
            from ..verifier.application import confirm_recovery
            if not confirm_recovery(out):
                raise Uncertain("restoration proof is incomplete before admission") from exc
        c.journal.record("rejected", out["request_id"], epoch=c.epoch)
        await _release(c)
        if "restored" in out and (getattr(c, "_tool_reverse", None) == out["request_id"]
                                  or getattr(getattr(c, "_candidate", None), "command", None) == "commit"):
            # A failed commit/reverse may have rebuilt the serving graphs. Keep
            # the restored version fenced until its proof is durable as well.
            from .release_barrier import hold
            hold(c, out, fenced_at, recovery=True)
        else:
            reopen()
        if not undo and "restored" in out:
            out["baseline_restored"] = True
        raise
    rejected = False
    pair_rejected = False
    workload_failure = None
    if ref is not None:
        if undo:
            await probe(c, ref, out, "restored")
        else:
            await trial_state.reset(c, "candidate_reference")
            rejected = not await probe(c, ref, out, "candidate")
    if paired:
        if undo:
            await paired.probe(out, "restored")
        elif not rejected:
            pair_rejected = rejected = not await paired.probe(out, "candidate")
    if work:
        if undo:
            await work.sample(c, "restored")
        elif not rejected:
            try:
                await trial_state.reset(c, "candidate_workload")
                candidate = await work.sample(c, "candidate", benchmark)
            except Refused as exc:
                progress.remember_error(c, exc)
                workload_failure, rejected = exc, True
    if trial or rejected:
        # Never open the ingress between A -> B and B -> A. Physical worker and
        # scheduler generations may advance twice. The published epoch must not.
        rid = out["request_id"]
        measurement_error = None
        if benchmark and not rejected and not work:
            try:
                progress.mark(c, "candidate", phase="benchmark")
                await trial_state.reset(c, "candidate_benchmark")
                candidate = await measure(c, benchmark)
            except Uncertain:
                raise
            except (Exception, asyncio.CancelledError) as exc:
                # Even if measuring B fails, undo it if the engine is demonstrably
                # drained. An unconfirmed drain must never reopen admission.
                progress.remember_error(c, exc)
                await _confirm_drain(c)
                measurement_error = type(exc).__name__
        c.journal.record("gate_restore" if rejected else "trial_restore", rid, epoch=c.epoch)
        restore = {"request_id": rid, "timings": {}}
        try:
            immediate = (trial and not (benchmark or ref or paired or work) and "unwrapped" in out
                         and spec.get("site", "").startswith("definitions."))
            immediate = immediate or (trial and (out.get("verification", {}).get("mode") == "LIGHT"
                                                  or spec["kind"] == "batch"))
            await _transition(c, spec, True, None, restore, await sched(c), immediate=out if immediate else None)
            _healthy(c, await ranks(c, "status"))
        except Refused as exc:
            raise Uncertain("cannot prove restoration after trial") from exc
        out["restoration"] = restore
        if ref is not None:
            await trial_state.reset(c, "restored_reference")
            await probe(c, ref, out, "restored")
        if paired:
            await paired.probe(out, "restored")
        if work:
            await trial_state.reset(c, "restored_workload")
            reverted = await work.sample(c, "restored", benchmark if not rejected else 0)
            if benchmark and not rejected:
                from ..managed.evaluator import evaluate
                out["benchmark"] = evaluate(original, candidate, reverted, operator_only=out.get("operator_only"),
                                            unexercised=out.get("unexercised"))
        elif benchmark and not rejected:
            progress.mark(c, "restored", phase="benchmark")
            await trial_state.reset(c, "restored_benchmark")
            reverted = await measure(c, benchmark)
            if not reverted["stable_output"] or reverted["output_digest"] != original["output_digest"]:
                raise Uncertain("benchmark output drifted after restoration")
            if measurement_error:
                out["benchmark"] = {"verdict": "MEASUREMENT_FAILED", "error": measurement_error,
                                    "output_match": False}
            else:
                out["benchmark"] = evaluate(original, candidate, reverted, operator_only=out.get("operator_only"),
                                            unexercised=out.get("unexercised"))
        await trial_state.reset(c, "final", finish=True)
        out["baseline_restored"] = True
        if "verification" in out:
            report = out["verification"]
            report.update(recovery="PASS", active_version=report["plan"]["parent"])
            if rejected or measurement_error or benchmark and not out["benchmark"]["output_match"]:
                from ..verifier.session import reject
                reject(out, workload_failure or measurement_error or "external gate rejected candidate", restored=True)
            else:
                from ..verifier.session import confirm
                if not confirm(out, trial=True):
                    raise Uncertain("incomplete verifier evidence after trial")
        c.journal.record("gate_restored" if rejected else "trial_restored", rid, epoch=c.epoch)
        await _release(c)
        reopen()
        if pair_rejected:
            raise Refused("candidate P/D output changed or remote KV transfer was not verified")
        if workload_failure is not None:
            raise workload_failure
        if rejected:
            raise Refused("candidate probabilities fail the stock reference")
        if benchmark and not out["benchmark"]["output_match"]:
            raise Refused("candidate benchmark output changed or could not be verified")
        return
    if getattr(c, "_trial_buffers", None):
        await trial_state.reset(c, "rollback_final" if undo else "candidate_final", finish=True)
    if "verification" in out:
        from ..verifier.session import confirm
        if not confirm(out):
            raise Uncertain("incomplete verifier evidence before release")
    if not undo and c.group and c.history and c.history_policy == "single":
        # The inner engine is still paused. Retain the old checkpoint until
        # every external ingress confirms this decision under its own fence.
        c.pending_publication = (spec, out, fenced_at)
        return
    await _publish(c, spec, out, undo)
    if getattr(c, "_candidate", None) or getattr(c, "_tool_reverse", None) == out["request_id"]:
        from .release_barrier import hold
        hold(c, out, fenced_at)
    else:
        reopen()


async def _publish(c, spec, out, undo):
    from . import definition_history
    if not undo:
        await definition_history.finalize(c, spec, out)
    c.journal.record("verified", out["request_id"], epoch=c.epoch+1)
    definition_history.publish(c, spec, out, undo)
    await _release(c)
    c.epoch += 1
    if hasattr(c, "light_archive"):
        c.light_archive.advance(c, out, undo)
        if getattr(c, "_candidate", None) and c.light_archive.issue:
            raise Uncertain("committed revision lacks a consistent evidence archive")
    c.journal.record("resumed", out["request_id"], epoch=c.epoch)


async def finish_group(c, rid):
    """Complete an already verified change when the outer group is committed."""
    async with c.lock:
        pending = c.pending_publication
        if (not c.group or c.quarantined or not pending or c.gate.open or pending[1]["request_id"] != rid):
            raise Uncertain("no verified group change under the original fence")
        spec, out, start = pending
        try:
            await _confirm_drain(c)
            await _publish(c, spec, out, False)
            out.update(code="COMMITTED", epoch=c.epoch, admission_closed_ns=tx_metrics.clock()-c.gate_closed_ns,
                       executor_fence_s=time.perf_counter()-start)
            c.pending_publication = None
            c.gate.open = True
            c.receipts.archive(rid, {name for name, _ in c.history})
            return out
        except BaseException:
            c.gate.quarantine()
            c.quarantined = "unconfirmed group publication"
            raise


def _publication_slot(spec):
    if spec["kind"] == "scheduler":
        return "kv" if quota_control.FIELD in spec["limits"] else "limits"
    site = spec["site"]
    return "api" if site.startswith("api.") else site


def _can_publish(c, spec):
    from .batch import check_slots
    from ..managed.desired import unpack
    def whole(entry):
        return any(str(item.get("site", "")).startswith("definitions.") for item in unpack(entry))
    if whole(spec):
        _require(c.managed and spec["kind"] == "python" and
                 all(previous["kind"] == "python" and whole(previous)
                     and len(previous["site"].split(".")) == len(spec["site"].split(".")) == 3
                     and set(previous["targets"]).issubset(spec["targets"]) for _, previous in c.history),
                 "a complete Worker snapshot must own every previous definition")
        # Workers verify the actual parent digest and function identities at prepare.
        return
    elif any(whole(item) for _, item in c.history):
        raise Refused("restore the complete Worker revision before publishing another change")
    if spec["kind"] == "batch" or c.managed:
        _require(c.managed, "batch publication requires deployment ownership")
        check_slots(c, spec)
        return
    if not c.history:
        return
    raise Refused("roll back the previous trial before a new candidate")


async def handle(c, action, body):
    from . import definition_history
    if c.lock.locked() or getattr(c, "pending_publication", None) or getattr(c, "_waiting_release", None):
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
            if c.managed and action in ("sites", "plan", "kv"):
                from ..managed.profile import lifecycle_blocker
                blocked = await lifecycle_blocker(c.client)
                if blocked:
                    return 409, {**info, "code": "BUSY", "reason": blocked}
            if action == "kv":
                return 200, {**info, "quota": await quota_control.status(c)}
            if action == "status":
                workers = await ranks(c, "status")
                _healthy(c, workers)
                extra = {}
                if c.engine_code.code_stack:
                    engines = await _cores(c, "status")
                    _check_version(engines, c.engine_code.code_epoch, "clean", c.engine_code.active_digest)
                    if any(p["lineage"] != c.engine_code.code_stack for p in engines):
                        raise Uncertain("scheduler publication lineage mismatch")
                    extra["engines"] = engines
                return 200, {**info, **extra, "code": "READY", "scheduler": await sched(c),
                             "workers": workers, "code_epoch": c.code_epoch, "host": host.status(c),
                             "quota": None if c.quota is None else await quota_control.status(c),
                             **definition_history.snapshot(c),
                             "rejected_requests": c.gate.rejected}
            if action == "sites":
                resources = body.get("resources", False)
                _require(type(resources) is bool and (not resources or c.managed), "invalid resource selector")
                body = {k: v for k, v in body.items() if k != "resources"}
                _require(set(body) <= {"prefix", "after"} and all(
                    isinstance(s, str) and len(s) <= 512 and re.fullmatch(r"[A-Za-z0-9_.]*", s)
                    for s in body.values()), "invalid selector")
                data = await ranks(c, "sites", {"prefix": body.get("prefix", ""),
                                               "after": body.get("after", ""),
                                               **({"resources": True} if resources else {})})
                sites = {k: v.describe() for k, v in host.discover(c.client).items()
                         if k.startswith(body.get("prefix", "")) and k > body.get("after", "")}
                engine = {}
                key = schedule_control.SITE
                if (key.startswith(body.get("prefix", "")) and key > body.get("after", "")
                        and "schedule_generation" in await sched(c)):
                    engine[key] = {"method": "schedule", "in_model": False,
                                   "contract": "single call, read-only output summary"}
                return 200, {**info, "ranks": data, "api": sites, "engine": engine}
            if action == "agent_worker":
                from .agent_hook import ENV
                session = os.getenv("ASCEND_HOTRELOAD_SESSION")
                _require(c.managed and session and os.getenv(ENV) == session, "Agent deployment required")
                _require(body.get("instance") == c.instance and body.get("expected_epoch") == c.epoch,
                         "stale Agent action")
                await _drain(c)
                try:
                    rows = await ranks(c, action, {"variant": body["variant"]})
                    await _confirm_drain(c)
                    await _release(c)
                except Refused as exc:
                    raise Uncertain("unconfirmed Worker action") from exc
                c.golden = None
                c.gate.open = True
                return 200, {**info, "code": "WORKER_ACTION_RETURNED", "ranks": rows,
                             "request_id": body["request_id"], "verified": False, "managed_transaction": False}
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
                spec = _spec(body)
                if c.managed:
                    _can_publish(c, spec)
                workers = await ranks(c, "status")
                _graph_scope(c, workers, spec=spec)
                plan = await describe(c, spec)
                _graph_scope(c, workers, spec=spec, plan=plan)
                return 200, {**info, "plan": plan}
            undo = action == "rollback"
            trial = action == "trial"
            calibrate = c.managed and action in ("limits-reference", "restart-reference")
            _require(action == "apply" or trial or undo or calibrate, "unknown action")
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
            progress.begin(c, rid, action)
            _require(body.get("instance") == c.instance and type(body.get("expected_epoch")) is int
                     and body["expected_epoch"] == c.epoch, "stale version or instance")
            out["request_id"] = rid
            out["expected_epoch"] = c.epoch
            if undo:
                out["target_request_id"] = body.get("target_request_id")
            operation = {k: v for k, v in body.items() if k not in
                         ("instance", "expected_epoch", "request_id")}
            on_busy = operation.pop("on_busy", "refuse" if trial else "drain")
            _require(on_busy in ("refuse", "drain"), "unknown busy policy")
            cap = operation.pop("max_level", "L4")
            _require(isinstance(cap, str) and re.fullmatch("L[0-6]", cap), "invalid max_level")
            if "compare_only" in operation:
                _require(trial and c.managed and operation.pop("compare_only") is True
                         and not operation.get("benchmark") and not operation.keys() & {"workload", "logprob_ref"}
                         and operation.get("site", "").startswith("definitions."),
                         "comparison requires a managed definition trial")
                out["compare_only"] = True
            if "graph_scope" in operation:
                _require(trial and c.managed and operation.pop("graph_scope") == "rebuild",
                         "graph scope requires a managed trial")
                out["graph_scope"] = "rebuild"
            benchmark = operation.pop("benchmark", 0)
            mode = None
            if "coverage" in operation:
                from .coverage import MODES, eligible
                mode = operation.pop("coverage")
                _require(trial and mode in MODES and "workload" in operation,
                         "coverage requires a trial with a workload")
            work = None
            if "workload" in operation:
                from ..managed.workload import Probe, check_engine
                _require(c.managed and not calibrate, "a workload requires a managed update")
                batch_spec = operation.pop("workload")
                expected = operation.pop("expected_output", None)
                _require(not undo or expected is not None, "rollback requires the original workload output")
                try:
                    check_engine(c, batch_spec, expected)
                except Exception as exc:
                    raise Refused("unavailable workload: " + str(exc)[:200]) from exc
                work = Probe(batch_spec, expected, out, coverage=mode)
            ref = None
            if "logprob_ref" in operation:
                from ..managed.reference import check_engine
                _require(c.managed, "teacher forcing requires a named deployment")
                ref = operation.pop("logprob_ref")
                try:
                    check_engine(c, ref)
                except Exception as exc:
                    raise Refused("unavailable stock gate: " + str(exc)[:200]) from exc
            _require(type(benchmark) is int and (benchmark == 0 or (trial and 3 <= benchmark <= 15)),
                     "benchmark is limited to 3-15 trial samples per phase")
            reject_rank = operation.pop("reject_rank", None)
            _require(reject_rank is None or (c.testing and type(reject_rank) is int and
                     0 <= reject_rank < c.tp and not undo and operation.get("kind") != "scheduler"),
                     "invalid failure injection")
            if calibrate and action == "restart-reference":
                from ..managed.restart_reference import calibrate as cold_sample
                _require(not operation and set(body) <= {
                    "instance", "expected_epoch", "request_id", "on_busy", "max_level"
                }, "unexpected cold target parameters")
                out.update(await cold_sample(c, on_busy=on_busy))
            elif calibrate:
                _require(not c.group and os.getenv("RSI_LIVE_LIMITS_PROFILE") and not c.limit_pins and not c.limit_store,
                         "use an independent cold service with --limits-profile and no approved references")
                _require(set(operation) == {"prior"} and set(body) <= {
                    "instance", "expected_epoch", "request_id", "prior", "on_busy", "max_level"
                } and cap in ("L4", "L5", "L6"), "unexpected cold reference parameters")
                out.update(await _calibrate(c, operation, on_busy=on_busy))
            elif undo:
                _require(definition_history.target(c) and operation == {"target_request_id": c.history[-1][0]},
                         "not the latest update")
                spec = c.history[-1][1]
            else:
                spec = _spec(operation)
                _require(reject_rank is None or (spec["kind"] != "batch"
                         and not spec.get("site", "").startswith(("api.", "engine."))),
                         "cannot reject a rank for non-Worker changes")
                _can_publish(c, spec)
                out["plan"] = await describe(c, spec)
                if mode:
                    _require(eligible(out["plan"]), "coverage requires an L0 Python definition trial")
                _require(all(int(x[1:]) <= int(cap[1:]) for x in out["plan"]["levels"]),
                         "required change exceeds max_level")
            if not calibrate:
                await _change(c, spec, undo, reject_rank, out, trial=trial, on_busy=on_busy,
                              benchmark=benchmark, ref=ref, work=work)
                code = "TRIAL_RESTORED" if trial else ("ROLLED_BACK" if undo else "COMMITTED")
                out.update(code="VERIFIED_PENDING" if c.pending_publication else code, epoch=c.epoch)
            status = 200
        except Refused as exc:
            status = 409
            out.update(code="REJECTED", reason=str(exc))
            if exc.outcome:
                out["outcome"] = exc.outcome
        except (Exception, asyncio.CancelledError) as exc:
            if (c.managed and action in ("plan", "sites", "kv") and not c.history and c.gate.open
                    and not isinstance(exc, asyncio.CancelledError)):
                # No active publications, gate or mutations. A missing discovery
                # adapter must not make the native service unavailable.
                logging.getLogger(__name__).warning("Managed discovery unavailable: %s", type(exc).__name__)
                return 409, {**info, "code": "UNSUPPORTED", "reason": str(exc)[:350]}
            logging.getLogger(__name__).exception("Live engine state unconfirmed")
            c.gate.quarantine()
            location = progress.snapshot(c)
            where = f" at {location['phase']}/{location['step']}" if location else ""
            c.quarantined = f"{type(exc).__name__}{where}: {exc}".rstrip(": ")[:350]
            try:
                c.journal.record("quarantined", out.get("request_id"), epoch=c.epoch)
            except Exception:
                logging.getLogger(__name__).exception("journal unavailable")
            status = 503
            out.update(code="QUARANTINED", reason=c.quarantined)
            out.pop("baseline_restored", None)
            if "verification" in out or "light" in out:
                from ..verifier.session import unconfirmed
                from ..verifier.model import VERSION, INCONCLUSIVE
                unconfirmed(out.setdefault("verification", {"mode": "LIGHT", "version": VERSION,
                                                             "candidate": INCONCLUSIVE}), c.quarantined)
        finally:
            progress.finish(c, out)
        out.pop("_start", None)
        out["elapsed_s"] = time.perf_counter()-start
        if hasattr(c, "light_archive"):
            c.light_archive.complete(c, action, out)
        if "request_id" in out:
            c.receipts[rid] = (fingerprint, status, out)
            protected = {published for published, _ in c.history}
            if len(c.receipts) > 256:
                # The active trial's ID may not be replayed as a different
                # operation even after a flood of rejected requests.
                del c.receipts[next(key for key in c.receipts if key not in protected)]
            if c.history_policy == "single" and c.gate.open and not c.pending_publication:
                c.receipts.archive(rid, protected)
        return status, out

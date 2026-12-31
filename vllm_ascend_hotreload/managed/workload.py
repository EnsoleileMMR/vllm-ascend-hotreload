"""Replay one frozen batch on every replica, before and after removing probes."""
import asyncio
import math
import re

from . import progress
from .planner import Rejected, digest


def _require(ok, why):
    if not ok:
        raise Rejected("INVALID_WORKLOAD", why)


def _ids(seq, limit):
    return type(seq) is list and 0 < len(seq) <= limit and all(type(i) is int and 0 <= i < 2**31 for i in seq)


def validate(spec):
    penalties = ("repetition_penalty", "frequency_penalty", "presence_penalty")
    _require(type(spec) is dict and not spec.keys() - {
        "prompts", "max_tokens", "logprobs", "logprob_token_ids", *penalties},
        "expected token prompts, max_tokens and optional score or penalty fields")
    for field in penalties:
        if field not in spec:
            continue
        value = spec[field]
        _require(type(value) in (int, float) and abs(value) <= 3.4028234663852886e38,
                 field + " must be a finite float32 value")
        if field == "repetition_penalty":
            _require(value > 0, "repetition_penalty must be positive")
        else:
            _require(-2 <= value <= 2, field + " must be within [-2, 2]")
    prompts, tokens = spec.get("prompts"), spec.get("max_tokens")
    _require(type(prompts) is list and 1 <= len(prompts) <= 16 and all(_ids(p, 4096) for p in prompts),
             "use 1-16 nonempty lists of token IDs")
    _require(type(tokens) is int and 1 <= tokens <= 256 and len(prompts) * tokens <= 1024,
             "use 1-256 output tokens per prompt and at most 1024 per batch")
    if "logprobs" in spec:
        n = spec["logprobs"]
        _require(type(n) is int and 0 <= n <= 32, "expected logprobs from 0 to 32")
    if "logprob_token_ids" in spec:
        ids = spec["logprob_token_ids"]
        _require(_ids(ids, 32) and len(set(ids)) == len(ids) and "logprobs" not in spec,
                 "supply 1-32 distinct token IDs instead of logprobs")


def parameters(spec):
    from vllm import SamplingParams
    return SamplingParams(temperature=0, ignore_eos=True, **{k: v for k, v in spec.items() if k != "prompts"})


def check_engine(c, spec, expected):
    validate(spec)
    _require(expected is None or _hex(expected), "invalid pinned output")
    _require(callable(getattr(c.client, "add_request", None)), "the engine must support staged requests")
    model = c.client.vllm_config.model_config
    _require(all(len(p) + spec["max_tokens"] <= model.max_model_len for p in spec["prompts"]),
             "workload exceeds the serving context")
    vocab = model.get_vocab_size()
    _require(type(vocab) is int and all(t < vocab for p in [*spec["prompts"], spec.get("logprob_token_ids", [])]
                                        for t in p), "token outside the serving vocabulary")
    count = spec.get("logprobs", len(spec.get("logprob_token_ids", [])))
    limit = getattr(model, "max_logprobs", -1)
    _require(count <= vocab and (limit == -1 or count <= limit), "requested scores exceed model limits")
    parameters(spec)  # Reject unsupported SamplingParams before closing admission.


def answer(item, spec):
    out = item.outputs[0]
    ids = list(out.token_ids)
    if "logprobs" not in spec and "logprob_token_ids" not in spec:
        return ids
    wanted = spec.get("logprob_token_ids", [])
    if not out.logprobs or len(out.logprobs) != len(ids):
        raise ValueError("missing workload scores")
    result = []
    for token, values in zip(ids, out.logprobs):
        if token not in values or not all(t in values for t in wanted) or len(values) < spec.get("logprobs", 0):
            raise ValueError("incomplete workload scores")
        if not all(math.isfinite(v.logprob) for v in values.values()):
            raise ValueError("non-finite workload scores")
        result.append(sorted((t, v.logprob, v.rank) for t, v in values.items()))
    return ids, result


def summarize(outputs, spec):
    """Keep one replica's token IDs for a client-side scorer, hash the rest."""
    parts = []
    first = None
    for batch in outputs:
        if "logprob_token_ids" in spec or "logprobs" in spec:
            ids, scores = zip(*batch)
            row = {"token_ids": list(ids), "scores_digest": digest(scores)}
        else:
            row = {"token_ids": batch}
        parts.append(digest(row))
        if first is None:
            first = row
    return parts, first


class Probe:
    def __init__(self, spec, expected, out, *, coverage=None):
        self.coverage = coverage
        if coverage:
            out["phase_coverage"] = {"status": "NOT_RUN"}
            if coverage == "diff":
                out["diff_coverage"] = {"status": "NOT_RUN"}
        self.spec = spec
        self.expected = expected
        self.checks = out["workload"] = {"id": digest(spec)}

    async def sample(self, c, stage, repeats=0):
        from .evaluator import measure
        from ..live.transaction import Refused, Uncertain, _confirm_drain
        progress.mark(c, stage, phase="workload")
        try:
            run = await measure(c, repeats, workload=self.spec)
            if self.expected is None and stage == "before":
                self.expected = run["output_digest"]
            ok = run["stable_output"] and run["output_digest"] == self.expected
            self.checks[stage] = {"matched": ok, "output": run["output_digest"],
                                  "replicas": run["replica_output_digests"]}
            if stage == "candidate":
                self.checks[stage]["first_replica"] = run["first_replica"]
        except (Uncertain, asyncio.CancelledError):
            raise
        except Exception as exc:
            await _confirm_drain(c)
            self.checks[stage] = {"matched": False, "error": type(exc).__name__}
            if stage == "restored":
                raise Uncertain("unable to confirm restored workload") from exc
            raise Refused("workload measurement failed: " + type(exc).__name__, outcome="MEASUREMENT_FAILED") from exc
        if not ok:
            if stage == "restored":
                raise Uncertain("workload output changed after restoration")
            raise Refused("workload output differs or is unstable", outcome="ACCURACY_FAILED")
        return run


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _complete(entry, spec):
    first = entry["first_replica"]
    ids = first["token_ids"]
    scores = "logprobs" in spec or "logprob_token_ids" in spec
    return (first.keys() == ({"token_ids", "scores_digest"} if scores else {"token_ids"})
            and (not scores or _hex(first["scores_digest"]))
            and type(ids) is list and len(ids) == len(spec["prompts"])
            and all(_ids(seq, 256) and len(seq) == spec["max_tokens"] for seq in ids)
            and digest(first) == entry["replicas"][0])


def confirmed(spec, engine, action, dp, expected=None, repeats=0):
    """Independently check placement, all phase digests and any paired timing."""
    try:
        checks = engine["workload"]
        phases = {"restored"} if action == "rollback" else {"before", "candidate"}
        if action == "trial":
            phases.add("restored")
        if action != "rollback" and "unwrapped" in engine:
            phases.add("instrumented")
        if checks.keys() != phases | {"id"} or checks["id"] != digest(spec):
            return False
        if expected is None:
            expected = checks["before"]["output"]
        for phase in phases:
            entry = checks[phase]
            parts = entry["replicas"]
            if (entry["matched"] is not True or type(parts) is not list or not dp or len(parts) != dp
                    or not all(map(_hex, parts)) or entry["output"] != expected or digest(parts) != expected):
                return False
            if phase == "candidate" and not _complete(entry, spec):
                return False
        if repeats:
            from .evaluator import confirmed_group
            report = engine["benchmark"]
            return (action == "trial" and confirmed_group(report, repeats, dp, spec,
                                                          operator_only=engine.get("operator_only"),
                                                          unexercised=engine.get("unexercised"))
                    and report["before"]["output_digest"] == expected)
        return "benchmark" not in engine
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def previous_output(record, action):
    plan = record["plan"]
    engine = record["evidence"].get("engine", record["evidence"])
    repeats = len(engine["benchmark"]["before"]["samples"]) if "benchmark" in engine else 0
    if not confirmed(plan["workload"], engine, action, plan["topology"].get("dp", 1), repeats=repeats):
        raise Rejected("PLAN_MISMATCH", "inconsistent workload evidence")
    return engine["workload"]["before"]["output"]

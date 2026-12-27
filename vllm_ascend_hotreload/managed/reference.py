"""Portable teacher-forced evidence from a stock vLLM completions endpoint.

The reference is a small JSON value. The serving engine never opens paths or
URLs supplied by a control-plane client. Use only non-sensitive token fixtures.
"""

import asyncio
from collections.abc import Mapping
import math
import statistics
import time

from .ipc import encode
from . import progress
from .planner import Rejected, digest

FORMAT = "vllm.prompt-logprobs.v1"
MAX_REF = 10 * 1024


def _check(ok, message):
    if not ok:
        raise Rejected("INVALID_REFERENCE", message)


def _number(x):
    return type(x) in (int, float) and -1e9 <= x <= 1e9 and math.isfinite(x)


def _sequences(values):
    _check(type(values) is list and 1 <= len(values) <= 16, "supply 1–16 fixed sequences")
    total = 0
    for row in values:
        _check(type(row) is list and 2 <= len(row) <= 513
               and all(type(t) is int and 0 <= t < 2**31 for t in row), "expected token ID arrays")
        total += len(row) - 1
    _check(total <= 512, "a gate can score up to 512 fixed positions")
    return total


def validate(ref):
    keys = {"code", "format", "model", "tokens", "logprobs", "atol", "max_bias", "rounds", "stock_spread"}
    _check(type(ref) is dict and set(ref) == keys and ref["code"] == "REFERENCE_READY"
           and ref["format"] == FORMAT, "unsupported logprob reference")
    _check(type(ref["model"]) is str and 0 < len(ref["model"]) <= 512, "expected model label")
    _check(type(ref["rounds"]) is int and 2 <= ref["rounds"] <= 5, "use 2–5 stock rounds")
    _check(all(_number(ref[k]) for k in ("atol", "max_bias", "stock_spread"))
           and 0 <= ref["stock_spread"] <= ref["atol"] and 0 <= ref["max_bias"] <= ref["atol"],
           "invalid tolerances or unstable stock baseline")
    size = _sequences(ref["tokens"])
    _check(type(ref["logprobs"]) is list and len(ref["logprobs"]) == size
           and all(_number(x) and x <= 0 for x in ref["logprobs"]), "invalid per-position logprobs")
    _check(len(encode(ref)) <= MAX_REF, "reference exceeds 10 KiB")
    return size


def scores(tokens, actual, rows, *, wire=False):
    """Always select the supplied prompt token, regardless of its top-k rank."""
    _check(actual == tokens and rows is not None and len(rows) == len(tokens),
           "prompt token IDs or positions differ")
    result = []
    for token, row in zip(tokens[1:], rows[1:]):
        key = str(token) if wire else token
        _check(row is not None and key in row, "missing supplied token probability")
        entry = row[key]
        value = entry.get("logprob") if wire and type(entry) is dict else getattr(entry, "logprob", None)
        _check(_number(value) and value <= 0, "non-finite or invalid token probability")
        result.append(value)
    return result


def _metrics(values, expected):
    _check(len(values) == len(expected) and all(_number(x) and x <= 0 for x in values),
           "incomplete or invalid measured probabilities")
    deltas = [x - y for x, y in zip(values, expected)]
    worst = max(range(len(deltas)), key=lambda i: abs(deltas[i]))
    return {
        "positions": len(values), "mean_abs": statistics.fmean(map(abs, deltas)),
        "mean_signed": statistics.fmean(deltas), "max_abs": abs(deltas[worst]), "worst_index": worst,
    }


def compare(ref, replicas):
    """Each DP replica must pass independently. Do not average away a bad rank."""
    validate(ref)
    _check(bool(replicas), "no replica results")
    checks = []
    for i, values in enumerate(replicas):
        row = _metrics(values, ref["logprobs"])
        ok = row["max_abs"] <= ref["atol"] and abs(row["mean_signed"]) <= ref["max_bias"]
        checks.append({"dp": i, "passed": ok, **row})
    return {"passed": all(c["passed"] for c in checks), "replicas": checks,
            "reference_id": digest(ref), "atol": ref["atol"], "max_bias": ref["max_bias"]}


def confirmed(ref, report, action, dp):
    """Check binding, coverage and verdicts again at the outer commit boundary."""
    stages = {"apply": ("before", "candidate"), "trial": ("before", "candidate", "restored"),
              "rollback": ("restored",)}[action]
    if type(report) is not dict or set(report) != set(stages) or type(dp) is not int or dp < 1:
        return False
    expected = digest(ref)
    n = len(ref["logprobs"])
    for name in stages:
        gate = report[name]
        if (type(gate) is not dict or gate.get("passed") is not True or gate.get("reference_id") != expected
                or gate.get("atol") != ref["atol"] or gate.get("max_bias") != ref["max_bias"]
                or type(gate.get("replicas")) is not list or len(gate["replicas"]) != dp):
            return False
        for i, row in enumerate(gate["replicas"]):
            if (type(row) is not dict or row.get("passed") is not True
                    or type(row.get("dp")) is not int or row["dp"] != i or row.get("positions") != n
                    or not all(_number(row.get(k)) for k in ("max_abs", "mean_abs", "mean_signed"))
                    or not 0 <= row["mean_abs"] <= row["max_abs"] <= ref["atol"]
                    or abs(row["mean_signed"]) > ref["max_bias"]):
                return False
    return True


def capture(complete, model, tokens, *, rounds, atol, max_bias=None):
    """The caller owns the stock deployment. No automatic tolerance inflation."""
    count = _sequences(tokens)
    if max_bias is None:
        max_bias = atol
    ref = {"format": FORMAT, "code": "REFERENCE_READY", "model": model, "rounds": rounds, "tokens": tokens,
           "atol": atol, "max_bias": max_bias, "stock_spread": 0, "logprobs": [0] * count}
    validate(ref)
    for i in range(rounds):
        measured = []
        for ids in tokens:
            data = complete({"model": model, "prompt": ids, "add_special_tokens": False,
                             "max_tokens": 1, "temperature": 0, "ignore_eos": True,
                             "prompt_logprobs": 1, "return_token_ids": True, "stream": False})
            choices = data.get("choices") if type(data) is dict else None
            _check(type(choices) is list and len(choices) == 1 and type(choices[0]) is dict,
                   "expected one vLLM completion")
            item = choices[0]
            measured.extend(scores(ids, item.get("prompt_token_ids"), item.get("prompt_logprobs"), wire=True))
        if i == 0:
            ref["logprobs"] = measured
        else:
            row = _metrics(measured, ref["logprobs"])
            if row["max_abs"] > atol or abs(row["mean_signed"]) > max_bias:
                raise Rejected("UNSTABLE_REFERENCE", "repeated stock responses exceed the selected tolerances")
            ref["stock_spread"] = max(row["max_abs"], ref["stock_spread"])
    validate(ref)
    return ref


def scoring_blocker(cfg):
    """Describe unsupported prompt scoring without narrowing normal serving."""
    def get(obj, key, default):
        return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)

    additional = getattr(cfg, "additional_config", None)
    fine = get(additional, "finegrained_tp_config", None)
    # Ascend pads the LM-head forward across ranks. The extra forward used
    # for fixed-token scoring does not participate in that padding protocol.
    width = get(fine, "lmhead_tensor_parallel_size", 1)
    if type(width) is not int or width not in (0, 1):
        return "prompt logprobs require a verified single LM-head TP shard"
    if getattr(cfg.cache_config, "kv_sharing_fast_prefill", False):
        return "fast KV-sharing prefill cannot supply reliable prompt logprobs"
    if getattr(getattr(cfg, "model_config", None), "max_logprobs", 1) == 0:
        return "this engine has disabled logprobs"
    return None


def check_engine(c, ref):
    validate(ref)
    cfg = c.client.vllm_config
    reason = scoring_blocker(cfg)
    if reason:
        raise Rejected("UNSUPPORTED", reason)
    model = cfg.model_config
    _check(all(len(row) + 1 <= model.max_model_len for row in ref["tokens"]),
           "sequence exceeds the serving context")
    get_vocab = getattr(model, "get_vocab_size", None)
    if callable(get_vocab):
        vocab = get_vocab()
        _check(all(t < vocab for row in ref["tokens"] for t in row), "token outside the serving vocabulary")


async def measure(c, ref):
    """One sequence per DP replica per wave, with user admission still closed."""
    from ..live.transaction import Refused, Uncertain, _batch, pause, resume

    if c.gate.open:
        raise Uncertain("teacher-forced verification needs closed admission")
    group = getattr(c, "group", None)
    dp = group.dp if group else 1
    start = time.perf_counter()
    results = [[] for _ in range(dp)]
    await resume(c)
    try:
        for i, ids in enumerate(ref["tokens"], 1):
            progress.mark(c, "score_prompt", sequence=i, total=len(ref["tokens"]))
            wave = await asyncio.wait_for(_batch(c, [ids], 1, prompt_scores=True), timeout=120)
            _check(len(wave) == dp, "incomplete teacher-forced replica set")
            for replica, item in zip(results, wave):
                replica.extend(scores(ids, getattr(item, "prompt_token_ids", None),
                                      getattr(item, "prompt_logprobs", None)))
        result = compare(ref, results)
    except (Uncertain, asyncio.CancelledError) as exc:
        progress.remember_error(c, exc)
        raise
    except Exception as exc:
        progress.remember_error(c, exc)
        raise Refused("teacher-forced measurement failed: " + type(exc).__name__) from exc
    finally:
        # A failed sample is recoverable only after a confirmed all-core drain.
        progress.mark(c, "confirm_drain")
        await pause(c)
    result["elapsed_s"] = time.perf_counter() - start
    return result


async def probe(c, ref, out, stage):
    """A failed measurement is a rejection only if the engine drained again."""
    from ..live.transaction import Refused, Uncertain
    progress.mark(c, "resume", phase="reference." + stage)
    try:
        item = await measure(c, ref)
    except Refused as exc:
        item = {"passed": False, "reference_id": digest(ref), "reason": str(exc)}
    out.setdefault("logprob", {})[stage] = item
    if stage == "restored" and not item["passed"]:
        raise Uncertain("restored probabilities fail the stock reference")
    return item["passed"]


def collect(args):
    """Only the local client connects to the operator-selected inference endpoint."""
    import os
    from http.client import HTTPConnection, HTTPException, HTTPSConnection
    from urllib.parse import urlsplit
    from .ipc import decode

    addr = urlsplit(args.base_url)
    _check(addr.scheme in ("http", "https") and addr.hostname and addr.username is None
           and not addr.fragment and not addr.query and addr.path in ("", "/", "/v1", "/v1/"),
           "use a vLLM HTTP(S) base URL without credentials")
    with args.tokens.open("rb") as f:
        raw = f.read(16385)
    _check(len(raw) <= 16384, "tokens file exceeds 16 KiB")
    tokens = decode(raw)
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        secret = os.environ.get(args.api_key_env)
        _check(secret and (addr.scheme == "https" or addr.hostname in ("127.0.0.1", "localhost", "::1")),
               "API key unavailable or remote URL lacks TLS")
        headers["Authorization"] = "Bearer " + secret
    def complete(body):
        connection = HTTPSConnection if addr.scheme == "https" else HTTPConnection
        client = connection(addr.hostname, addr.port, timeout=120)
        try:
            client.request("POST", "/v1/completions", body=encode(body), headers=headers)
            response = client.getresponse()
            if response.status != 200:
                raise Rejected("REFERENCE_UNAVAILABLE", "stock completion returned HTTP " + str(response.status))
            data = response.read(4 * 1024**2 + 1)
            _check(len(data) <= 4 * 1024**2, "stock response too large")
            return decode(data)
        except (HTTPException, OSError, ValueError) as exc:
            raise Rejected("REFERENCE_UNAVAILABLE", "stock vLLM completion failed") from exc
        finally:
            client.close()

    return capture(complete, args.model, tokens, rounds=args.rounds, atol=args.atol, max_bias=args.max_bias)

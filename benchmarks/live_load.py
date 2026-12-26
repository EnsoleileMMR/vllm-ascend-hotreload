"""Repeatable vLLM /v1/completions probes independent of the hot reload controller.

    python -m benchmarks.live_load run --base-url http://127.0.0.1:8000 --model MODEL --output a.json
    python -m benchmarks.live_load compare a.json b.json
    python -m benchmarks.live_load cycle a.json repeat_a.json cold_b.json hot_b.json restored_a.json

Inputs are synthetic unless supplied explicitly. No prompts, API keys, or raw server errors
are written to the report. Stream times are measured at the client, per generated sequence.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import httpx

from .live_metrics import compare, compare_cycle, summarize, validate_choice


def _batches(lengths, batch_size, seed, prompts):
    if prompts is None:
        rng = random.Random(seed)
        batches = []
        for length in lengths:
            if type(length) is not int or length < 1:
                raise ValueError("lengths must be positive integers")
            batches.append([[rng.randrange(101, 20000) for _ in range(length)] for _ in range(batch_size)])
    else:
        if not isinstance(prompts, list) or len(prompts) % batch_size:
            raise ValueError("prompts must be a list of complete batches")
        if not all(isinstance(p, list) and p and all(type(t) is int and t >= 0 for t in p) for p in prompts):
            raise ValueError("each prompt must be a nonempty list of token IDs")
        batches = [prompts[i:i + batch_size] for i in range(0, len(prompts), batch_size)]
    if not batches:
        raise ValueError("no prompts")
    return batches


def _token(value):
    prefix = "token_id:"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError("expected token ID logprobs")
    num = value[len(prefix):]
    if not num.isascii() or not num.isdigit() or str(int(num)) != num:
        raise ValueError("malformed token ID")
    return int(num)


def _each_choice(frame, state, elapsed_ms):
    choices, batch, config = state
    if "error" in frame or frame["model"] != config["model"]:
        raise ValueError("server error or unexpected model")
    if not isinstance(frame["choices"], list):
        raise ValueError("invalid choices")
    for delta in frame["choices"]:
        index = delta["index"]
        if type(index) is not int or not 0 <= index < len(batch):
            raise ValueError("unexpected choice")
        out = choices[index]
        if out["finish_reason"] is not None:
            raise ValueError("data after final choice")
        if delta.get("prompt_token_ids") is not None and delta["prompt_token_ids"] != batch[index]:
            raise ValueError("server used a different prompt")
        out["finish_reason"] = delta.get("finish_reason")
        lp = delta.get("logprobs")
        if lp is None:
            if delta.get("token_ids") or delta.get("text") or out["finish_reason"] is None:
                raise ValueError("missing token logprobs")
            continue
        ids = [_token(name) for name in lp["tokens"]]
        if delta.get("token_ids") is not None and delta["token_ids"] != ids:
            raise ValueError("token IDs disagree with logprobs")
        if len(ids) != len(lp["token_logprobs"]) or len(ids) != len(lp["top_logprobs"]):
            raise ValueError("token logprob count mismatch")
        out["tokens"].extend(ids)
        out["logprobs"].extend(lp["token_logprobs"])
        for top in lp["top_logprobs"]:
            out["top_logprobs"].append({str(_token(k)): v for k, v in top.items()})
        if len(out["tokens"]) > config["max_tokens"]:
            raise ValueError("too many tokens")
        if ids and config["stream"]:
            if out["ttft_ms"] is None:
                out["ttft_ms"] = elapsed_ms
            out["chunks"].append([len(ids), elapsed_ms])
    return frame.get("usage")


async def _events(response):
    """Read one complete SSE event, ignoring comments and preserving multi-line data."""
    lines = []
    async for line in response.aiter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line.startswith((":", "event:", "id:", "retry:")):
            raise ValueError("malformed SSE line")
    if lines:
        raise ValueError("unterminated SSE frame")


async def _request(client, url, batch, config, start):
    payload = {
        "model": config["model"], "prompt": batch[0] if len(batch) == 1 else batch,
        "temperature": 0, "seed": config["seed"], "max_tokens": config["max_tokens"],
        "add_special_tokens": False, "ignore_eos": True, "n": 1, "logprobs": config["top_k"],
        "return_tokens_as_token_ids": True, "return_token_ids": True, "stream": config["stream"],
    }
    choices = [
        dict(index=i, tokens=[], logprobs=[], top_logprobs=[], finish_reason=None,
             ttft_ms=None, tpot_ms=None, chunks=[])
        for i in range(len(batch))
    ]
    state = choices, batch, config
    if config["stream"]:
        payload["stream_options"] = {"include_usage": True}
        done, usage = False, None
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for data in _events(response):
                now = (time.perf_counter() - start) * 1000
                if done:
                    raise ValueError("SSE data after DONE")
                if data == "[DONE]":
                    done = True
                    continue
                new_usage = _each_choice(json.loads(data), state, now)
                if new_usage is not None:
                    usage = new_usage
        if not done:
            raise ValueError("missing SSE DONE")
    else:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        usage = _each_choice(response.json(), state, None)
    for choice in choices:
        validate_choice(choice, config["max_tokens"], config["top_k"])
        chunks = choice["chunks"]
        # A multi-token first chunk hides the first decode interval.
        if len(chunks) >= 2 and chunks[0][0] == 1:
            choice["tpot_ms"] = (chunks[-1][1] - chunks[0][1]) / (len(choice["tokens"]) - 1)
    if (not isinstance(usage, dict) or usage.get("prompt_tokens") != sum(map(len, batch))
            or usage.get("completion_tokens") != config["max_tokens"] * len(batch)):
        raise ValueError("missing or inconsistent usage")
    return choices


async def arun(base_url, model, *, lengths=(11, 31, 127), batch_size=1, repeats=1, concurrency=1,
               max_tokens=8, top_k=5, stream=False, seed=1729, timeout=120, api_key=None,
               prompts=None, transport=None):
    """Run one phase. Each length creates one homogeneous HTTP batch, repeated as a group."""
    if not isinstance(model, str) or not model.strip() or type(stream) is not bool or type(seed) is not int:
        raise ValueError("invalid model, stream or seed")
    if any(type(x) is not int or x < 1 for x in (batch_size, repeats, concurrency, max_tokens, top_k)):
        raise ValueError("batch_size, repeats, concurrency, max_tokens and top_k must be positive integers")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    batches = _batches(lengths, batch_size, seed, prompts)
    base = base_url.rstrip("/")
    url = base + ("/completions" if base.endswith("/v1") else "/v1/completions")
    config = dict(model=model, seed=seed, batch_size=batch_size, repeats=repeats, concurrency=concurrency,
                  max_tokens=max_tokens, top_k=top_k, stream=stream, batches=[
                      dict(lengths=list(map(len, batch)), sha256=hashlib.sha256(json.dumps(batch).encode()).hexdigest())
                      for batch in batches
                  ])
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limit = asyncio.Semaphore(concurrency)

    async def measure(index):
        async with limit:
            start = time.perf_counter()
            record = dict(id=index, start_ms=(start - t0) * 1000, ok=False)
            try:
                choices = await asyncio.wait_for(
                    _request(client, url, batches[index % len(batches)], config, start), timeout=timeout
                )
                record.update(choices=choices, ok=True)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                record["error"] = "timeout"
            except httpx.HTTPStatusError as exc:
                record["error"] = f"HTTP {exc.response.status_code}"
            except (httpx.HTTPError, KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
                # Avoid persisting URLs, credentials or arbitrary server error text.
                record["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
            record["latency_ms"] = (time.perf_counter() - start) * 1000
            return record

    async with httpx.AsyncClient(headers=headers, timeout=timeout, trust_env=False, transport=transport) as client:
        t0 = time.perf_counter()
        records = await asyncio.gather(*(measure(i) for i in range(len(batches) * repeats)))
        elapsed = time.perf_counter() - t0
    return {"ok": all(r["ok"] for r in records), "config": config,
            "summary": summarize(records, elapsed), "records": records}


def run(base_url, model, **options):
    """Synchronous entry point. Use await arun(...) inside an active event loop."""
    return asyncio.run(arun(base_url, model, **options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    online = commands.add_parser("run")
    online.add_argument("--base-url", required=True)
    online.add_argument("--model", required=True)
    online.add_argument("--output", type=Path, required=True)
    online.add_argument("--api-key-env", help="environment variable containing the optional API key")
    inputs = online.add_mutually_exclusive_group()
    inputs.add_argument("--lengths", type=lambda s: [int(n) for n in s.split(",")], default=[11, 31, 127])
    inputs.add_argument("--prompts", type=Path, help="JSON list of token ID lists")
    online.add_argument("--stream", action="store_true")
    online.add_argument("--timeout", type=float, default=120)
    for option, default in (("batch-size", 1), ("repeats", 1), ("concurrency", 1),
                            ("max-tokens", 8), ("top-k", 5), ("seed", 1729)):
        online.add_argument("--" + option, type=int, default=default)
    offline = commands.add_parser("compare")
    offline.add_argument("reference", type=Path)
    offline.add_argument("candidate", type=Path)
    offline.add_argument("--atol", type=float, default=0.0)
    cycle = commands.add_parser("cycle", help="verify repeatability, hot vs cold, rollback and equivalence")
    for phase in ("a", "repeat_a", "cold_b", "hot_b", "restored_a"):
        cycle.add_argument(phase, type=Path)
    cycle.add_argument("--atol", type=float, default=0.0)
    cycle.add_argument("--expect-change", dest="equivalent", action="store_false",
                       help="require an observable A vs B difference as a negative control")
    args = vars(parser.parse_args())
    try:
        command = args.pop("command")
        if command == "run":
            output = args.pop("output")
            if output.exists():
                parser.error("choose a new output file for each phase")
            if args["prompts"]:
                args["prompts"] = json.loads(args["prompts"].read_text(encoding="utf-8"))
            key_env = args.pop("api_key_env")
            if key_env:
                args["api_key"] = os.environ[key_env]
            result = run(**args)
            with output.open("x", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False)
            print(json.dumps({"ok": result["ok"], "summary": result["summary"]}, allow_nan=False))
        else:
            for name, path in args.items():
                if isinstance(path, Path):
                    args[name] = json.loads(path.read_text(encoding="utf-8"))
            result = compare(**args) if command == "compare" else compare_cycle(**args)
            print(json.dumps(result, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

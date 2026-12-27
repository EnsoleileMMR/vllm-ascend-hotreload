"""Native / idle-managed / native streaming comparison on one fixed deployment profile.

Capture each phase on the same devices after a fresh launch. The caller labels
the native runs. A managed run checks the named controller before and after the
workload. Only synthetic requests, output hashes and timing summaries are used.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import time
import uuid

from vllm_ascend_hotreload.live_cli import _address
from vllm_ascend_hotreload.managed.cli import request
from vllm_ascend_hotreload.managed.planner import digest

METRICS = ("tokens_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms", "tpot_p95_ms")
TAIL = ("ttft_p99_ms", "tpot_p99_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms")


def check(value, message):
    if not value:
        raise ValueError(message)


async def _wave(http, model, prompts, tokens):
    from .live_load import _events
    size = len(prompts)
    prompt = prompts[0] if size == 1 else prompts
    payload = {"model": model, "temperature": 0, "prompt": prompt, "ignore_eos": True,
               "add_special_tokens": False, "return_token_ids": True, "max_tokens": tokens,
               "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    ids = [[] for _ in prompts]
    first = [None] * size
    last = [None] * size
    finished = set()
    usage = None
    done = False
    async with http.stream("POST", "/v1/completions", json=payload) as response:
        check(response.status_code == 200, f"HTTP {response.status_code}")
        async for event in _events(response):
            now = time.perf_counter()
            check(not done, "data after DONE")
            if event == "[DONE]":
                done = True
                continue
            part = json.loads(event)
            check(part.get("model") == model and "error" not in part, "unexpected model or stream error")
            if part.get("usage") is not None:
                usage = part["usage"]
            for choice in part["choices"]:
                index = choice.get("index")
                check(type(index) is int and 0 <= index < size and index not in finished,
                      "unexpected choice or late output")
                emitted = choice.get("token_ids") or []
                check(isinstance(emitted, list) and all(type(i) is int and i >= 0 for i in emitted),
                      "expected token IDs")
                check(not choice.get("text") or emitted, "missing token IDs")
                if emitted:
                    if first[index] is None:
                        check(len(emitted) == 1, "first chunk aggregates tokens, TTFT is not observable")
                        first[index] = now
                    last[index] = now
                    ids[index].extend(emitted)
                if choice.get("finish_reason") is not None:
                    check(choice["finish_reason"] == "length", "unexpected early termination")
                    finished.add(index)
    check(done and len(finished) == size
          and all(len(v) == tokens and a is not None and b > a for v, a, b in zip(ids, first, last)),
          "incomplete stream")
    check(isinstance(usage, dict) and usage.get("prompt_tokens") == sum(map(len, prompts))
          and usage.get("completion_tokens") == tokens * size, "token usage mismatch")
    return [(digest(v), (a - start) * 1000, (b - a) * 1000 / (tokens - 1))
            for v, a, b in zip(ids, first, last)]


async def _round(http, config, seed):
    rng = random.Random(seed)
    cap = asyncio.Semaphore(config["concurrency"])

    async def run(group):
        async with cap:
            return await asyncio.wait_for(_wave(http, config["model"], group, config["tokens"]),
                                          config["timeout"])

    prompts = [[rng.randrange(101, 20000) for _ in range(config["prompt_tokens"])]
               for _ in range(config["requests"])]
    start = time.perf_counter()
    if config.get("packed"):
        # Keep the same client-side cohort. The engine still owns actual
        # scheduling and can split one HTTP request across multiple steps.
        width = config["concurrency"]
        values = []
        for i in range(0, len(prompts), width):
            values.extend(await run(prompts[i:i+width]))
    else:
        values = [row[0] for row in await asyncio.gather(*(run([p]) for p in prompts))]
    elapsed = time.perf_counter() - start
    data = {"inputs": digest(prompts), "outputs": digest([v[0] for v in values]),
            "tokens_s": len(values) * config["tokens"] / elapsed}
    if config.get("packed"):
        data["sequence_hashes"] = [v[0] for v in values]
    # Dispatch to last token, in the same client clock as TTFT.
    for i, key in ((1, "ttft"), (2, "tpot"), (3, "latency")):
        samples = sorted(v[i] if i != 3 else v[1] + v[2] * (config["tokens"] - 1) for v in values)
        data[key + "_p50_ms"] = median(samples)
        data[key + "_p95_ms"] = samples[math.ceil(.95 * len(samples)) - 1]
        data[key + "_p99_ms"] = samples[math.ceil(.99 * len(samples)) - 1]
    return data


async def _idle(target, port):
    state = await request(target, "status", timeout=15)
    members = state.get("frontends", [])
    check(state["code"] in ("READY", "GROUP_READY", "API_ONLY", "READ_ONLY")
          and members and not state.get("pending_recovery") and state["transactions_started"] == 0
          and all(m.get("revision") in (0, None) and m.get("serving_port") == port
                  and not m.get("publications") and not m.get("requests")
                  and m.get("code") in ("READY", "API_ONLY", "READ_ONLY") for m in members),
          "a fresh, idle managed service on the exact test port is required")
    check(len(members) == members[0]["topology"]["api"], "incomplete frontend group")
    return digest({"session": state["session"], "frontends": sorted(m["instance"] for m in members)})


async def capture(url, config, target=None, *, api_key=None, transport=None):
    import httpx
    host, port = _address(url)
    check(not url.rstrip("/").endswith("/rsi"), "expected a business endpoint")
    check(config["rounds"] >= 5 and config["requests"] >= max(20, 2 * config["concurrency"])
          and config["tokens"] >= 2 and config["prompt_tokens"] > 0 and config["concurrency"] >= 1
          and config["warmup"] >= 1 and config["timeout"] > 0 and config["profile"].strip(),
          "need >=5 rounds, >=20 requests, at least two waves per round and >=2 tokens")
    proof = await _idle(target, port) if target else None
    if config.get("packed"):
        check(config["requests"] % config["concurrency"] == 0, "packed groups must be complete")
    root = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    rows = []
    async with httpx.AsyncClient(base_url=root, timeout=config["timeout"], headers=headers, trust_env=False,
                                 transport=transport, follow_redirects=False) as http:
        for i in range(-config["warmup"], config["rounds"]):
            result = await _round(http, config, config["seed"] + i)
            if i >= 0:
                rows.append(result)
    if target:
        check(await _idle(target, port) == proof, "controller session or frontend set changed")
    return {"kind": "managed" if target else "native", "idle_session": proof, "capture_id": uuid.uuid4().hex,
            "config": config, "rounds": rows, "format": 1}


def _hash(text):
    return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def compare(first, managed, last, *, tolerance_pct=2.0, drift_pct=3.0):
    """A conservative descriptive screen. It cannot establish exact equality."""
    check(0 <= tolerance_pct <= 25 and 0 <= drift_pct <= 25, "invalid tolerance")
    phases = [first, managed, last]
    check([x["kind"] for x in phases] == ["native", "managed", "native"]
          and _hash(managed["idle_session"]) and len({x["capture_id"] for x in phases}) == 3
          and first["idle_session"] is None and last["idle_session"] is None,
          "need distinct native / fresh managed / native reports")
    config = first["config"]
    count = config["rounds"]
    tail = any(TAIL[0] in row for phase in phases for row in phase["rounds"])
    metrics = METRICS + TAIL if tail else METRICS
    for run in phases:
        check(run["config"] == config and run["format"] == 1 and len(run["rounds"]) == count
              and count >= 5 and config["requests"] >= max(20, 2 * config["concurrency"]), "different workloads")
        for row in run["rounds"]:
            check(all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) and row[k] > 0 for k in metrics)
                  and _hash(row["outputs"]) and _hash(row["inputs"]), "invalid evidence")
            if config.get("packed"):
                hashes = row.get("sequence_hashes")
                check(isinstance(hashes, list) and len(hashes) == config["requests"]
                      and all(_hash(item) for item in hashes) and digest(hashes) == row["outputs"]
                      and config["concurrency"] > 0 and config["requests"] % config["concurrency"] == 0,
                      "incomplete per-sequence evidence")
    for a, b, c in zip(*(r["rounds"] for r in phases)):
        check(a["inputs"] == b["inputs"] == c["inputs"], "different inputs")
    def mismatched(x, y):
        return sum(a["outputs"] != b["outputs"] for a, b in zip(x["rounds"], y["rounds"]))

    evidence = {"rounds": count, "native_mismatch_rounds": mismatched(first, last),
                "managed_vs_first_mismatch_rounds": mismatched(first, managed),
                "managed_vs_last_mismatch_rounds": mismatched(last, managed)}
    if config.get("packed"):
        triples = [triple for rows in zip(*(r["rounds"] for r in phases))
                   for triple in zip(*(r["sequence_hashes"] for r in rows))]
        evidence.update(sequences=len(triples), stable_native=sum(a == c for a, _, c in triples),
                        managed_mismatch_on_stable_native=sum(a == c and b != a for a, b, c in triples))
    if evidence["native_mismatch_rounds"]:
        return {"verdict": "INCONCLUSIVE", "reason": "native outputs changed", "agreement": evidence}
    if evidence["managed_vs_first_mismatch_rounds"]:
        return {"verdict": "OUTPUT_MISMATCH", "agreement": evidence}
    result = {}
    for key in metrics:
        a, b, c = [[row[key] for row in phase["rounds"]] for phase in phases]
        old, new, end = median(a), median(b), median(c)
        drift = 100 * abs(end / old - 1)
        worse = -1 if key == "tokens_s" else 1
        penalties = [100 * worse * (y / median((x, z)) - 1) for x, y, z in zip(a, b, c)]
        # Positive always means slower. A single anomalous run is not an improvement.
        if drift > drift_pct:
            verdict = "INCONCLUSIVE"
        elif min(penalties) > tolerance_pct:
            verdict = "REGRESSION"
        elif sorted(penalties)[math.ceil(.9 * count) - 1] <= tolerance_pct:
            verdict = "WITHIN_TOLERANCE"
        else:
            verdict = "INCONCLUSIVE"
        result[key] = {"native_before": old, "managed": new, "native_after": end,
                       "native_drift_pct": drift, "median_penalty_pct": median(penalties),
                       "penalties_pct": penalties, "verdict": verdict}
    outcomes = {v["verdict"] for v in result.values()}
    verdict = next(v for v in ("REGRESSION", "INCONCLUSIVE", "WITHIN_TOLERANCE") if v in outcomes)
    return {"verdict": verdict, "metrics": result, "output_match": True, "agreement": evidence, "config": config,
            "tolerance_pct": tolerance_pct, "max_native_drift_pct": drift_pct}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="cmd", required=True)
    test = commands.add_parser("capture")
    test.add_argument("--base-url", required=True)
    test.add_argument("--model", required=True)
    test.add_argument("--profile", required=True, help="shared configuration and device label")
    role = test.add_mutually_exclusive_group(required=True)
    role.add_argument("--native", action="store_true")
    role.add_argument("--target", help="fresh managed deployment")
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--api-key-env")
    test.add_argument("--packed", action="store_true",
                      help="send each group of --concurrency prompts in one request and await its completion")
    fields = dict(requests=32, rounds=7, concurrency=4, prompt_tokens=128, tokens=32, seed=1729,
                  warmup=1, timeout=120)
    for field, default in fields.items():
        test.add_argument("--" + field.replace("_", "-"), type=int, default=default)
    report = commands.add_parser("compare")
    report.add_argument("phases", type=Path, nargs=3, metavar="REPORT")
    report.add_argument("--tolerance-pct", type=float, default=2)
    report.add_argument("--drift-pct", type=float, default=3)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "compare":
            result = compare(*(json.loads(file.read_bytes()) for file in args.phases),
                             tolerance_pct=args.tolerance_pct, drift_pct=args.drift_pct)
            print(json.dumps(result, allow_nan=False))
            return int(result["verdict"] != "WITHIN_TOLERANCE")
        config = {**{key: getattr(args, key) for key in fields}, "model": args.model, "profile": args.profile}
        if args.packed:
            config["packed"] = True
        key = os.environ[args.api_key_env] if args.api_key_env else None
        record = asyncio.run(capture(args.base_url, config, args.target, api_key=key))
        raw = json.dumps(record, allow_nan=False, indent=2).encode()
        with args.output.open("xb") as file:
            file.write(raw)
        print(json.dumps({"code": "CAPTURED", "kind": record["kind"], "sha256": hashlib.sha256(raw).hexdigest()}))
        return 0
    except Exception as exc:
        # Never echo URLs, response bodies or auth headers.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(json.dumps({"code": "INVALID_RUN", "reason": reason}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

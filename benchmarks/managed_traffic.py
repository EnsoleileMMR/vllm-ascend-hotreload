"""Observe in-flight streams and arrivals during one fenced trial on an isolated service."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import time

from vllm_ascend_hotreload.live_cli import _address
from vllm_ascend_hotreload.managed.cli import request
from vllm_ascend_hotreload.managed.planner import digest
from .managed_idle import _wave, check

# Synthetic prompt. Capture only the answer digest, latency and aggregate counters.
PROMPT = [111 + i for i in range(32)]


def inventory(state, port):
    members = state.get("frontends", [])
    check(members and len(members) == members[0]["topology"]["api"], "incomplete ingress census")
    owners = {}
    for member in members:
        uid = member["instance"]
        gate = member.get("admission")
        check(uid not in owners and gate and member["serving_port"] == port
              and not gate["quarantined"], "missing, quarantined or duplicate frontend")
        owners[uid] = member
    return owners


def assess(before, after, reply, count, port):
    """A 200 alone is insufficient. Require real admission counters and a stable launch."""
    first = inventory(before, port)
    last = inventory(after, port)
    check(first.keys() == last.keys() and before["session"] == after["session"]
          and before["code"] == after["code"] and after["code"] in ("READY", "GROUP_READY", "API_ONLY"),
          "serving processes changed or have not recovered")
    check(reply.get("code") == "TRIAL_RESTORED" and reply.get("baseline_restored") is True
          and not reply.get("replayed") and before["revision"] == reply.get("revision") == after["revision"]
          and after["transactions_started"] == before["transactions_started"] + 1,
          "expected exactly one fresh, verified trial")
    held = []
    for key in sorted(first):
        prior, current = first[key], last[key]
        a, b = prior["admission"], current["admission"]
        check(prior["pid"] == current["pid"] and b["open"] and not b["waiting"] and not current["requests"]
              and prior["publications"] == current["publications"] and a["expired"] == b["expired"]
              and a["rejected"] == b["rejected"], "ingress did not recover cleanly")
        held.append(b["held"] - a["held"])
    check(sum(held) == count and min(held) >= 0, "unable to attribute every arrival to the closed gate")
    return held


async def probe(http, args, port):
    initial = await request(args.target, "status", timeout=10)
    first = inventory(initial, port)
    check(initial["code"] in ("READY", "GROUP_READY", "API_ONLY") and all(
        not m["requests"] and m["admission"]["open"] and not m["admission"]["waiting"]
        and m["admission"]["capacity"] >= args.queued for m in first.values()),
        "start on an isolated idle deployment with sufficient queue capacity")
    launch = initial["session"]

    async def control(action, **fields):
        return await request(args.target, action, session=launch, timeout=args.timeout, **fields)

    async def stream():
        return (await _wave(http, args.model, [PROMPT], args.tokens))[0]

    async def cohort():
        # Compare released arrivals with an equally sized request burst.
        # The engine can batch them differently, so keep both controls.
        return await asyncio.gather(*(stream() for _ in range(args.queued)))

    async def wait_until(predicate, activity):
        deadline = time.monotonic() + min(args.timeout, 30)
        while time.monotonic() < deadline:
            state = await control("status")
            owners = inventory(state, port)
            check(owners.keys() == first.keys(), "frontend replaced during test")
            if predicate(owners.values()) and not activity.done():
                return
            if activity.done():
                break
            await asyncio.sleep(.04)
        raise ValueError("did not observe the required live transition")

    previous = await control("receipt", request_id=args.request_id)
    check(previous.get("code") == "UNKNOWN_REQUEST", "request ID already used, query its receipt")
    reference = await stream()
    before_burst = await cohort()
    running = asyncio.create_task(stream())
    tasks = [running]
    try:
        await wait_until(lambda members: any(m["requests"] for m in members), running)
        start = time.monotonic()
        trial = asyncio.create_task(control("trial", request_id=args.request_id, plan_id=args.plan,
                                            expected_revision=initial["revision"], on_busy="drain"))
        tasks.append(trial)
        await wait_until(lambda members: all(not m["admission"]["open"] for m in members), trial)
        closed = time.monotonic()
        arrivals = [asyncio.create_task(stream()) for _ in range(args.queued)]
        tasks.extend(arrivals)
        reply = await trial
        finished = time.monotonic()
        in_flight = await running
        queued = await asyncio.gather(*arrivals)
        after_burst = await cohort()
        recovered = await stream()
        final = await control("status")
        check(reply.get("request_id") == args.request_id
              and reply == await control("receipt", request_id=args.request_id), "unconfirmed trial receipt")
        held = assess(initial, final, reply, args.queued, port)
        streams = [in_flight, *queued, recovered]
        expected = [reference, *before_burst, reference]
        equal = [s[0] == base[0] for s, base in zip(streams, expected)]
        stable = [prior[0] == post[0] for prior, post in zip(before_burst, after_burst)]
        verdict = "VERIFIED" if all(equal) else "OUTPUT_MISMATCH"
        if not all(stable):
            verdict = "INCONCLUSIVE"
        return {"code": verdict, "trial": reply["code"],
                "session_digest": digest(launch), "request_id": args.request_id, "plan": args.plan,
                "revision": final["revision"], "queued": args.queued, "held_per_frontend": held,
                "closed_observed_after_s": closed - start, "trial_s": finished - start,
                "answer_match": equal, "burst_controls_match": stable,
                "queued_match_serial": [s[0] == reference[0] for s in queued],
                "burst_before_ttft_ms": [s[1] for s in before_burst],
                "burst_after_ttft_ms": [s[1] for s in after_burst], "reference_ttft_ms": reference[1],
                "inflight_ttft_ms": in_flight[1], "queued_ttft_ms": [s[1] for s in queued],
                "recovered_ttft_ms": recovered[1]}
    finally:
        # Do not cancel an in-flight control RPC when an HTTP probe fails.
        await asyncio.gather(*tasks, return_exceptions=True)


async def run(args):
    import httpx
    host, port = _address(args.base_url)
    check(not args.base_url.rstrip("/").endswith("/rsi") and 1 <= args.queued <= 32
          and 2 <= args.tokens <= 256 and 1 <= args.timeout <= 1800, "invalid traffic parameters")
    url = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"
    key = os.getenv("VLLM_API_KEY")
    async with httpx.AsyncClient(base_url=url, timeout=args.timeout, trust_env=False,
                                 headers={"Authorization": "Bearer " + key} if key else {}) as http:
        return await probe(http, args, port)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "plan", "request-id", "model", "base-url"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--queued", type=int, default=4)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf-8") as out:
        try:
            result = asyncio.run(run(args))
        except Exception as exc:
            result = {"code": "UNCONFIRMED", "request_id": args.request_id, "error": type(exc).__name__,
                      "reason": str(exc)[:200] if isinstance(exc, ValueError) else "inspect the trial receipt"}
        json.dump(result, out, allow_nan=False)
    print(json.dumps(result))
    return 0 if result["code"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

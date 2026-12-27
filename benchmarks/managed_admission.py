"""Isolate the open ASGI gate's per-request cost, without HTTP, a model or an NPU."""

import argparse
import asyncio
import json
from statistics import median
from time import perf_counter_ns

from vllm_ascend_hotreload.live.plugin import Admission, Gate


async def measure(iterations=20000, rounds=11, chunks=1):
    """Interleave direct and managed calls to the same synthetic streaming app."""
    if not (1 <= iterations <= 1_000_000 and 3 <= rounds <= 51 and 1 <= chunks <= 512):
        raise ValueError("invalid sampling parameters")

    gate = Gate(capacity=256)
    scope = {"type": "http", "method": "POST", "path": "/v1/completions"}
    start = {"type": "http.response.start", "status": 200}
    frame = {"type": "http.response.body", "body": b"data", "more_body": True}
    end = {"type": "http.response.body", "body": b"", "more_body": False}

    async def receive():
        raise AssertionError("the gate must not consume request data")

    async def send(_):
        return

    async def stream(actual, incoming, outgoing):
        if actual is not scope or incoming is not receive or outgoing is not send:
            raise AssertionError("the open gate should pass every ASGI callback through unchanged")
        await outgoing(start)
        for _ in range(chunks):
            await outgoing(frame)
        await outgoing(end)

    managed = Admission(stream, gate, exempt_management=False)

    async def time_calls(target, n):
        begin = perf_counter_ns()
        for _ in range(n):
            await target(scope, receive, send)
        return (perf_counter_ns() - begin) / n

    for target in (stream, managed):
        await time_calls(target, min(2000, iterations))

    samples = []
    for index in range(rounds):
        outer, inner = (stream, managed) if index % 2 == 0 else (managed, stream)
        a = await time_calls(outer, iterations)
        b = await time_calls(inner, iterations)
        c = await time_calls(outer, iterations)
        direct, wrapped = ((a + c) / 2, b) if index % 2 == 0 else (b, (a + c) / 2)
        samples.append({"direct_ns": direct, "managed_ns": wrapped, "extra_ns": wrapped - direct})
        if gate.requests or not gate.idle.is_set() or gate.held or gate.rejected:
            raise AssertionError("unexpected admission state")
        await asyncio.sleep(0)
    return {"kind": "open_gate_only", "chunks": chunks, "iterations": iterations, "samples": samples,
            "median_ns_per_request": {k: median(r[k] for r in samples) for k in samples[0]}}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--chunks", nargs="+", type=int, default=[1, 32, 128])
    args = parser.parse_args()
    print(json.dumps([await measure(args.iterations, args.rounds, n) for n in args.chunks]))


if __name__ == "__main__":
    asyncio.run(main())

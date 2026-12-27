"""Fenced Mooncake P→D probes. Raw connector metadata is ephemeral, never evidence."""

import asyncio
import uuid

from ..live.transaction import Refused, Uncertain, _answer, pause, resume
from .ipc import MAX_IN, encode
from .pd_transfer import PRODUCER, CONSUMER
from .planner import digest


def checked(condition, message):
    if not condition:
        raise Refused(message)


def fixture(index, length):
    # Interleave distinct prefixes so one DP route cannot reuse another's KV.
    return [101 + (index + 19 * i) % 149 for i in range(length)]


def confirmed(proof, link, action, previous=None):
    stages = {"trial": ("before", "candidate", "restored"), "apply": ("before", "candidate"),
              "rollback": ("restored",)}[action]
    if type(proof) is not dict or set(proof) != set(stages):
        return False
    for name in stages:
        row = proof[name]
        if type(row) is not dict or row.get("passed") is not True or type(row.get("routes")) is not list:
            return False
        routes = row["routes"]
        if len(routes) != max(link["p_dp"], link["d_dp"]) or row.get("signature") != digest(routes):
            return False
        if name == "before":
            previous = row["signature"]
        if previous != row["signature"]:
            return False
        for i, item in enumerate(routes):
            if (type(item) is not dict or item.get("prefill") != i % link["p_dp"]
                    or item.get("decode") != i % link["d_dp"] or type(item.get("loaded")) is not int
                    or not 0 < item["loaded"] <= link["length"]
                    or not all(type(item.get(k)) is str and len(item[k]) == 64 for k in ("p_output", "d_output"))):
                return False
    return True


async def quiet(group, *, timeout=15):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        rows = await group.transfer("status")
        if any(row.get("observing") is not False for row in rows):
            raise Uncertain("a remote KV receive observer is still active")
        if len(rows) == group.dp and all(row.get("idle") is True for row in rows):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise Uncertain("KV transfer or delayed block release is still pending")
        await asyncio.sleep(.05)


def handoff(meta):
    """Validate what the V1 scheduler emits. Never fabricate a transfer on error."""
    checked(type(meta) is dict and meta.get("do_remote_prefill") is True
            and meta.get("do_remote_decode") is False, "prefill did not request a remote KV load")
    blocks = meta.get("remote_block_ids")
    checked(type(blocks) in (list, tuple) and bool(blocks)
            and all(type(row) in (list, tuple) for row in blocks) and any(blocks)
            and all(type(i) is int and i >= 0 for row in blocks for i in row), "no usable prefill KV blocks")
    checked(all(type(meta.get(k)) is str and meta[k] for k in ("remote_request_id", "remote_engine_id", "remote_host"))
            and type(meta.get("remote_port")) is int and 0 < meta["remote_port"] <= 65535,
            "incomplete Mooncake transfer metadata")
    checked(len(encode(meta)) < MAX_IN - 2048, "Mooncake handoff exceeds local transport capacity")
    return meta


async def generate(c, tokens, rank, count, params):
    from vllm import SamplingParams
    sampling = SamplingParams(temperature=0, ignore_eos=True, min_tokens=1, max_tokens=count,
                              logprobs=3, extra_args={"kv_transfer_params": params})
    route = {"data_parallel_rank": rank} if c.group.dp > 1 else {}
    q = await c.client.add_request("rsi-pd-" + uuid.uuid4().hex, {"prompt_token_ids": tokens}, sampling, **route)
    try:
        while True:
            result = await q.get()
            if result.finished:
                break
    except BaseException:
        await asyncio.wait_for(c.client.abort(q.request_id, internal=True), 15)
        raise
    finally:
        q.close()
    checked(result.prompt_token_ids == tokens, "paired prompt token IDs changed")
    checked(len(result.outputs) == 1 and len(result.outputs[0].token_ids) == count
            and len(result.outputs[0].logprobs or []) == count, "incomplete paired output")
    return result, digest(_answer(result, count))


async def step(c, role, body):
    """Both the local leader and the peer leader execute this same bounded probe."""
    action = body["step"]
    if action == "ready":
        rows = await c.group.transfer("status")
        ready = len(rows) == c.group.dp and all(
            row.get("idle") is True and row.get("observing") is False for row in rows)
        return {"idle": ready}
    if action == "clear":
        await quiet(c.group)
        # The local engine already clears prefix pages at both ends of probe().
        # The companion's inner gate is unused and its HTTP gates are fenced.
        if c.gate.open:
            await pause(c)
            await resume(c)
            if await c.client.is_paused():
                raise Uncertain("companion did not resume after prefix reset")
        return {"idle": True}
    index, length = body["index"], body["length"]
    checked(type(index) is int and index >= 0 and type(length) is int and 2 <= length <= 4096
            and length + 3 <= c.client.vllm_config.model_config.max_model_len, "invalid pair probe shape")
    tokens = fixture(index, length)
    rank = index % c.group.dp
    if role == PRODUCER and action == "produce":
        params = {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
                  "remote_block_ids": None, "remote_host": None, "remote_port": None}
        result, output = await asyncio.wait_for(generate(c, tokens, rank, 1, params), 120)
        return {"output": output, "rank": rank, "meta": handoff(result.kv_transfer_params)}
    checked(role == CONSUMER and action == "consume", "invalid P/D role or phase")
    params = handoff(body["meta"])
    tag = uuid.uuid4().hex
    arms = await c.group.transfer("arm", dp=rank, tx=tag, remote_id=params["remote_request_id"])
    if [r.get("selected") for r in arms] != [i == rank for i in range(c.group.dp)]:
        raise Uncertain("receive observer did not bind the selected DP core")
    try:
        _, output = await asyncio.wait_for(generate(c, tokens, rank, 3, params), 120)
    finally:
        result = await c.group.transfer("finish", dp=rank, tx=tag)
    if [r.get("selected") for r in result] != [i == rank for i in range(c.group.dp)]:
        raise Uncertain("receive observation ownership changed")
    receipt = result[rank]
    checked(receipt["receives"] == 1 and receipt["failed"] is False
            and 0 < receipt["loaded"] <= length, "no verified remote KV load on the selected decoder")
    return {"output": output, "rank": rank, "loaded": receipt["loaded"]}


class PairedProbe:
    def __init__(self, c, link, remote, *, previous=None):
        self.c, self.link, self.remote = c, link, remote
        self.previous = previous

    async def _wave(self):
        c, link = self.c, self.link

        async def run(role, body):
            if role == link["role"]:
                return await step(c, role, body)
            return await self.remote(body)

        async def clear():
            for role in (CONSUMER, PRODUCER):
                if (await run(role, {"step": "clear"})).get("idle") is not True:
                    raise Uncertain("incomplete paired drain")

        await clear()
        routes = []
        try:
            for index in range(max(link["p_dp"], link["d_dp"])):
                inputs = {"index": index, "length": link["length"]}
                p = await run(PRODUCER, {"step": "produce", **inputs})
                d = await run(CONSUMER, {"step": "consume", "meta": p["meta"], **inputs})
                checked((p["rank"], d["rank"]) == (index % link["p_dp"], index % link["d_dp"]),
                        "different paired route")
                routes.append({"prefill": p["rank"], "decode": d["rank"], "loaded": d["loaded"],
                               "p_output": p["output"], "d_output": d["output"]})
        finally:
            # A failed transfer may still leave P holding pages. Releasing while
            # those pages are live would make any subsequent rollback unsafe.
            await clear()
        return routes

    async def probe(self, out, stage):
        c = self.c
        if c.gate.open:
            raise Uncertain("missing local admission fence")
        proof = out.setdefault("pd", {})
        await resume(c)
        try:
            routes = await self._wave()
            signature = digest(routes)
            if stage == "before":
                self.previous = signature
            passed = signature == self.previous
            result = {"passed": passed, "signature": signature, "routes": routes}
        except Refused as exc:
            result = {"passed": False, "reason": str(exc)[:200]}
        except Exception:
            raise Uncertain("P/D verification could not confirm the transfer") from None
        finally:
            await pause(c)
        proof[stage] = result
        if stage == "restored" and not result["passed"]:
            raise Uncertain("restored P/D probe differs or lacks receive evidence")
        return result["passed"]

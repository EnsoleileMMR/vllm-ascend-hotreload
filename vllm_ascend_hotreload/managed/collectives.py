"""One caller per deployment, one acknowledged utility per EngineCore.

DPLBAsyncMPClient.call_utility_async broadcasts to all engines and discards all
but the first response. This module deliberately requires the all-results API.
The engine_index of an independent DP engine survives its local DP reconfigure.
"""

import asyncio
import os
import uuid

from ..live.transaction import Refused, Uncertain

_READS = frozenset(("status", "sites", "source_targets", "plan", "kv_format", "boot_status"))
_WORKER_ACTIONS = _READS | {"trial_buffers", "probe", "scores", "boot_targets", "prepare", "install", "rebuild",
                            "exercise", "seal", "collect", "recover_close", "commit", "abort", "retire",
                            "agent_worker"}
_SCHEDULER_ACTIONS = frozenset(("status", "end_verification", "plan", "reset_metrics", "source_inventory",
                                "source_phase"))


def eligible(client, info):
    """Detect the adapter without issuing any RPC at startup."""
    topology = info["topology"]
    p = client.vllm_config.parallel_config
    allowed = {"needs_all_frontend_fence", "needs_group_coordinator"}
    if info.get("features", {}).get("paired"):
        allowed.add("unverified_kv_transfer")
    if (set(info["restrictions"]) - allowed
            or topology["nodes"] != 1 or topology["pp"] != 1
            or getattr(p, "data_parallel_external_lb", False)
            or getattr(p, "data_parallel_hybrid_lb", False)):
        return False
    core = getattr(client, "engine_core", None)
    return (callable(getattr(core, "call_utility_all_async", None))
            and callable(getattr(core, "get_engine_ranks", None))
            and all(callable(getattr(client, name, None)) for name in (
                "add_request", "resume_generation", "pause_generation", "is_paused",
                "get_num_unfinished_requests")))


def utility(core, payload: dict) -> dict:
    """Runs in the serialized utility loop on each EngineCoreProc."""
    from ..live_scheduler import _drained, _rsi_scheduler
    if not os.getenv("ASCEND_HOTRELOAD_SESSION"):
        return {"ok": False, "error": "named deployment required"}
    index = core.engine_index
    if not hasattr(core, "_rsi_identity"):
        core._rsi_identity = uuid.uuid4().hex
    stamp = {"call": payload["call"], "dp": index, "core": core._rsi_identity}
    try:
        local = core.vllm_config.parallel_config
        size = local.tensor_parallel_size * getattr(local, "prefill_context_parallel_size", 1)
        owner = payload["owners"]
        if (not 0 <= index < payload["dp"] or size != payload["width"]
                or local.data_parallel_size not in (1, payload["dp"])
                or local.pipeline_parallel_size != 1
                or (owner and owner[index] != core._rsi_identity)):
            raise Uncertain("different engine membership or worker layout")
        kind = payload["kind"]
        action = payload["action"]
        body = payload["body"]
        if kind == "transfer" and action in ("status", "arm", "finish"):
            from .pd_transfer import utility as transfer
            value = transfer(core, action, body)
        elif kind == "limits" and action in ("prepare", "install", "abort", "commit"):
            from .group_limits import phase
            value = phase(core, action, body)
        elif getattr(core, "_rsi_limits_pending", None):
            raise Uncertain("pending limits transaction")
        elif kind == "scheduler" and action in _SCHEDULER_ACTIONS:
            value = _rsi_scheduler(core, {**body, "action": action}, group=True)
        elif kind == "worker" and action in _WORKER_ACTIONS:
            if action not in _READS and not _drained(core):
                raise Uncertain("worker mutation outside the verified drain")
            from .worker_rpc import method
            value = core.collective_rpc(method(), 180, (action, body, stamp), {})
        else:
            raise ValueError("unknown group action")
        return {**stamp, "ok": True, "result": value}
    except Exception as exc:
        return {**stamp, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}


class AllCores:
    def __init__(self, client, topology):
        self.client = client
        self.dp = topology["dp"]
        self.width = topology["tp"] * topology.get("pcp", 1)
        self.owners = []

    def _membership(self):
        engines = self.client.engine_core.get_engine_ranks()
        if (not all(type(i) is int for i in engines)
                or list(engines) != list(range(self.dp))):
            raise Uncertain("expected the entire ordered DP group")

    async def _call(self, kind, action, body):
        self._membership()
        token = uuid.uuid4().hex
        payload = {"call": token, "dp": self.dp, "width": self.width, "kind": kind,
                   "action": action, "body": body, "owners": list(self.owners)}
        if not self.owners and action not in _READS:
            raise Uncertain("no verified engine identities")
        replies = await asyncio.wait_for(
            self.client.engine_core.call_utility_all_async("rsi_group", payload), 200)
        self._membership()
        by_rank = {}
        for reply in replies:
            if (not isinstance(reply, dict) or reply.get("ok") is not True or reply.get("call") != token
                    or not isinstance(reply.get("core"), str) or not reply["core"]
                    or type(reply.get("dp")) is not int or reply["dp"] in by_rank):
                raise Uncertain("missing, duplicate, failed or late EngineCore acknowledgment")
            by_rank[reply["dp"]] = reply
        if sorted(by_rank) != list(range(self.dp)):
            raise Uncertain("incomplete DP result set")
        rows = [by_rank[i] for i in range(self.dp)]
        owners = [row["core"] for row in rows]
        if len(set(owners)) != self.dp or (self.owners and owners != self.owners):
            raise Uncertain("EngineCore identity changed")
        self.owners = owners
        return rows

    async def workers(self, action, data):
        rows = await self._call("worker", action, data)
        flat = []
        for row in rows:
            stamp = {k: row[k] for k in ("core", "dp", "call")}
            local = {}
            for reply in row["result"]:
                if (not isinstance(reply, dict) or reply.get("rsi_ack") != stamp
                        or type(reply.get("rank")) is not int or reply["rank"] in local):
                    raise Uncertain("invalid or late Worker acknowledgment")
                local[reply["rank"]] = reply
            if sorted(local) != list(range(self.width)):
                raise Uncertain(f"incomplete Worker set on DP {row['dp']}")
            for rank in range(self.width):
                normalized = dict(local[rank])
                del normalized["rsi_ack"]
                normalized["rank"] = row["dp"] * self.width + rank
                flat.append(normalized)
        return flat

    async def scheduler(self, action, options):
        if action in ("apply", "rollback"):
            from .group_limits import change
            return await change(self, action, options)
        if action not in _SCHEDULER_ACTIONS:
            raise Refused("unsupported operation on the grouped scheduler")
        rows = await self._call("scheduler", action, options)
        if action == "source_phase":
            owners = [row["result"]["owners"][0] for row in rows]
            if any(p["rank"] != row["dp"] or len(row["result"]["owners"]) != 1
                   for row, p in zip(rows, owners)):
                raise Uncertain("wrong scheduler participant")
            return {"ok": True, "code": "OK", "owners": owners}
        if action == "source_inventory":
            processes = []
            for row in rows:
                value = row["result"]
                if (value.get("ok") is not True or len(value.get("processes", [])) != 1
                        or value["processes"][0].get("dp") != row["dp"]):
                    raise Uncertain("incomplete EngineCore inventory")
                processes.extend(value["processes"])
            return {"ok": True, "code": "OK", "processes": processes}
        return self.consensus([row["result"] for row in rows])

    async def transfer(self, action, **fields):
        rows = await self._call("transfer", action, fields)
        return [row["result"] for row in rows]

    @staticmethod
    def consensus(states):
        consensus = [{k: v for k, v in value.items() if k != "metrics"} for value in states]
        if not all(value == consensus[0] for value in consensus):
            raise Uncertain("EngineCores disagree on the scheduler state")
        return {**states[0], "per_core_metrics": [v.get("metrics") for v in states]}

    def identity(self):
        return [{"dp": rank, "instance": uid, "workers": list(range(rank*self.width, (rank+1)*self.width))}
                for rank, uid in enumerate(self.owners)]

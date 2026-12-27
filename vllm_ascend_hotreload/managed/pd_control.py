"""One-sided changes with a peer verification lease over a private Unix socket.

The peer can only hold its ingress and run a fixed canary. It cannot install a
candidate on behalf of the initiating deployment. Missing decisions leave both
ingresses closed. No lease expiry can silently resume incompatible traffic.
"""

import asyncio
from pathlib import Path
import re

from .frontends import FrontendGroup
from .ipc import CONTROL, call, directory
from .kv_format import compare
from .pd_transfer import CONSUMER, PRODUCER
from .planner import Rejected, digest


def peer_path(peer):
    path = Path(peer)
    if path.is_absolute():
        return path
    return directory(peer) / CONTROL


def leader(group):
    return min(group.members, key=lambda item: item[1]["instance"])


async def info(group):
    if not group.engines or not group.state["features"].get("paired"):
        raise Rejected("PAIR_UNAVAILABLE", "peer requires an enabled all-core adapter")
    path, first = leader(group)
    report = await call(path, {"action": "kv-format", "instance": first["instance"], "body": {}}, timeout=220)
    if report.get("code") != "KV_FORMAT" or report.get("source") != "workers":
        raise Rejected("KV_UNVERIFIED", "expected a KV format record from all Workers")
    return {"instance": group.state["instance"], "revision": group.state["revision"], "kv": report}


def link(local, remote):
    """Freeze both memberships and the peer revision. No connector addresses."""
    role = local["kv"]["connector"]["role"]
    p, d = (local, remote) if role == PRODUCER else (remote, local)
    try:
        check = compare(p["kv"], d["kv"])
    except (KeyError, TypeError, ValueError) as exc:
        raise Rejected("KV_UNVERIFIED", "invalid paired KV records") from exc
    if (check["code"] != "KV_MATCH" or p["kv"]["connector"]["role"] != PRODUCER
            or d["kv"]["connector"]["role"] != CONSUMER):
        raise Rejected(check["code"] if check["code"] != "KV_MATCH" else "KV_UNVERIFIED",
                       "paired roles and all KV format fields must be verified")
    block = p["kv"]["format"]["block_size"]
    if type(block) is not int or block <= 0 or 2 * block + 1 > 4096:
        raise Rejected("KV_UNVERIFIED", "no bounded paired prompt for this page size")
    return {
        "role": role, "peer_stamp": digest(remote), "peer_revision": remote["revision"],
        "peer_instance": remote["instance"], "local_format": local["kv"]["fingerprint"],
        "p_dp": p["kv"]["topology"]["dp"], "d_dp": d["kv"]["topology"]["dp"],
        "length": max(65, block * 2 + 1),
    }


async def invoke(peer, fields):
    return await call(peer_path(peer), {"action": "pd_internal", **fields}, timeout=300)


async def remote_step(peer, tx, body):
    from ..live.transaction import Refused, Uncertain
    result = await invoke(peer, {"op": "step", "tx": tx, "body": body})
    if result["code"] == "REJECTED":
        raise Refused("paired probe could not verify a transfer")
    if result["code"] != "OK":
        raise Uncertain("unconfirmed peer probe")
    return result["value"]


class Companion:
    """One long-lived participant per supervisor. State never travels on the inference port."""

    def __init__(self, owner, peer):
        self.owner, self.peer = owner, peer
        self.active = None
        self.failed = False

    async def plan(self, group):
        remote = await invoke(self.peer, {"op": "info"})
        if remote["code"] != "OK":
            raise Rejected(remote["code"], "peer is not ready for an exclusive P/D probe")
        result = link(await info(group), remote["value"])
        group.companion = self
        group.link = result
        return result

    async def reserve(self, group, policy):
        response = await invoke(self.peer, {"op": "reserve", "tx": group.tx,
                                          "stamp": group.link["peer_stamp"], "policy": policy})
        if response["code"] in ("BUSY", "STALE_PLAN", "REJECTED"):
            raise Rejected(response["code"], "peer cannot reserve this revision")
        if response["code"] != "OK" or response.get("tx") != group.tx:
            raise ConnectionError("unconfirmed P/D reservation")

    async def release(self, group):
        response = await invoke(self.peer, {"op": "release", "tx": group.tx})
        if response["code"] != "OK" or response.get("tx") != group.tx:
            raise ConnectionError("unconfirmed P/D release")

    async def isolate(self, group):
        # Best effort only. A lost connection always leaves the participant's
        # existing lease closed until explicit operator recovery.
        try:
            await asyncio.wait_for(invoke(self.peer, {"op": "isolate", "tx": group.tx}), 5)
        except Exception:
            pass

    async def _step(self, body):
        path, state = leader(self.active)
        return await call(path, {"action": "pd_step", "instance": state["instance"],
                                 "body": {"tx": self.active.tx, "request": body}}, timeout=230)

    async def handle(self, msg):
        if self.failed or self.owner.uncertain:
            return {"code": "RECOVERY_REQUIRED"}
        if self.owner.lock.locked():
            return {"code": "BUSY"}
        async with self.owner.lock:
            try:
                return await self._handle(msg)
            except Exception:
                if self.active is not None:
                    self.failed = True
                    return {"code": "RECOVERY_REQUIRED"}
                return {"code": "PAIR_UNAVAILABLE"}

    async def _handle(self, msg):
        op = msg.get("op")
        tx = msg.get("tx")
        if op in ("info", "reserve"):
            if self.active:
                return {"code": "BUSY"}
            members = await self.owner.discover()
            if not members:
                return {"code": "STARTING"}
            group = FrontendGroup(members)
            if group.state["publications"]:
                return {"code": "BUSY"}
            value = await info(group)
            if op == "info":
                return {"code": "OK", "value": value}
            if msg.get("stamp") != digest(value):
                return {"code": "STALE_PLAN"}
            if (type(tx) is not str or not re.fullmatch("[a-f0-9]{32}", tx)
                    or msg.get("policy") not in ("drain", "refuse")):
                return {"code": "REJECTED"}
            group.tx = tx
            self.active = group
            self.probing = False
            try:
                await group.phase("fence", epoch=group.state["revision"], policy=msg["policy"])
                ready = await self._step({"step": "ready"})
                if ready.get("code") != "OK" or ready.get("value", {}).get("idle") is not True:
                    raise Rejected("BUSY", "peer has not drained pending KV transfers")
            except Rejected:
                await group.phase("cancel")
                self.active = None
                return {"code": "BUSY"}
            self.owner.transactions_started += 1
            return {"code": "OK", "tx": tx}
        if not self.active or tx != self.active.tx:
            return {"code": "STALE_INSTANCE"}
        if op == "isolate":
            self.failed = True
            return {"code": "RECOVERY_REQUIRED"}
        if op == "step":
            self.probing = True
            result = await self._step(msg["body"])
            if result.get("code") not in ("OK", "REJECTED"):
                self.failed = True
            return result
        if op == "release":
            idle = await self._step({"step": "clear" if self.probing else "ready"})
            if idle.get("code") != "OK" or idle.get("value", {}).get("idle") is not True:
                self.failed = True
                return {"code": "RECOVERY_REQUIRED"}
            await self.active.phase("cancel")
            self.active = None
            return {"code": "OK", "tx": tx}
        return {"code": "INVALID_ACTION"}

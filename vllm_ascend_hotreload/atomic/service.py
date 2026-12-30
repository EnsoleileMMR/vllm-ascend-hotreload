"""Service endpoint for the V3 protocol. All writes are serialized by the live engine lock."""
import asyncio
from collections import OrderedDict
import logging
from time import monotonic
from uuid import uuid4

from .protocol import Invalid, require, result, TICKET_TARGET
from . import selection
from .transaction import Candidate, rollback_info, stable, preflight, stamp
from ..live import transaction as tx
from ..live.tool_service import isolate


class State:
    def __init__(self):
        self.slot = self.point = self.facts = self.restored_link = None
        self.previous = {}
        self.local_replies = set()
        self.captures = []
        self.tickets = OrderedDict()
        self.observations = None

    def arm(self, c, data):
        arm_id = uuid4().hex
        ticket = dict(data, id=arm_id, version=c.epoch, expires=monotonic()+60)
        self.tickets[arm_id] = ticket
        while len(self.tickets) > 32:
            self.tickets.popitem(last=False)
        return result("arm", "OBSERVER_ARMED", observe_id=arm_id, expires_in_ms=60000,
                      cost={"requests": 0}, gate_open=c.gate.open)

    def ticket(self, c, data, action, rebuild):
        key = data.get("observe_id")
        if key is None:
            return None
        t = self.tickets.get(key)
        subject = TICKET_TARGET[action]
        require(t and t["owner"] == data["owner"] and t["version"] == c.epoch and monotonic() < t["expires"]
                and t.get("on", "apply") == action and t[subject] == data[subject],
                "capture ticket does not match this operation", "STALE_EVIDENCE")
        require(rebuild, "no planned graph construction", "NOT_APPLICABLE")
        self.tickets.pop(key)
        return dict({k: t[k] for k in ("checks", "objects", "descriptors", "ranks", "id", "selection")
                     if k in t}, instance=c.instance)


def status(c, data):
    a = c._atomic
    slot = a.slot
    pending = getattr(c, "_waiting_release", None)
    if data.get("tx_id") and (not slot or data["tx_id"] != slot.tx_id):
        require(data["tx_id"] == a.previous.get("tx_id"), "unknown transaction", "STALE_TX")
        return result("status", "STATUS", **a.previous, current=c.active_digest,
                      gate_open=c.gate.open, isolated=bool(c.quarantined))
    if slot:
        view = slot.view()
        if pending:
            view.update(state="DECIDED", release_pending=True)
        if c.quarantined:
            view.update(state="QUARANTINED", resident=None)
        return result("status", "STATUS", **view, isolated=bool(c.quarantined))
    return result("status", "STATUS", state="QUARANTINED" if c.quarantined else "BUSY" if c.lock.locked() else "STABLE",
                  gate_open=c.gate.open, isolated=bool(c.quarantined), published=c.active_digest,
                  resident=c.active_digest if c.gate.open else None, revision=c.epoch,
                  checkpoint_start=getattr(c, "_checkpoint_start", None),
                  capabilities=["structural", "light", "single", "checkpoint", "capture_ticket"],
                  limits=dict(idle_ms=5000, max_idle_ms=10000, generated_tokens=128, recovery_reserve_ms=15000))


async def dispatch(c, op, data):
    a = c._atomic
    if op == "status":
        return dict(status(c, data), features=selection.features())
    if op == "isolate":
        isolate(c, "controller could not confirm V3 operation")
        return result(op, "QUARANTINED", isolated=True, gate_open=False)
    if op in ("last", "recorded"):
        from .observe import read
        return read(c, op, data)
    if op in ("arm", "collect") and "selection" in data:
        data = selection.expand(op, data)
    require(not c.quarantined, "unconfirmed operation", "QUARANTINED")
    require(not c.lock.locked(), "management operation active", "TX_BUSY")
    async with c.lock:
        slot = a.slot
        if op == "release":
            require(slot and getattr(c, "_waiting_release", None) is slot, "no decision", "COMMIT_UNKNOWN")
            return await slot.release(data)
        require(not getattr(c, "_waiting_release", None), "unacknowledged decision", "TX_BUSY")
        require(data.get("expected_revision", c.epoch) == c.epoch, "different epoch", "STALE_REVISION")
        require(not c.epoch or getattr(c, "_atomic_mode", False), "earlier protocol history", "INCOMPATIBLE_HISTORY")
        if op in ("rollback.status", "rollback.info"):
            return result(op, "RECOVERY_STATUS" if op.endswith("status") else "RECOVERY_INFO",
                          **rollback_info(c, detail=op.endswith("info")))
        if op == "arm":
            require(all(rank < c.tp for rank in data.get("ranks", ())), "rank outside deployment")
            if data.get("on") == "abort":
                require(slot and slot.owner == data["owner"] and slot.tx_id == data["tx_id"],
                        "invalid candidate", "NOT_OWNER")
            else:
                require(not slot, "candidate active", "TX_BUSY")
            return a.arm(c, data)
        if op in ("abort", "commit", "collect") and data.get("tx_id"):
            require(slot, "no pending candidate", "STALE_TX")
            slot.claim(data)
            try:
                if op == "abort":
                    capture = a.ticket(c, data, op, slot.graphs)
                    return await slot.restore(op, "ABORTED", capture=capture)
                if op == "commit":
                    return await slot.commit(data.get("dry_run", False))
                from .observe import observe
                answer = await observe(c, op, data, slot=slot)
            except Invalid:
                slot.renew()
                raise
            except tx.Refused as exc:
                return await slot.restore(op, "RESTORED_AFTER_ERROR", str(exc))
            slot.renew()
            return dict(answer, **slot.view())
        require(not slot and c.gate.open and not getattr(c, "_candidate", None), "busy service", "TX_BUSY")
        if op == "install":
            action = "restore" if "checkpoint_id" in data else "apply"
            body = dict(data, capture=a.ticket(c, data, action, data["runtime"]["recapture"]))
            return await Candidate(c, body).begin()
        if op in ("layout", "identity"):
            rows = await stable(c, identity=op == "identity")
            ranks = [dict(role=r["role"], rank=r["rank"], pid=r["pid"], generation=r["graph"]["rebuilds"],
                          descriptors=sorted(r["graph"]["entries"])) for r in rows]
            graph = rows[0]["graph"]
            extra = {}
            if op == "identity":
                from .sources import runtime
                extra["environment"] = runtime(c, graph)
                extra["origins"] = [r["origin"] for r in rows]
                extra["slots"] = [r["active_slots"] for r in rows]
                extra["budgets"] = [dict(rank=r["rank"], room=r["graph_limit"]-r["graph"]["rebuilds"],
                    rss_kb=r["memory"]["rss_kb"], limit_kb=r.get("rss_limit_kb")) for r in rows]
                extra["prior_recapture"] = bool((a.point or {}).get("recapture"))
            return dict(code="LAYOUT", mode=graph["kind"], ranks=ranks, participants=stamp(rows), **extra,
                        required_decode_sizes=graph["shapes"] if data.get("recapture") else [],
                        version=c.active_digest, revision=c.epoch)
        if op == "rollback.preflight":
            return await preflight(c, data)
        if op == "rollback.execute":
            check = await preflight(c, data, describe=False)
            if not check["available"]:
                return check
            point = a.point
            body = dict(data, spec=point["spec"], plan_id=point["plan_id"], runtime=point["runtime"])
            body["capture"] = a.ticket(c, dict(data, point_id=point["point_id"]), "rollback", point["recapture"])
            return await Candidate(c, body, undo=True).begin()
        if op in ("collect", "baseline", "export_reference", "import_reference"):
            from .observe import observe
            return await observe(c, op, data)
        raise Invalid("unknown V3 operation", "UNSUPPORTED_PROTOCOL")


async def handle(c, op, data):
    if not hasattr(c, "_atomic"):
        c._atomic = State()
    try:
        return await dispatch(c, op, data)
    except Invalid as exc:
        return result(op, exc.code, reason=str(exc), gate_open=c.gate.open, isolated=bool(c.quarantined))
    except tx.Refused as exc:
        if not c.gate.open:
            isolate(c, exc)
            return result(op, "QUARANTINED", reason=str(exc), gate_open=False, isolated=True)
        return result(op, exc.outcome or "NOT_APPLIED", reason=str(exc), gate_open=True)
    except (Exception, asyncio.CancelledError) as exc:
        logging.getLogger(__name__).exception("Unconfirmed V3 operation %s", op)
        if op in ("last", "recorded", "status"):
            return result(op, "REPORT_UNREADABLE", reason=type(exc).__name__)
        isolate(c, exc)
        return result(op, "QUARANTINED", reason=str(exc)[:256], gate_open=False, isolated=True)

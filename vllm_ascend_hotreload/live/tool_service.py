"""Version 2 API-side dispatcher. Only the management socket can reach this module."""
import asyncio
import logging

from . import definition_history, transaction as tx
from .candidate import Slot
from .. import rollback
from vllm_ascend_hotreload.tools.protocol import Invalid, require, result, validate
from ..verifier import application, archive, tools


def status(c, data):
    slot = getattr(c, "_candidate", None)
    selected = data.get("tx_id")
    pending = getattr(c, "_waiting_release", None)
    if pending and (not selected or pending.tx_id == selected):
        return result("status", "STATUS", tx_id=pending.tx_id, revision=pending.epoch, gate_open=False,
                      state="QUARANTINED" if c.quarantined else "DECIDED", isolated=bool(c.quarantined),
                      published=tools.content(c), decision="restore" if pending.recovery else
                      ("rollback" if pending.reverse else "commit"),
                      release_pending=True)
    if selected and (not slot or slot.tx_id != selected):
        previous = getattr(c, "_previous_tx", {})
        require(previous.get("tx_id") == selected, "unknown transaction", "STALE_TX")
        return result("status", "STATUS", **previous, current=archive.version(c), gate_open=c.gate.open)
    if slot:
        return result("status", "STATUS", **slot.view(), isolated=bool(c.quarantined))
    state = "QUARANTINED" if c.quarantined else "BUSY" if c.lock.locked() else "STABLE"
    return result("status", "STATUS", state=state, gate_open=c.gate.open, isolated=bool(c.quarantined),
                  published=tools.content(c), resident=tools.content(c) if state == "STABLE" else None,
                  history=definition_history.snapshot(c), capabilities=["LIGHT", "single", "staged"],
                  limits={"idle_ms": 5000, "max_idle_ms": 10000, "recovery_reserve_ms": 15000})


def isolate(c, reason):
    c.gate.quarantine()
    c.quarantined = str(reason)[:280] or "unconfirmed management operation"


def _reply(c, slot, engine):
    code = engine["code"]
    recovery = bool(engine.get("baseline_restored"))
    if recovery and engine.get("light", {}).get("abort_id") and not application.confirm_recovery(engine):
        raise tx.Uncertain("incomplete restoration receipt")
    if recovery and engine.get("outcome") == "ABORT_REQUESTED":
        code = "ABORTED"
    elif recovery and engine.get("outcome") == "LEASE_EXPIRED":
        code = "LEASE_EXPIRED"
    elif recovery:
        code = "RESTORED_AFTER_ERROR"
    elif code == "REJECTED" and engine.get("outcome") in ("STALE_EVIDENCE", "INCOMPLETE_BASELINE",
                                                           "INSUFFICIENT_BUDGET"):
        code = engine["outcome"]
    # A rejected commit can fail before the COMMITTING state is reached.
    # The reply must still identify the operation that requested the decision.
    action = slot.command or {"ABORTING": "abort", "COMMITTING": "commit", "INSTALLING": "apply",
                              "EXPIRING": "abort"}.get(slot.state, "collect")
    state = "QUARANTINED" if c.quarantined else code
    c._previous_tx = dict(tx_id=slot.tx_id, plan_id=slot.plan_id, state=state, decision=slot.decision,
                          tested=slot.candidate, published=tools.content(c), isolated=bool(c.quarantined),
                          restored=recovery, evidence_id=slot.last_report, reason=engine.get("reason"))
    checkpoint = engine.get("trial_buffers", {})
    return result(action, code, **c._previous_tx, gate_open=c.gate.open, revision=c.epoch,
                  checkpoint_verified=checkpoint.get("verified"),
                  resident=tools.content(c) if not c.quarantined else None,
                  integrity=rollback.integrity(engine) if recovery else None,
                  cleanup=engine.get("light", {}).get("cleanup" if not recovery else "recovery_cleanup"),
                  timings=engine.get("timings"), admission_closed_ns=engine.get("admission_closed_ns"),
                  profile=engine.get("tx_profile"),
                  interrupted=getattr(slot, "interrupted", None),
                  idle_ms=round(slot.waited * 1000, 2), engine=engine)


async def _drive(c, slot):
    try:
        _, engine = await c.handle("apply", slot.body)
        answer = _reply(c, slot, engine)
        if slot.last_report or answer.get("integrity"):
            book = tools.store(c)
            if engine["code"] == "COMMITTED" and not engine.get("trial_buffers"):
                book.remember(c, slot, engine)
            previous = book.reports.get(slot.last_report)
            # Keep the original observation immutable. Annotate the latest
            # view with the actual disposition, including voluntary discard.
            summary = previous.read() if previous else dict(action="abort", tested=slot.candidate, observations=[])
            summary.update(decision=answer["code"], active=None if c.quarantined else archive.version(c),
                           integrity=answer.get("integrity"), tx_id=slot.tx_id,
                           isolated=bool(c.quarantined), gate_open=c.gate.open, mode="LIGHT")
            book.latest = (c.light_archive.recent, archive.Record.seal(summary))
    except (Exception, asyncio.CancelledError) as exc:
        logging.getLogger(__name__).exception("Could not confirm candidate lifecycle")
        isolate(c, exc)
        answer = result("apply", "QUARANTINED", isolated=True, tx_id=slot.tx_id, reason=c.quarantined)
    finally:
        c._candidate = None
    slot.respond(answer)


async def install(c, data):
    book = tools.store(c)
    bid = data.get("baseline_id")
    if not bid:
        bid = next((key for key, ref in reversed(book.samples.items())
                    if ref.read()["plan_id"] == data["plan_id"]), None)
    reference = book.reference(bid)
    try:
        c.light_archive.read(c)
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise Invalid("cannot authenticate the parent archive", "EVIDENCE_MISSING") from exc
    require(reference["subject"] == archive.version(c) and reference["plan_id"] == data["plan_id"],
            "reference belongs to another publication", "STALE_EVIDENCE")
    require(c.gate.open and not c.lock.locked() and not c.quarantined and not getattr(c, "_candidate", None),
            "not available for installation", "TX_BUSY")
    definition_history.protect(c)
    c._candidate = slot = Slot(c, data, reference)
    slot.task = asyncio.create_task(_drive(c, slot))
    return await asyncio.shield(slot.reply)


async def _layout(c, body):
    rows = await tx.ranks(c, "status")
    tx._healthy(c, rows)
    graph = rows[0]["graph"]
    waves = tx.verification_plan(c, graph, await tx.sched(c)).waves if body["recapture"] else ()
    return dict(code="LAYOUT", mode=graph["kind"], required_decode_sizes=[n for n, _ in waves],
                ranks=[dict(role=r["role"], rank=r["rank"], pid=r["pid"],
                            generation=r["graph"]["rebuilds"], descriptors=sorted(r["graph"]["entries"]))
                       for r in rows])


async def _dispatch(c, op, data):
    slot = getattr(c, "_candidate", None)
    if op == "release":
        from .release_barrier import release
        return release(c, data)
    if op == "isolate":
        isolate(c, "controller could not confirm the publication decision")
        return result(op, "QUARANTINED", isolated=True)
    if op == "status":
        return status(c, data)
    if op == "last":
        answer = tools.last(c, detail=data.get("detail", False))
        return result(op, answer.pop("code"), **answer)
    if op in ("rollback.status", "rollback.info"):
        return rollback.status(c, op == "rollback.info")
    if op == "recorded":
        return tools.recorded(c, data, slot)
    require(not c.quarantined, "service is isolated", "QUARANTINED")
    require(not getattr(c, "_waiting_release", None), "awaiting final release", "TX_BUSY")
    require(data.get("expected_revision", c.epoch) == c.epoch, "changed revision", "STALE_REVISION")
    if op in ("commit", "abort", "collect") and data.get("tx_id"):
        require(slot, "no pending candidate", "STALE_TX")
        return await slot.submit(op, data)
    require(not slot and not c.lock.locked(), "another transaction owns the service", "TX_BUSY")
    if op == "install":
        return await install(c, data)
    if op == "reverse":
        c._tool_reverse = data["request_id"]
        try:
            _, engine = await c.handle("rollback", data)
            return engine
        finally:
            c._tool_reverse = None
    async with c.lock:
        if op == "layout":
            return await _layout(c, data)
        if op == "rollback.preflight":
            return await rollback.preflight(c)
        require(op in ("collect", "baseline"), "unsupported operation", "UNSUPPORTED_PROTOCOL")
        return await tools.collect(c, op, data)


async def handle(c, op, body):
    try:
        if op not in ("install", "layout", "isolate", "reverse", "release"):
            validate(op, {k: v for k, v in body.items() if k not in ("owner", "checkpoint")})
        return await _dispatch(c, op, body)
    except Invalid as exc:
        return result(op, exc.code, reason=str(exc))
    except (Exception, asyncio.CancelledError) as exc:
        logging.getLogger(__name__).exception("Unconfirmed V2 operation %s", op)
        if op in ("last", "recorded", "status", "rollback.status", "rollback.info", "layout"):
            return result(op, "EVIDENCE_MISSING", reason=type(exc).__name__)
        isolate(c, exc)
        report = result(op, "QUARANTINED", reason=c.quarantined, isolated=True, active=None,
                        request_id=body.get("request_id"), cleanup=dict(identity_verified=False),
                        interrupted=getattr(exc, "observation", None))
        if op in ("collect", "baseline"):
            tools.store(c).save(c, report)
        return report

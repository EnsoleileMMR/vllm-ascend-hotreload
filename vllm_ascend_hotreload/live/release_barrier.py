"""A decided publication stays behind the gate until the controller durably confirms it."""
import asyncio
from dataclasses import dataclass
from time import perf_counter

from . import definition_history, trial_state, tx_metrics
from .transaction import Uncertain
from ..verifier import application, archive
from ..contracts.identity import digest


@dataclass
class Release:
    tx_id: str
    epoch: int
    proof_id: str
    started: float
    reverse: bool
    recovery: bool
    checkpoint_id: str | None = None
    timer: asyncio.TimerHandle | None = None

    def guard(self):
        fields = {"checkpoint_id": self.checkpoint_id} if self.checkpoint_id else {}
        return dict(tx_id=self.tx_id, revision=self.epoch, proof_id=self.proof_id, **fields)


def _expired(c, pending):
    if getattr(c, "_waiting_release", None) is pending:
        c.gate.quarantine()
        c.quarantined = "controller did not acknowledge the committed revision"
        pending.timer = None


def hold(c, out, started, *, recovery=False):
    proof_id = application.recovery_id(out) if recovery else out.get("verification", {}).get("proof_id")
    if (c.gate.open or c.quarantined or getattr(c, "_waiting_release", None)
            or not proof_id):
        raise Uncertain("missing publication barrier")
    pending = Release(out["request_id"], c.epoch, proof_id, started,
                      bool(out["verification"]["plan"]["undo"]), recovery, **trial_state.attestation(out))
    c._waiting_release = pending
    pending.timer = asyncio.get_running_loop().call_later(5., _expired, c, pending)
    out.update(release_pending=True, admission_closed_ns=tx_metrics.clock()-c.gate_closed_ns,
               executor_fence_s=perf_counter()-started)


def release(c, data):
    pending = getattr(c, "_waiting_release", None)
    if (c.quarantined or c.gate.open or c.lock.locked() or pending is None
            or pending.epoch != c.epoch or data != pending.guard()):
        raise Uncertain("invalid final release acknowledgment")
    definition_history.protect(c)
    doc = c.light_archive.read(c)
    if doc is None:
        raise Uncertain("missing confirmed version")
    receipt = c.receipts[pending.tx_id]
    out = receipt[2]
    if pending.recovery:
        valid = (receipt[1] == 409 and out["code"] == "REJECTED"
                 and application.recovery_id(out) == pending.proof_id)
    else:
        valid = (receipt[1] == 200 and out["code"] == ("ROLLED_BACK" if pending.reverse else "COMMITTED")
                 and out["verification"]["proof_id"] == pending.proof_id)
    if (not valid or out.get("release_pending") is not True or out["epoch"] != c.epoch
            or trial_state.attestation(out).get("checkpoint_id") != pending.checkpoint_id):
        raise Uncertain("invalid Worker decision for release")
    # Update the latest view only. The original observation is immutable and
    # was made with the gate closed.
    book = getattr(c, "_tool_evidence", None)
    if book and pending.reverse and not pending.recovery:
        book.published_sample = None
    if book and book.latest and book.latest[0] is c.light_archive.recent:
        summary = book.latest[1].read()
        if summary.get("tx_id") == pending.tx_id:
            summary.update(gate_open=True, release_pending=False)
            book.latest = (c.light_archive.recent, archive.Record.seal(summary))
    c.journal.record("controller_verified", pending.tx_id, epoch=c.epoch, decision=digest(data))
    c.receipts.archive(pending.tx_id, {rid for rid, _ in c.history})
    pending.timer.cancel()
    c._waiting_release = None
    out["release_pending"] = False
    c.gate.open = True
    out["admission_closed_ns"] = tx_metrics.clock() - c.gate_closed_ns
    out["executor_fence_s"] = perf_counter() - pending.started
    return dict(code="RELEASED", **data, gate_open=True, admission_closed_ns=out["admission_closed_ns"],
                executor_fence_s=out["executor_fence_s"], release_pending=False)

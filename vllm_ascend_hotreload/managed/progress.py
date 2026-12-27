"""Query-only progress on the event loop that owns an active engine transaction.

Progress explains a wait. It never acknowledges a phase or authorizes a retry.
No timer, background task, model hook or per-token instrumentation is installed.
"""
from dataclasses import dataclass
import time


@dataclass
class Activity:
    request_id: str
    action: str
    started: float
    changed: float
    phase: str = "preflight"
    step: str = "validate"
    sequence: int | None = None
    total: int | None = None
    first_error: dict | None = None


def begin(c, request_id, action):
    if getattr(c, "managed", False):
        now = time.monotonic()
        c.activity = Activity(request_id, action, now, now)


def mark(c, step, *, phase=None, sequence=None, total=None):
    op = getattr(c, "activity", None)
    if op is not None:
        if phase:
            op.phase = phase
        op.step, op.changed = step, time.monotonic()
        op.sequence, op.total = sequence, total


def snapshot(c):
    op = getattr(c, "activity", None)
    if op is None:
        return None
    now = time.monotonic()
    value = {"request_id": op.request_id, "action": op.action,
             "phase": op.phase, "step": op.step,
             "elapsed_s": round(now - op.started, 3), "step_elapsed_s": round(now - op.changed, 3)}
    if op.sequence is not None:
        value.update(sequence=op.sequence, total=op.total)
    if op.first_error:
        value["first_error"] = dict(op.first_error)
    return value


def remember_error(c, exc):
    op = getattr(c, "activity", None)
    if op is not None and op.first_error is None:
        op.first_error = {**snapshot(c), "error_type": type(exc).__name__}


def finish(c, result):
    if getattr(c, "activity", None) is not None:
        if result.get("code") in ("QUARANTINED", "REJECTED"):
            result["failure_at"] = snapshot(c)
        c.activity = None

"""Compose independently reversible adapters under one admission interval and revision."""

from ..managed.desired import unpack


def check_slots(c, spec):
    from .transaction import _publication_slot, _require
    def occupied(item):
        for entry in unpack(item):
            yield from entry.get("targets", [_publication_slot(entry)])

    slots = list(occupied(spec))
    _require(len(slots) == len(set(slots)), "a resource may only be changed once per revision")
    active = {key for _, previous in c.history for key in occupied(previous)}
    _require(not active.intersection(slots), "target already published, undo newer changes before modifying it")


async def describe(c, spec):
    from .transaction import _require, describe as plan_one
    _require(c.managed, "batch publication requires deployment ownership")
    check_slots(c, spec)
    plans = [await plan_one(c, entry) for entry in spec["changes"]]
    worker_seen = False
    for plan in plans:
        if not plan["site"].startswith(("api.", "engine.", "scheduler.")):
            _require(not (worker_seen and plan["recapture"]),
                     "put the single graph-invalidating change before any other Worker step")
            worker_seen = True
    levels = sorted({x for plan in plans for x in plan["levels"]})
    return {"kind": "batch", "site": "deployment", "levels": levels, "actions": plans,
            "recapture": any(x["recapture"] for x in plans)}


def _confirm_step(step):
    if step.get("verification", {}).get("mode") == "LIGHT":
        from ..verifier.application import confirm
        from .transaction import Uncertain
        if not confirm(step):
            raise Uncertain("incomplete LIGHT evidence in a grouped publication")


async def change(c, spec, undo, out, *, immediate=None):
    from .transaction import Refused, Uncertain, _transition, sched
    changes = list(spec["changes"])
    if undo:
        changes.reverse()
    completed = []
    out["steps"] = []
    rid = out["request_id"]
    try:
        for index, entry in enumerate(changes):
            step = {"request_id": rid, "timings": {}, "index": index, "kind": entry["kind"]}
            if not undo:
                # Use the pre-resolved scope for that receiver. LIGHT compares
                # the prepared plan again before any slot is installed.
                step["plan"] = out["plan"]["actions"][index]
            elif out.get("target_request_id"):
                step["target_request_id"] = out["target_request_id"]
                step["published_step"] = len(changes) - index - 1
            out["steps"].append(step)
            c.journal.record("step_start", rid, index=index, undo=undo, kind=entry["kind"])
            original = immediate["steps"][-1-index] if immediate else None
            if original and original.get("verification", {}).get("mode") != "LIGHT":
                original = None
            await _transition(c, entry, undo, None, step, await sched(c), immediate=original)
            _confirm_step(step)
            completed.append(entry)
            c.journal.record("step_verified", rid, index=index, undo=undo)
    except Refused as exc:
        from ..managed import progress
        progress.remember_error(c, exc)
        if undo:
            raise Uncertain("a committed revision could not be restored in full") from exc
        out["compensation"] = []
        c.journal.record("batch_abort", rid, completed=len(completed))
        for index, entry in reversed(list(enumerate(completed))):
            reverted = {"request_id": rid, "timings": {}}
            try:
                applied = out["steps"][index]
                previous = applied if applied.get("verification", {}).get("mode") == "LIGHT" else None
                await _transition(c, entry, True, None, reverted, await sched(c), immediate=previous)
                _confirm_step(reverted)
            except Refused as failure:
                raise Uncertain("failed to compensate a staged change") from failure
            out["compensation"].append(reverted)
        c.journal.record("batch_restored", rid, epoch=c.epoch)
        raise
    c.journal.record("batch_verified", rid, steps=len(completed), undo=undo)

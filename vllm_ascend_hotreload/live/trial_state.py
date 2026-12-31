"""Admission-fenced, trial-wide checkpoint, independent of per-install Worker.tx."""
import time
import uuid


def _check(condition, reason):
    from .transaction import Uncertain
    if not condition:
        raise Uncertain("trial state unverified: " + reason)


async def _send(c, info, stage, **options):
    from .transaction import Refused, Uncertain, _confirm_drain, ranks
    _check(not c.gate.open, "admission already open")
    key = dict(token=info["token"], seq=len(info["events"]), stage=stage)
    start = time.perf_counter()
    try:
        await _confirm_drain(c)
        replies = await ranks(c, "trial_buffers", {**key, **options})
    except Refused as exc:
        raise Uncertain("trial state acknowledgment missing") from exc
    _check(len(replies) == 1, "unexpected worker count")
    reply = replies[0]
    _check(all(reply.get(k) == v for k, v in key.items()) and type(reply.get("pid")) is int,
           "stale checkpoint acknowledgment")
    reply["elapsed_s"] = time.perf_counter() - start
    info["events"].append(reply)
    return reply


async def begin(c, spec, out):
    from .transaction import Refused
    _check(getattr(c, "_trial_buffers", None) is None, "previous checkpoint unresolved")
    actions = out.get("plan", {}).get("actions", ())
    if spec.get("kind") == "batch":
        for step in actions:
            if {"unsupported_trial_state", "checkpoint_cpu_mirrors", "check_trial_state"}.intersection(
                    step.get("actions", ())):
                raise Refused("trial state requires a standalone definition operation")
        return
    if spec.get("kind") != "python" or not spec.get("site", "").startswith("definitions."):
        return
    if "unsupported_trial_state" in actions:
        raise Refused("no trial checkpoint for scheduler state, mutable containers or unresolved writes")
    if not {"checkpoint_cpu_mirrors", "check_trial_state"}.intersection(actions):
        return
    if (c.tp != 1 or getattr(c, "group", None) or getattr(c, "pair_probe", None)
            or c.history or tuple(out["plan"]["levels"]) != ("L0",)):
        raise Refused("trial state requires a single eager L0 worker at the startup revision")
    info = out["trial_buffers"] = {"token": uuid.uuid4().hex, "events": [], "verified": False}
    row = await _send(c, info, "capture", spec=spec, epoch=c.code_epoch)
    if "refused" in row:
        raise Refused("unsupported trial state: " + row["refused"])
    fields = row.get("fields")
    _check(fields and len({r["field"] for r in fields}) == len(fields), "missing or duplicate fields")
    c._trial_buffers = info


def resident(c):
    """Resolve a protected point from the active receipt, never from CLI data."""
    if getattr(c, "tp", None) != 1 or not getattr(c, "history", None):
        return None
    rid, spec = c.history[-1]
    if spec.get("kind") != "python" or not spec.get("site", "").startswith("definitions."):
        return None
    entry = c.receipts.get(rid)
    _check(entry and entry[1] == 200 and entry[2].get("code") == "COMMITTED", "unknown serving version")
    info = entry[2].get("trial_buffers")
    if info is None:
        return None
    events = info.get("events")
    _check(info.get("verified") is True and info.get("resident") and events
           and events[-1].get("resident") == info["resident"], "missing serving checkpoint guard")
    attestation(entry[2])
    return info["resident"]


async def reopen(c, out):
    """Take a fresh snapshot at the current admission fence."""
    token = resident(c)
    if token is None:
        return
    _check(getattr(c, "_trial_buffers", None) is None, "overlapping checkpoints")
    info = out["trial_buffers"] = {"token": uuid.uuid4().hex, "events": [], "verified": False}
    row = await _send(c, info, "capture", resident=token, epoch=c.code_epoch)
    _check(not row.get("refused") and row.get("fields"), "published scratch binding not recoverable")
    c._trial_buffers = info


def attestation(out):
    """Bind a release to the complete, finished restore transcript."""
    from ..contracts.identity import digest
    if "trial_buffers" not in out:
        return {}
    info = out["trial_buffers"]
    entries = info["events"]
    _check(info["verified"] is True and len(entries) >= 2 and entries[0]["stage"] == "capture",
           "unverified checkpoint")
    fields = entries[0]["fields"]
    _check(fields and len({f["field"] for f in fields}) == len(fields), "incomplete checkpoint fields")
    expected = [(f["field"], f["saved"], f["version"]) for f in fields]
    for i, entry in enumerate(entries):
        _check(entry["token"] == info["token"] and entry["pid"] == entries[0]["pid"]
               and entry["seq"] == i, "checkpoint participant or sequence changed")
        if i:
            _check(entry["released"] is (i == len(entries) - 1)
                   and [(r["field"], r["post"], r["version"]) for r in entry["fields"]] == expected,
                   "incomplete byte restoration")
    final = entries[-1]
    if final["stage"] == "candidate_final":
        _check(info.get("resident") and info["resident"] == final["resident"], "unconfirmed guard")
    return {"checkpoint_id": digest(info)}


async def reset(c, stage, *, finish=False):
    info = getattr(c, "_trial_buffers", None)
    if info is None:
        return
    prior = info["events"][0]
    reply = await _send(c, info, stage, finish=finish)
    _check(reply.get("released") is finish and reply["pid"] == prior["pid"], "worker or lifecycle changed")
    expected = [(r["field"], r["saved"], r["version"]) for r in prior["fields"]]
    observed = [(r["field"], r["post"], r["version"]) for r in reply.get("fields", ())]
    _check(expected == observed, "incomplete restore or version drift")
    if finish:
        if stage == "candidate_final":
            _check(isinstance(reply.get("resident"), str) and len(reply["resident"]) == 32,
                   "missing binding guard on committed worker")
            info["resident"] = reply["resident"]
        info["verified"] = True
        c._trial_buffers = None

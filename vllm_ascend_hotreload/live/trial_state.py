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
        info["verified"] = True
        c._trial_buffers = None

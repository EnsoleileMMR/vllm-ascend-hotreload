"""L0 on the EngineCore owner. Only publish an instrumented schedule after a real step."""

import time

from .plan import classify


SITE = "engine.scheduler.schedule"


def confirm(c, action, state, variant):
    """Track code generations separately from budget, quota and Worker epochs."""
    from .transaction import Uncertain
    generation = state.get("schedule_generation")
    patch = state.get("schedule_patch")
    if generation is None:
        if action.startswith("schedule_") or c.schedule_generation or patch is not None:
            raise Uncertain("missing scheduler code generation")
        return
    apply = action == "schedule_apply"
    restore = action == "schedule_restore"
    if type(generation) is not int or generation != c.schedule_generation + int(apply or restore):
        raise Uncertain("scheduler code generation drift")
    binding = None
    if patch is not None:
        if (patch["site"] != SITE or not patch["stats"]["current"]
                or not patch["stats"]["installed"] or not patch["digest"]):
            raise Uncertain("scheduler binding lost")
        binding = (patch["variant"], patch["digest"])
    if apply:
        if c.schedule_binding or not binding or binding[0] != variant:
            raise Uncertain("scheduler did not install requested code")
    elif restore:
        if binding or not c.schedule_binding or c.schedule_binding[0] != variant:
            raise Uncertain("scheduler did not restore original code")
    elif binding != c.schedule_binding:
        raise Uncertain("scheduler code changed outside of this transaction")
    if (apply or restore) and not state["drained"]:
        raise Uncertain("scheduler code changed without a drain")
    c.schedule_generation, c.schedule_binding = generation, binding


def plan(variant):
    return classify("python", SITE, variant, in_model=False, graphs=False).to_dict()


async def describe(c, spec):
    from .transaction import _require, sched
    _require(spec["kind"] == "python", "expected a Python scheduling observer")
    state = await sched(c)
    _require("schedule_generation" in state, "scheduler dispatch unavailable")
    await sched(c, "schedule_plan", generation=c.schedule_generation, variant=spec["variant"])
    return plan(spec["variant"])


async def change(c, spec, undo, settings, out):
    from .transaction import (Refused, Uncertain, _confirm_drain, _golden, _graph_scope,
                              _healthy, _require, _same, ranks, sched, verify)
    workers = await ranks(c, "status")
    _healthy(c, workers)
    _graph_scope(c, workers)
    shapes = workers[0]["graph"]["shapes"]
    _require(not shapes or max(shapes) <= min(16, settings["max_num_active_reqs"]),
             "cannot verify all capture shapes")
    variant, rid = spec["variant"], out["request_id"]
    out["plan"] = plan(variant)
    started = time.perf_counter()
    try:
        out["before"] = base = await verify(c, shapes)
    except Refused as exc:
        raise Uncertain("scheduler baseline failed") from exc
    expected = _golden(c, base, undo, out)
    out["timings"]["baseline"] = time.perf_counter() - started

    async def switch(restore):
        return await sched(c, "schedule_restore" if restore else "schedule_apply",
                           generation=c.schedule_generation, variant=variant)

    c.journal.record("prepared", rid, owner="engine", variant=variant)
    installed = await switch(undo)
    try:
        started = time.perf_counter()
        out["after"] = trial = await verify(c, shapes)
        out["timings"]["verify"] = time.perf_counter() - started
        _require(_same(expected, trial), "scheduler probe changed outputs")
        out["scheduler"] = state = await sched(c)
        if not undo:
            stats = state["schedule_patch"]["stats"]
            _require(stats["calls"] > installed["schedule_patch"]["stats"]["calls"]
                     and not stats["errors"], "scheduler replacement failed or was never called")
    except Refused as exc:
        if undo:
            raise Uncertain("scheduler code restoration probe failed") from exc
        c.journal.record("abort", rid, owner="engine")
        try:
            await switch(True)
            out["restored"] = await verify(c, shapes)
            if not _same(expected, out["restored"]):
                raise Uncertain("scheduler code restoration drift")
        except Refused as failure:
            raise Uncertain("unable to verify original scheduling code") from failure
        raise
    out["workers"] = after = await ranks(c, "status")
    _healthy(c, after)
    if any(a["graph"]["rebuilds"] != b["graph"]["rebuilds"] for a, b in zip(workers, after)):
        raise Uncertain("unexpected scheduler-triggered graph rebuild")
    await _confirm_drain(c)
    c.journal.record("commit", rid, owner="engine", generation=c.schedule_generation,
                     digest="base" if undo else c.schedule_binding[1],
                     output=trial["output"], logits=trial["logits"])

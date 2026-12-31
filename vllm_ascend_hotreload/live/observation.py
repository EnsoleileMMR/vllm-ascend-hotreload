"""Bounded observation I/O, shared by the legacy driver and V3.

A caller supplies the subject check. Only this adapter addresses live participants,
opens their temporary windows, submits waves and proves closure. It neither chooses
a workload nor decides whether to publish or undo an update.
"""
import asyncio
import time
from time import perf_counter_ns

from ..contracts.identity import digest
from ..managed import progress
from ..verifier import application
from ..verifier.planning import configured
from ..verifier.workloads import sample
from . import transaction as tx


class Driver:
    """Shared batch budget and submission mechanics, no experiment policy."""

    def _budget(self, waves):
        requests = sum(len(w.prompts) for w in waves) * self.dp
        tokens = sum(sum(map(len, w.prompts)) + len(w.prompts) * w.count for w in waves) * self.dp
        if requests > self.budget.requests or tokens > self.budget.tokens:
            raise ValueError("LIGHT verification budget exceeded")

    async def infer(self, waves, phase):
        if getattr(self.c, "_trial_buffers", None) is None:
            return await self._infer(waves, phase)
        # A wave can run alone on a partial cache hit, or be replayed with
        # other waves after rollback. Always start it from the same bytes.
        result = []
        for wave in waves:
            await tx.trial_state.reset(self.c, "light_" + phase)
            result.extend(await self._infer((wave,), phase))
        return tuple(result)

    async def _infer(self, waves, phase):
        tick = time.perf_counter_ns()
        progress.mark(self.c, "verify_" + phase)
        recovery_side = self.undo or phase == "recovery"
        limit = self.budget.recovery_seconds if recovery_side else self.budget.seconds
        deadline = (self.recovery_started if phase == "recovery" else self.started) + limit
        deadline = min(deadline, getattr(self, "window_deadline", deadline))
        if time.monotonic() >= deadline:
            raise tx.Refused("LIGHT inference deadline exceeded")
        await tx.resume(self.c)
        result = []
        try:
            for wave in waves:
                if deadline <= time.monotonic():
                    raise tx.Refused("LIGHT inference deadline exceeded")
                tracking = getattr(self, "tracking", None)
                if tracking is not None:
                    tracking["submitted"] += 1
                extra = {}
                if hasattr(self, "terminations"):
                    self.terminations.append([])
                    extra.update(ignore_eos=wave.ignore_eos, terminations=self.terminations[-1])
                    begin_ns = time.perf_counter_ns()
                values = await asyncio.wait_for(tx._batch(
                    self.c, [list(p) for p in wave.prompts], wave.count, light=True, scores=wave.scores,
                    **extra, **({"seed": wave.seed} if wave.seed is not None else {})),
                    timeout=deadline-time.monotonic())
                if extra:
                    self.wave_ns.append(time.perf_counter_ns() - begin_ns)
                if len(values) != self.dp * len(wave.prompts):
                    raise tx.Refused("incomplete replica result")
                result.append(tuple(values))
                if tracking is not None:
                    tracking["completed"] += 1
        except asyncio.TimeoutError as exc:
            # The finally block must confirm drain before the caller can
            # enter the abort path. An unknown device state still isolates.
            raise tx.Refused("LIGHT request timed out", outcome="NOT_HIT") from exc
        except tx.Uncertain:
            raise
        except (IndexError, TypeError, AttributeError, ValueError, RuntimeError) as exc:
            raise tx.Refused("invalid LIGHT output: " + str(exc)[:160]) from exc
        finally:
            await tx.pause(self.c)
            self.detail["waves"].append({"phase": phase, "keys": [w.key for w in waves],
                                         "ns": time.perf_counter_ns() - tick})
        return tuple(result)

class Inference(Driver):
    """Use the transaction's short-request driver, budget and exact ID policy."""

    def __init__(self, c):
        self.c = c
        self.dp = 1
        self.undo = False
        self.detail = {"waves": []}
        self.started = time.monotonic()
        self.budget = configured()[1]

    async def sample(self, waves):
        self._budget(waves)
        self.detail["requests"] = self.detail.get("requests", 0) + sum(len(w.prompts) for w in waves)
        return sample(waves, await self.infer(waves, "active"))


def _roles(c, slot):
    roles = {"worker": tx.ranks}
    if c.engine_code.code_stack or slot and "engine" in slot.plans:
        roles["engine"] = tx._cores
    return roles


def _payload(slot, role, resources=False):
    params = {"tool_inventory": True, "resources": resources}
    if slot and role in slot.plans:
        params["pending_tx"] = slot.pending_tx
    return params


async def inventory(c, slot=None, *, resources=False, base=None, binding=None):
    extra = {"atomic": True, "base_observation": base} if base else {}
    if binding is not None and not base:
        extra = dict(atomic=True, selection={"binding": True}, objects=binding)
    return {role: await call(c, "status", dict(_payload(slot, role, resources), **extra))
            for role, call in _roles(c, slot).items()}


def identity(groups):
    return digest([(role, row["rank"], row["pid"], row["epoch"], row["stage"], row["verification_tx"],
                    row["lineage"], row["active_slots"], row.get("resources"),
                    application._graph(row), application._binding(row))
                   for role, rows in sorted(groups.items()) for row in rows])


async def observe(c, slot, data, doc, batch, window, credit, *, check, driver=None, window_options=None):
    checks = set(data.get("checks", ()))
    watched = "graph" in checks
    probe = bool(checks & {"execution", "graph", "kernel", "numeric"})
    before, after, opened = {}, {}, {}
    spans = {"open_ns": 0, "close_ns": 0, "inventory_ns": 0, "inference_ns": 0}
    started = perf_counter_ns()
    resources = "resources" in checks
    selection = (window_options or {}).get("base_observation")
    if not probe:
        # A binding-only query can use the same read-only V0 edge as a dispatch
        # window, without opening a probe or adding a second inventory RPC.
        binding = data.get("objects", []) if (window_options or {}).get(
            "selection", {}).get("binding") else None
        before = await inventory(c, slot, resources=resources and not batch, base=selection, binding=binding)
        spans["inventory_ns"] = perf_counter_ns() - started
    try:
        if probe:
            for role, call in _roles(c, slot).items():
                args = dict(_payload(slot, role, resources), window_id=window, checks=sorted(checks),
                            objects=data.get("objects", []), watch_graph=watched and role == "worker",
                            credit=credit, **(window_options or {}))
                opened[role] = (call, args)
                before[role] = await call(c, "tool-open", args)
                if any(row.get("observed_tx") != window or not row.get("entered") for row in before[role]):
                    raise tx.Uncertain("incorrect window ownership")
            spans["open_ns"] = perf_counter_ns() - started
        check(c, before, doc, slot)
        start = perf_counter_ns()
        output = None
        if batch:
            driver = driver or Inference(c)
            driver.tracking = {"submitted": 0, "completed": 0}
            if slot:
                driver.window_deadline = slot.deadline
            try:
                output = await driver.sample(batch)
            except tx.Refused as exc:
                progress = driver.tracking
                complete = progress["completed"]
                failed = {"waves_completed": complete, "waves_started": progress["submitted"],
                          "completed_requests": sum(len(w.prompts) for w in batch[:complete]),
                          "incomplete_waves": list(range(complete, len(batch))),
                          "unstarted_waves": list(range(progress["submitted"], len(batch))),
                          "reason": str(exc)[:180]}
                if slot:
                    slot.interrupted = failed
                exc.observation = failed
                raise
            spans["inference_ns"] = perf_counter_ns() - start
    finally:
        closing = perf_counter_ns()
        failed = []
        for role, (call, args) in reversed(list(opened.items())):
            try:
                after[role] = await call(c, "tool-close", args)
            except BaseException as exc:
                failed.append(exc)
        if failed or opened and len(before) != len(opened):
            raise tx.Uncertain("unconfirmed cleanup") from (failed[0] if failed else None)
        if opened:
            spans["close_ns"] = perf_counter_ns() - closing
            for group in after.values():
                for row in group:
                    if (row.get("observed_tx") != window or row.get("synced") is not True or row["probe_active"]
                            or any(p["probes"] or p["errors"] or any(p["captures"].values())
                                   for p in row["live_proofs"].values())):
                        raise tx.Uncertain("invalid probe window or cleanup")
    if not probe:
        started = perf_counter_ns()
        after = await inventory(c, slot, resources=resources, base=selection, binding=binding) if batch else before
        spans["inventory_ns"] += perf_counter_ns() - started
    check(c, after, doc, slot)
    if identity(before) != identity(after):
        raise tx.Uncertain("bindings, graph or process changed during observation")
    return before, after, output, watched, spans

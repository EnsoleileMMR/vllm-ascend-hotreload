"""Bounded execution & exact-token gate. Called only from a closed code transaction."""
from dataclasses import asdict
import asyncio
import math
import time

from . import application, baseline, recovery, workloads
from .model import PASS, VERSION, digest
from .planning import configured
from .report import package
from .session import Session
from ..live import transaction as tx, tx_metrics
from ..managed import progress


def answer(item, count, scores):
    if item is None or item.finished is not True or len(item.outputs) != 1:
        raise tx.Refused("incomplete LIGHT result", outcome="ACCURACY_FAILED")
    out = item.outputs[0]
    ids = tuple(out.token_ids)
    if len(ids) != count or any(type(t) is not int or t < 0 for t in ids):
        raise tx.Refused("invalid generated tokens", outcome="ACCURACY_FAILED")
    if scores:
        groups = getattr(out, "logprobs", None)
        if (not groups or len(groups) != count or any(
                t not in group or not math.isfinite(group[t].logprob) or type(group[t].rank) is not int
                or group[t].rank <= 0 for t, group in zip(ids, groups))):
            raise tx.Refused("invalid selected-token rank", outcome="ACCURACY_FAILED")
        return ids, tuple(group[t].rank for t, group in zip(ids, groups))
    return ids


def sample(waves, answers):
    ids = tuple(tuple(item[0] for item in row) if wave.scores else row
                for wave, row in zip(waves, answers))
    ranks = [tuple(item[1] for item in row) if wave.scores else None
             for wave, row in zip(waves, answers)]
    return {"tokens": digest(ids), "output": digest(answers), "ids": ids,
            "waves": [w.key for w in waves], "selected_ranks": ranks}


def _validate_windows(built, final, data):
    for role, rows in final.items():
        for start, row in zip(built[role], rows):
            if (start["verification_tx"] != data["tx"] or row["observation_tx"] != data["tx"]
                    or row["synced"] is not True or row["probe_active"] is not False
                    or row["verification_tx"] != data["tx"]
                    or any(row[k] != start[k] for k in ("pid", "epoch", "rank", "role"))):
                raise ValueError("unknown observation window")
            if role == "worker":
                a, b = start["graph"], row["graph"]
                if a.get("entries") != b.get("entries") or a["rebuilds"] != b["rebuilds"]:
                    raise ValueError("graph changed before collection")


def _missing(plans, built, current):
    missing = set()
    for role, rows in current.items():
        plan = plans[role]
        if plan["recapture"]:
            continue
        for start, row in zip(built[role], rows):
            a, b = start["active"]["stats"], row["active"]["stats"]
            check = b.get("joint", b)
            if (b.get("errors") or b.get("retired_calls") or not b.get("current")
                    or row["verification_tx"] != start["verification_tx"]
                    or any(check.get(k) for k in ("parameter_misses", "retired_calls", "unidentified",
                                                "unidentified_jit_launches"))):
                raise tx.Refused("invalid evidence before supplemental request", outcome="NOT_HIT")
            if plan.get("targets"):
                from .session import _roots
                keys = _roots(plan, role)
                missing.update(key for i, key in enumerate(keys) if b["member_calls"][i] == a["member_calls"][i])
            elif b["calls"] == a["calls"]:
                missing.add(plan["site"])
            jt = b.get("joint", {})
            if any(v == 0 for label in ("helpers", "launches") for v in jt.get(label, {}).values()):
                missing.update(plan.get("targets") or [plan["site"]])
    return missing


class Run:
    def __init__(self, c, data, out, old, initial, settings, owner):
        self.c, self.data, self.out, self.initial, self.old = c, data, out, initial, old
        self.owner = owner
        self.groups = {k: initial[k] for k in tx._participants(owner)}
        self.settings = settings
        self.spec = data["spec"]
        self.undo = data["undo"]
        self.started = time.monotonic()
        self.refs = baseline.book(c)
        self.budget = configured()[1]
        self.dp = getattr(getattr(c, "group", None), "dp", 1)
        self.model = workloads.model_key(c)
        self.graph = initial["worker"][0]["graph"]
        self.layout = digest(self.graph.get("descriptors", self.graph["shapes"]))
        self.spare = []
        self.point = None
        self.detail = self.out["light"] = {"model": self.model, "layout": self.layout, "replicas": self.dp,
                                            "cache": [], "waves": [], "supplementary": 0}
        if self.data.get("verify_inventory"):
            from .archive import settings_id
            self.detail["settings_id"] = settings_id(settings)

    def _name(self, parent, wave):
        return digest([VERSION, self.model, self.layout, parent, self.owner, self.dp, wave.key])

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

    async def begin(self, parent, immediate):
        tick = time.perf_counter()
        validation = self.out["validation"] = {"basis": "restored_parent" if self.undo else "parent_tokens"}
        if self.spec["site"].startswith("definitions."):
            validation["snapshot"] = self.spec["site"].split(".")[1]
        if self.undo:
            try:
                point = self.refs.parent(self.spec, self.old, parent, self.model)
            except ValueError as exc:
                raise tx.Uncertain("missing protected rollback reference") from exc
            if point.record()["id"] != self.c.light_points[point.spec]:
                raise tx.Uncertain("parent recovery point integrity check failed")
            self.point = point
            self.waves, self.expected = point.waves, point.tokens
            self.out["before_source"] = "pinned_parent"
            if immediate is not None:
                if (self.c.gate.open or immediate["request_id"] != self.out["request_id"]
                        or point.tx != immediate["verification"]["plan"]["tx"]
                        or immediate["after"]["output"] != digest(self.expected)):
                    raise tx.Uncertain("immediate undo identity changed")
                self.data["verified_trial"] = True
                self.out["before_source"] = "verified_trial"
            self.detail["reference_id"] = point.record()["id"]
        else:
            recapture = self.out["plan"]["recapture"]
            waves, alternatives = workloads.make(self.c, self.out["plan"], recapture, self.graph, self.settings,
                                                  getattr(self.c, "light_index", ()))
            self.waves = tuple(waves)
            self._budget(self.waves)
            key = baseline.stamp(self.c, self.initial, self.settings)
            samples, missing = {}, []
            for wave in waves:
                tokens, reason = self.refs.lookup(self._name(self.old, wave), key)
                self.detail["cache"].append({"key": wave.key, "result": reason})
                if tokens is None:
                    missing.append(wave)
                else:
                    samples[wave] = tokens
            if missing:
                try:
                    values = await self.infer(missing, "baseline")
                    for wave, tokens in zip(missing, values):
                        self.refs.remember(self._name(self.old, wave), tokens)
                        samples[wave] = tokens
                except (ValueError, tx.Refused) as exc:
                    raise tx.Uncertain("parent sample invalid or drifted") from exc
            self.expected = tuple(samples[w] for w in waves)
            self.out["before_source"] = "cache" if not missing else "sampled"
            if not recapture:
                reserve = None
                for wave, targets, prefetch in alternatives:
                    tokens, _ = self.refs.lookup(self._name(self.old, wave), key)
                    if tokens is not None:
                        self.spare.append((wave, targets, tokens))
                    elif prefetch and reserve is None:
                        reserve = wave, targets
                # Rare, explicitly profiled branches may prepay one backup
                # before any writes. Never manufacture it from the candidate.
                if reserve and not self.spare:
                    wave, targets = reserve
                    self._budget((*self.waves, wave))
                    self.detail["reserved"] = wave.key
                    try:
                        tokens, = await self.infer([wave], "baseline")
                        self.refs.remember(self._name(self.old, wave), tokens)
                    except (ValueError, tx.Refused) as exc:
                        raise tx.Uncertain("parent backup sample invalid or drifted") from exc
                    self.spare.append((wave, targets, tokens))
        self.out["before"] = sample(self.waves, self.expected)
        self.out["timings"]["baseline"] = time.perf_counter() - tick

    def freeze(self, prepared):
        try:
            self.abort_id = recovery.freeze(prepared, self.groups)
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise tx.Refused("cannot pin restoration targets", outcome="NOT_APPLIED") from exc
        if self.data.get("verify_inventory"):
            # Consensus was checked during prepare. Keep the tested digest
            # even when the later recovery proof describes only the parent.
            self.detail["tested_digest"] = next(iter(prepared.values()))[0]["digest"]
        self.detail["parent_id"] = self.point.recovery_id if self.undo else self.abort_id

    def _match(self, values):
        if values != self.expected:
            self.out["validation"]["matches_baseline"] = False
            raise tx.Refused("short generated token IDs or selected ranks differ", outcome="ACCURACY_FAILED")

    async def run(self, plans, digest_id, built, phase, check):
        tick = time.perf_counter()
        for role, rows in built.items():
            if any(r["verification_tx"] != self.data["tx"] for r in rows):
                raise tx.Refused("wrong transaction before LIGHT", outcome="NOT_APPLIED")
            if not self.undo and plans[role]["recapture"] != self.out["plan"]["recapture"] and role == "worker":
                raise tx.Refused("changed graph obligations")
        result = await self.infer(self.waves, "parent" if self.undo else "candidate")
        self.out["after"] = sample(self.waves, result)
        self._match(result)
        if self.spare:
            current = {role: await call(self.c, "status") for role, call in tx._participants(self.owner).items()}
            check(current, "built", digest_id)
            missing = _missing(plans, built, current)
            alternative = next((r for r in self.spare if missing and missing <= r[1]), None)
            if alternative:
                wave, _, tokens = alternative
                self._budget((*self.waves, wave))
                self.waves += (wave,)
                self.expected += (tokens,)
                self.detail["supplementary"] = 1
                self.out["before"] = sample(self.waves, self.expected)
                result += await self.infer([wave], "supplementary")
                self.out["after"] = sample(self.waves, result)
                self._match(result)
        self.out["timings"]["verify"] = time.perf_counter() - tick
        self.out["validation"].update(matches_baseline=True, matches_target=None)
        final = await phase("collect")
        report, proof = self.proof(plans, digest_id, built, final, check)
        recheck = any(row["recheck"] for rows in final.values() for row in rows)
        if recheck:
            again = await self.infer(self.waves, "unwrapped")
            self._match(again)
            self.out["unwrapped"] = sample(self.waves, again)
        self.finish(digest_id, report, proof, recheck)

    def proof(self, plans, digest_id, built, final, check):
        """Validate observed runtime facts at a publication barrier, without running requests."""
        started = tx_metrics.clock()
        _validate_windows(built, final, self.data)
        for worker in final.get("worker", ()):
            graph = worker["graph"]
            if plans["worker"]["recapture"]:
                if graph["replays"].get("unexpected") or (
                        graph["kind"] == "full" and graph["terminal_replays"] != graph["replays"]):
                    raise tx.Refused("wrong or missing terminal replay", outcome="NOT_HIT")
        check(final, "built", digest_id)
        for role in final:
            tx._check_execution(self.initial[role], built[role], final[role], plans[role], role == "engine", self.undo)
        report = application.check(self.data, self.old, digest_id, plans, self.initial, final)
        if self.undo:
            proof = recovery.collect(self.data, plans, built, final)
            if recovery.identity(proof, final) != self.point.recovery_id:
                raise tx.Refused("restored binding, parameter or resource set changed", outcome="NOT_APPLIED")
        else:
            session = Session(self.data["tx"], self.old, digest_id, plans, self.initial, built,
                              [w.key for w in self.waves], light=True)
            workers = final.get("worker", [])
            evidence = session.collect(final, {"replay": [w["graph"]["replays"] for w in workers],
                "graph_entries": [w["graph"].get("entries") for w in workers],
                "graph_generations": [w["graph"]["rebuilds"] for w in workers]})
            proof = package(session.plan, evidence, None, clean=True, kind="candidate")
            tx._require(proof["status"] == PASS, "candidate verification: " + str(proof["first_failure"]), outcome="NOT_HIT")
        self.out["judge_ns"] = tx_metrics.clock() - started
        return report, proof

    def finish(self, digest_id, report, proof, recheck):
        self.detail["cleanup"] = "rechecked" if recheck else "identity_verified"
        self.detail["recipes"] = [asdict(w) for w in self.waves]
        report.update(execution=proof, accuracy={"expected": self.out["before"], "actual": self.out["after"]},
                      cleanup=self.detail["cleanup"])
        report["parent_id"] = self.detail["parent_id"]
        report["proof_id"] = application.proof_id(report)
        self.out["verification"] = report
        limit = self.budget.recovery_seconds if self.undo else self.budget.seconds
        tx._require(time.monotonic() - self.started <= limit, "verification time budget exceeded")
        if not self.undo:
            self.point = baseline.Point(digest(self.spec), self.old, digest_id, self.model,
                                        self.waves, self.expected, self.data["tx"], self.abort_id)
            self.detail["reference_id"] = self.point.record()["id"]

    async def recover(self, plans, restored, phase, check):
        self.recovery_started = time.monotonic()
        self.refs.cache.clear()
        if self.data.get("installing"):
            try:
                tokens = await self.infer(self.waves, "recovery")
            finally:
                clean = await phase("recover_close")
            check(clean, "clean", self.old)
            proof = recovery.collect(self.data, plans, restored, clean)
            self.detail.update(abort_id=self.abort_id, recovered_id=recovery.identity(proof, clean),
                               recipes=[asdict(w) for w in self.waves], recovery_cleanup="identity_verified")
            if any(row["recheck"] for group in clean.values() for row in group):
                again = await self.infer(self.waves, "recovery")
                if again != self.expected:
                    raise tx.Uncertain("unwrapped recovery token mismatch")
                self.out["recovered_unwrapped"] = sample(self.waves, again)
                self.detail["recovery_cleanup"] = "rechecked"
        else:
            # No install was attempted. No modified binding could have run.
            tokens = await self.infer(self.waves, "recovery")
            clean = {role: await call(self.c, "status") for role, call in tx._participants(self.owner).items()}
            check(clean, "clean", self.old)
            proof = {"kind": "before_install", "status": PASS}
        if tokens != self.expected:
            raise tx.Uncertain("restored parent token mismatch")
        outcome = application.check(self.data, self.old, None, plans, self.initial, clean, recovery=True)
        self.out["restored"] = sample(self.waves, tokens)
        outcome.update(recovery_execution=proof, accuracy={"expected": self.out["before"],
                                                        "actual": self.out["restored"]})
        self.out["verification"] = outcome
        if self.data.get("installing"):
            # This projection only exists for failed mutations. It reuses the
            # final collective, so an offline audit needs no live Worker.
            keys = ("ok", "rank", "role", "pid", "epoch", "stage", "lineage", "active", "receivers",
                    "graph", "resources", "probe_active", "verification_tx", "observation_tx", "synced", "recheck")
            if plans.get("worker", {}).get("decode_layers"):
                keys += ("capture_hits", "recordings", "member_recordings")
            if self.data.get("verify_inventory"):
                keys += ("active_slots", "recordings", "member_recordings", "capture_hits")
            self.out["recovered_participants"] = {
                role: [{k: r[k] for k in keys if k in r} for r in group] for role, group in clean.items()}
            if not application.confirm_recovery(self.out):
                raise tx.Uncertain("partial recovery or wrong parent parameters")
            if self.data.get("verify_inventory") and set(clean) == {"engine"}:
                # An EngineCore-only abort contains no worker acknowledgements.
                # Take the matching read on this failure path only.
                workers = await tx.ranks(self.c, "status")
                tx._healthy(self.c, workers)
                if any(application._graph(a) != application._graph(b)
                       for a, b in zip(self.initial["worker"], workers)):
                    raise tx.Uncertain("worker graph changed during scheduler recovery")
                self.out["workers"] = workers

    def committed(self, groups):
        if not self.undo:
            self.refs.pin(self.point)
            self.c.light_points[self.point.spec] = self.point.record()["id"]
            return
        stamp = baseline.stamp(self.c, {**self.initial, **groups}, self.settings,
                               public=self.c.epoch + int(self.out["before_source"] != "verified_trial"))
        self.refs.pins.pop(self.point.spec)
        self.c.light_points.pop(self.point.spec)
        for wave, tokens in zip(self.waves, self.expected):
            self.refs.verified(self._name(self.point.parent, wave), stamp, tokens)

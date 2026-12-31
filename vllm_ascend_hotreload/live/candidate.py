"""Hold a reversible change behind the existing service fence between explicit IPC calls.

A single task owns the transaction from the first installation through the
durable decision. RPCs submit requests to that task, never take its lock away.
"""
import asyncio
from collections import Counter
import time

from . import transaction as tx, tx_metrics, trial_state
from vllm_ascend_hotreload.tools.protocol import Invalid, require, result
from ..verifier import application, archive, baseline, light, tools
from ..contracts.identity import digest


class Slot:
    def __init__(self, c, data, reference):
        self.c = c
        self.body = data["body"]
        self.tx_id = self.body["request_id"]
        self.owner = data["owner"]
        self.plan_id = data["plan_id"]
        self.baseline = reference
        self.parent = archive.version(c)
        self.idle = data.get("lease_ms", 5000) / 1000
        self.waited = 0.
        self.deadline = self.expires = 0.
        self.state, self.candidate = "INSTALLING", None
        self.reply = asyncio.get_running_loop().create_future()
        self.queue = asyncio.Queue(maxsize=1)
        self.busy = False
        self.plans = {}
        self.command = None
        self.seen, self.conflicts, self.required = set(), set(), set()
        self.graphs = {}
        self.recheck = False
        self.actual = self.clean_sample = None
        self.sampled, self.unwrapped = {}, {}
        self.evidence = []
        self.last_report = None
        self.decision = None

    def view(self):
        now = time.monotonic()
        return dict(state=self.state, tx_id=self.tx_id, plan_id=self.plan_id,
                    published=tools.content(self.c), resident=self.candidate, decision=self.decision,
                    baseline_id=self.baseline["id"], gate_open=self.c.gate.open,
                    lease_remaining_ms=max(0, int(1000 * (self.expires - now))),
                    budget_remaining_ms=max(0, int(1000 * (self.deadline - now))),
                    idle_ms=round(self.waited * 1000, 2))

    def accepts(self, batch):
        # A different experiment remains observable without changing the
        # transaction's frozen admission proof.
        return bool(batch and all(w.key in self.baseline["actual"]["waves"] for w in batch))

    def check_current(self, groups):
        if (self.parent != archive.version(self.c) or self.c.gate.open
                or tools.identity(groups) != self.identity):
            raise tx.Uncertain("candidate identity or parent changed")

    def bind(self, groups):
        self.identity = tools.identity(groups)
        for role in self.plans:
            for row in groups[role]:
                key = role, row["rank"]
                for entry in row["active_slots"]:
                    scope = entry["scope"]
                    for name in scope["required"]:
                        if name in scope["parameters"]:
                            self.required.add((*key, "kernel", name))
                        elif name not in scope["graphs"]:
                            self.required.add((*key, "execution", name))
                if role == "worker" and self.plans[role]["recapture"]:
                    for desc in row["graph"]["entries"]:
                        self.required.add((*key, "graph", desc))
        self.required.add(("api", 0, "output", self.baseline["id"]))

    def record(self, report, groups, batch, output, credit):
        self.last_report = report["evidence_id"]
        if not credit:
            return
        self.evidence.append(self.last_report)
        for r in report["observations"]:
            key = (r.get("role"), r.get("rank"), r["check"], r.get("object", r.get("descriptor")))
            if r["result"] in ("OUTPUT_MISMATCH", "GRAPH_MISMATCH", "PARAMETER_MISMATCH",
                               "RETIRED_EXECUTION", "SPECIALIZATION_MISMATCH"):
                self.conflicts.add(r["result"])
            if r["result"] in ("HIT", "CAPTURED_ONLY") and key in self.required:
                self.seen.add(key)
        for rank in groups.get("worker", ()):
            if "graph" in report["selection"]:
                graph = rank["graph"]
                aggregate = self.graphs.setdefault(rank["rank"], (Counter(), Counter()))
                for counts, label in zip(aggregate, ("replays", "terminal_replays")):
                    counts.update(graph.get(label, {}))
        instrumented = False
        for rows in groups.values():
            for row in rows:
                for proof in row.get("live_proofs", {}).values():
                    if proof["parameter_misses"] or proof["retired_calls"]:
                        self.conflicts.add("WRONG_EXECUTION")
                    if proof["fallback"]:
                        instrumented = True
                        self.recheck = True
                        self.clean_sample = None
                        self.unwrapped.clear()
        if "output" in report["selection"] and report["baseline_id"] == self.baseline["id"]:
            def assemble(samples):
                if all(w.key in samples for w in self.waves):
                    return light.sample(self.waves, tuple(samples[w.key] for w in self.waves))
                return None
            for w, ids in zip(batch, output["ids"]):
                if digest(ids) != digest(self.wanted[w.key]):
                    self.conflicts.add("OUTPUT_MISMATCH")
                    continue
                self.sampled[w.key] = ids
                if not instrumented:
                    self.unwrapped[w.key] = ids
            self.actual = assemble(self.sampled)
            self.clean_sample = assemble(self.unwrapped)
            if self.actual:
                self.seen.add(("api", 0, "output", self.baseline["id"]))

    def missing(self):
        gaps = [dict(role=a, rank=b, check=k, target=d) for a, b, k, d in sorted(self.required - self.seen)]
        for gap in gaps:
            if gap["check"] == "output":
                gap["waves"] = [i for i, w in enumerate(self.waves) if w.key not in self.sampled]
        if self.recheck and not self.clean_sample:
            gaps.append(dict(check="output", condition="unwrapped"))
        return gaps

    def renew(self):
        self.expires = min(self.deadline, time.monotonic() + min(self.idle, 10. - self.waited))

    def respond(self, answer):
        if not self.reply.done():
            self.reply.set_result(answer)
        self.busy = False
        self.command = None

    async def submit(self, op, data):
        require(data.get("tx_id") == self.tx_id, "unknown candidate", "STALE_TX")
        require(data.get("owner") == self.owner, "different candidate owner", "NOT_OWNER")
        require(self.state == "CANDIDATE" and not self.busy and self.queue.empty(),
                "transaction is not available", "TX_BUSY")
        require(time.monotonic() < self.expires, "lease expired", "LEASE_EXPIRED")
        self.busy = True
        self.command = op
        self.reply = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((op, data, time.monotonic()))
        return await asyncio.shield(self.reply)

    async def next(self):
        start = time.monotonic()
        try:
            op, data, arrived = await asyncio.wait_for(self.queue.get(), max(0., self.expires-start))
            self.waited += max(0., arrived-start)
            return op, data
        except asyncio.TimeoutError as exc:
            self.waited += time.monotonic() - start
            self.state = "EXPIRING"
            raise tx.Refused("candidate lease expired", outcome="LEASE_EXPIRED") from exc


class StagedRun(light.Run):
    """Reuse the existing LIGHT proof and recovery protocol. Commit never samples."""
    async def begin(self, parent, immediate):
        started = time.perf_counter()
        self.slot = slot = self.c._candidate
        saved = slot.baseline
        if (saved["subject"] != slot.parent or saved["deployment"] != archive.deployment(self.c)
                or saved["stamp"] != baseline.stamp(self.c, self.initial, self.settings)
                or saved["plan_id"] != slot.plan_id or saved["expires"] < time.monotonic()):
            raise tx.Refused("parent observation is stale", outcome="STALE_EVIDENCE")
        self.waves = tools.waves(self.c, saved["inputs"], self.settings)
        if self.out["plan"]["recapture"]:
            required = {size for size, _ in tx.verification_plan(self.c, self.graph, self.settings).waves}
            actual = {len(w.prompts) for w in self.waves if w.count >= 2}
            if not required <= actual:
                raise tx.Refused("recovery reference lacks required decode sizes", outcome="INCOMPLETE_BASELINE")
        self.expected = tuple(tuple(tuple(ids) for ids in wave) for wave in saved["actual"]["ids"])
        slot.waves = self.waves
        slot.wanted = dict(zip(saved["actual"]["waves"], self.expected))
        self.out["validation"] = {"basis": "parent_tokens"}
        if self.spec["site"].startswith("definitions."):
            self.out["validation"]["snapshot"] = self.spec["site"].split(".")[1]
        self.out["before"] = light.sample(self.waves, self.expected)
        if digest(saved["actual"]) != digest(self.out["before"]):
            raise tx.Uncertain("corrupt parent sample")
        self.out["before_source"] = "verified_parent_reuse" if saved.get("source_tx") else "explicit_parent"
        self.out["timings"]["baseline"] = time.perf_counter()-started
        slot.settings, slot.pending_tx = self.settings, self.data["tx"]
        elapsed = (tx_metrics.clock() - self.c.gate_closed_ns) / 1e9
        available = min(float(getattr(self.c.gate, "timeout", 90)) - 15, 75) - elapsed
        slot.deadline = min(time.monotonic() + available, self.started + self.budget.seconds)
        if available < 1:
            raise tx.Refused("insufficient recovery reserve", outcome="INSUFFICIENT_BUDGET")

    async def _admit(self, plans, digest_id, built, sealed, check):
        slot = self.slot
        gaps = slot.missing()
        if slot.conflicts or gaps:
            return result("commit", "CONSTRAINT_CONFLICT" if slot.conflicts else "EVIDENCE_REQUIRED",
                          missing=gaps, conflicts=sorted(slot.conflicts), **slot.view())
        current = await tools.inventory(self.c, slot)
        slot.check_current(current)
        final = {}
        for role in plans:
            final[role] = []
            for r, seal in zip(current[role], sealed[role]):
                row = dict(r, **{k: seal[k] for k in ("observation_tx", "recheck", "synced")})
                if role == "worker" and plans[role]["recapture"]:
                    hits, terminal = slot.graphs.get(r["rank"], ({}, {}))
                    if not application.matching_replays(row["graph"], hits, terminal):
                        raise tx.Uncertain("worker and transaction replay journals disagree")
                final[role].append(row)
        self.out["after"] = slot.actual
        try:
            report, proof = self.proof(plans, digest_id, built, final, check)
        except (tx.Refused, ValueError) as exc:
            return result("commit", "EVIDENCE_REQUIRED", reason=str(exc)[:250], **slot.view())
        self.out["validation"].update(matches_baseline=True, matches_target=None)
        if slot.recheck:
            self.out["unwrapped"] = slot.clean_sample
        self.detail.update(evidence_ids=slot.evidence, idle_seconds=slot.waited)
        self.finish(digest_id, report, proof, slot.recheck)
        slot.state = "COMMITTING"
        return None

    async def run(self, plans, digest_id, built, phase, check):
        slot = self.slot
        slot.plans, slot.candidate = plans, digest_id
        sealed = await phase("collect")
        light._validate_windows(built, sealed, self.data)
        check(sealed, "built", digest_id)
        installed = application.check(self.data, self.old, digest_id, plans, self.initial, sealed)
        actual = await tools.inventory(self.c, slot)
        slot.bind(actual)
        await tx._confirm_drain(self.c)
        slot.state = "CANDIDATE"
        slot.renew()
        slot.respond(result("apply", "CANDIDATE_INSTALLED", **slot.view(), missing=slot.missing(),
                            installation=installed["evidence"], cleanup=dict(probes=0, identity_verified=True),
                            cost=dict(waves_submitted=0, requests=0, extra_requests=0)))
        self.out["timings"]["verify"] = 0.
        while True:
            op, data = await slot.next()
            if op == "abort":
                slot.state = "ABORTING"
                raise tx.Refused("explicit discard", outcome="ABORT_REQUESTED")
            before = time.monotonic()
            try:
                require(slot.deadline - before > (1. if "inputs" in data else .1),
                        "insufficient reserve", "INSUFFICIENT_BUDGET")
                if op == "commit":
                    answer = await self._admit(plans, digest_id, built, sealed, check)
                    if answer is None:
                        return
                else:
                    answer = await tools.collect(self.c, op, data, slot=slot)
                    if getattr(self.c, "_trial_buffers", None):
                        await trial_state.reset(self.c, "candidate_observed")
            except Invalid as exc:
                answer = result(op, exc.code, reason=str(exc))
            self.out["timings"]["verify"] += time.monotonic()-before
            slot.renew()
            slot.respond(dict(answer, **slot.view()))


Slot.run_type = StagedRun

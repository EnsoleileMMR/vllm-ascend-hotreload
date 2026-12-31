"""An admission fence for structural writes, independent of inference and verifier reports."""
import asyncio
from time import monotonic, perf_counter_ns
from uuid import uuid4

from ..live import definition_history as history, transaction as tx, trial_state, tx_metrics
from ..live.tool_service import isolate
from ..managed.planner import digest
from . import recovery
from .protocol import require, result


def confirmed(test, message):
    if not test:
        raise tx.Uncertain(message)


def graph_room(row):
    limit = row["graph_limit"]
    used = row["graph"]["rebuilds"]
    confirmed(type(limit) is int and type(used) is int and min(limit, used) >= 0, "invalid graph budget")
    return limit - used


def stamp(rows):
    """Only properties owned by a write, never counters, measurements or model outputs."""
    return [dict(rank=r["rank"], role=r["role"], pid=r["pid"], epoch=r["epoch"], stage=r["stage"],
                 binding=(r.get("active") or {}).get("digest", "base"), storage=digest(r["resources"]),
                 graph=digest(r["graph"].get("entries", {})), generation=r["graph"]["rebuilds"],
                 graph_ready=r["graph"]["ready"], probe_active=r["probe_active"]) for r in rows]


def inspect(c, rows, *, stage="clean", target=None, advance=False):
    tx._check(rows, c.baseline, epoch=c.code_epoch + int(advance), stage=stage,
              digest=target if target is not None else c.active_digest)
    confirmed(len(rows) == c.tp and all(r["role"] == "worker" and r["rank"] == i
              and not r["probe_active"] and not r["graph"].get("pending_retirements")
              and not r["graph"].get("opaque_graph_handles")
              and (not r["active"] or r["active"]["stats"]["current"] is True
                   and r["active"]["stats"].get("sealed") is True)
              for i, r in enumerate(rows)), "participant state or cleanup is incomplete")
    return stamp(rows)


def guard(c):
    runtime = c._atomic
    saved = runtime.point
    confirmed(bool(saved) == bool(history.target(c)), "missing or unexpected recovery point")
    if saved:
        entry = c.receipts.get(saved["publication_id"])
        confirmed(saved["publication_id"] == history.target(c) and saved["version"] == c.active_digest
                  and saved["revision"] == c.epoch and saved["spec"] == c.history[-1][1]
                  and saved["parent_id"] == (c.code_stack[-2] if len(c.code_stack) > 1 else "base")
                  and entry and entry[1] == 200 and entry[2]["code"] == "COMMITTED"
                  and entry[2]["point_digest"] == digest(saved), "recovery identity changed")
        trial_state.resident(c)


def rollback_info(c, *, detail=False):
    guard(c)
    point = c._atomic.point
    ok = bool(point and c.gate.open and not c.quarantined and c._atomic.slot is None)
    data = {key: point.get(key) if point else None for key in ("point_id", "parent_id", "publication_id")}
    if detail and point:
        data.update(spec=point["spec"], recapture=point["recapture"], participants=point["participants"])
    return dict(**data, depth=int(point is not None), available=ok, history_policy="single",
                consumed=bool(getattr(c, "rollback_consumed", False)), published=c.active_digest,
                revision=c.epoch, gate_open=c.gate.open, isolated=bool(c.quarantined))


async def stable(c, *, identity=False, sources=False, admit=False):
    guard(c)
    fields = {"checkpoint_identity": True} if identity else {"recovery_sources": True} if sources else None
    rows = await tx.ranks(c, "status", {"admit": True} if admit else fields)
    tx._healthy(c, rows)
    facts = inspect(c, rows)
    confirmed(all(r["lineage"] == c.code_stack for r in rows), "active lineage changed")
    if c._atomic.facts is not None:
        confirmed(facts == c._atomic.facts, "physical publication changed")
    return rows


async def preflight(c, data, *, describe=True):
    info = rollback_info(c, detail=True)
    require(info["depth"] == 1, "no direct parent", "NO_HISTORY")
    require(info["available"], "service is busy", "TX_BUSY")
    for key in ("point_id", "parent_id"):
        require(data.get(key, info[key]) == info[key], "recovery point changed", "STALE_PARENT")
    rows = await stable(c, sources=describe)
    if describe:
        # Project the existing preflight status replies before the admission fence.
        info.update(recovery.impact(info, rows))
        base = info["parent_id"] == "base"
        names = sorted(set.intersection(*(set(r.get("base_available", [])) for r in rows))) if base else []
        info["observable"] = dict(source="base" if base else "direct", base_kernels=names,
                                  affected_base_kernels=sorted(set(names).intersection(info["affected_objects"])),
                                  capture_requires_arm=bool(info["recapture"]),
                                  capture=["graph.capture", "parameters"] if info["recapture"] else [],
                                  inference="explicit_only", guaranteed_hit=False)
    blockers = []
    for row in rows:
        if info["recapture"] and graph_room(row) < 2:
            blockers.append(f"GRAPH_BUDGET_RANK_{row['rank']}")
        if row.get("rss_limit_kb") and row["memory"]["rss_kb"] >= row["rss_limit_kb"]:
            blockers.append(f"RSS_LIMIT_RANK_{row['rank']}")
    if trial_state.resident(c):
        ranks = await tx.ranks(c, "status", {"tool_inventory": True})
        if any(r.get("checkpoint_binding") != trial_state.resident(c) for r in ranks):
            blockers.append("CHECKPOINT_BINDING_CHANGED")
    info.update(available=not blockers, blockers=blockers, cost={"requests": 0})
    return result("rollback.preflight", "RECOVERY_BLOCKED" if blockers else "PREFLIGHT", **info)


class Candidate:
    def __init__(self, c, data, *, undo=False):
        self.c, self.undo = c, undo
        self.owner, self.tx_id = data.get("owner"), data["tx_id"]
        self.pending_tx = self.tx_id
        self.plan_id, self.spec = data["plan_id"], data["spec"]
        self.out = {"request_id": self.tx_id, "plan": data["runtime"]}
        self.started = monotonic()
        self.parent = c.active_digest
        self.start_revision = c.epoch
        self.options = {"atomic": True, "spec": self.spec, "undo": undo, "epoch": c.code_epoch, "tx": self.tx_id}
        if data.get("capture"):
            self.options["capture"] = data["capture"]
        self.plans = {"worker": data["runtime"]}
        self.idle = data.get("lease_ms", 5000) / 1000
        self.waited, self.timer = 0., None
        self.calls, self.windows, self.reports = 0, 0, []
        self.report_index = []
        self.reference_parent = self.restored_link = None
        self.timings = {}
        self.recapture_ns = {}
        self.decided, self.preparing = False, False
        self.captures = []
        self.candidate = None
        self.graphs = bool(data["runtime"]["recapture"])
        self.deadline = self.expires = self.wait_start = 0.

    def verification(self):
        return {"state": "OBSERVED" if self.reports or self.windows else "UNVERIFIED", "inference_requests": self.calls,
                "evidence_ids": self.reports[:], "probes_opened": self.windows,
                **({"evidence_index": self.report_index[:], "index_truncated": len(self.reports) > 32}
                   if self.report_index else {})}

    def view(self):
        t = monotonic()
        return dict(tx_id=self.tx_id, plan_id=self.plan_id, state="CANDIDATE", published=self.parent,
                    resident=self.candidate, gate_open=False, revision=self.start_revision,
                    lease_remaining_ms=max(0, int((self.expires - t)*1000)),
                    budget_remaining_ms=max(0, int((self.deadline - t)*1000)),
                    verification=self.verification(), timings_ns=self.timings.copy())

    def renew(self):
        self.wait_start = monotonic()
        self.expires = min(self.deadline, self.wait_start + min(self.idle, 10. - self.waited))
        self._arm_expiry()

    def _arm_expiry(self):
        # uvloop timers can fire before the monotonic deadline, notably when
        # rounded to whole milliseconds. Never treat an early wakeup as expiry
        # and never discard the remaining lease. One handle owns each lease.
        loop = asyncio.get_running_loop()

        def wake():
            if self.timer is handle:
                self._expiry_task = loop.create_task(self._expired(handle))

        handle = loop.call_later(max(.002, self.expires - monotonic()), wake)
        self.timer = handle

    def claim(self, body):
        require(body["tx_id"] == self.tx_id, "different candidate", "STALE_TX")
        require(body["owner"] == self.owner, "owner mismatch", "NOT_OWNER")
        require(monotonic() < self.expires, "candidate expired", "LEASE_EXPIRED")
        self.waited += monotonic() - self.wait_start
        self.timer.cancel()
        self.timer = None

    async def _expired(self, handle):
        c = self.c
        async with c.lock:
            if (c._atomic.slot is not self or self.decided or self.timer is not handle
                    or c.quarantined or getattr(c, "_waiting_release", None)):
                return
            if monotonic() < self.expires:
                self._arm_expiry()
                return
            self.timer = None
            try:
                await self.restore("expired", "LEASE_EXPIRED")
            except (Exception, asyncio.CancelledError) as exc:
                isolate(c, exc)

    async def phase(self, action):
        t = perf_counter_ns()
        try:
            rows = await tx.ranks(self.c, action, self.options.copy())
            if any("recapture_ns" in r for r in rows):
                self.recapture_ns[action] = [r.get("recapture_ns") for r in rows]
            return rows
        finally:
            self.timings[action] = self.timings.get(action, 0) + perf_counter_ns() - t

    def cost(self, workers, through):
        # One read of the existing RPC results. Parallel rank spans overlap,
        # and the recapture span includes retirement and synchronization.
        cost = dict(requests=0, extra_requests=0, transaction_phases_ns=self.timings.copy(),
                    rank_recapture_ns=self.recapture_ns.copy(),
                    triton_compile_ns=None)
        if workers and "local_spans" in workers[0]:
            from .diagnostics import add_compilation
            add_compilation(cost, workers, self.tx_id, through)
        return cost

    def check_current(self, groups):
        c = self.c
        rows = groups["worker"]
        confirmed(not c.gate.open and c.epoch == self.start_revision and c.active_digest == self.parent
                  and self.built == inspect(c, rows, target=self.candidate, stage="built")
                  and all(r["verification_tx"] == self.tx_id for r in rows), "candidate drift")

    async def begin(self):
        c = self.c
        c._atomic_mode = True
        t = perf_counter_ns()
        self.settings = await tx._drain(c)
        self.timings["drain"] = perf_counter_ns() - t
        c._atomic.slot = self
        c.journal.record("begin", self.tx_id, spec=self.spec, undo=self.undo, epoch=c.epoch)
        try:
            before = await stable(c, admit=not self.undo)
            self.initial = stamp(before)
            if not self.undo:
                from ..live.resource_budget import summarize
                tx.admit(self.out, summarize(before), self.tx_id)
            if not self.undo and c._atomic.observations and c._atomic.observations.samples:
                from ..verifier import archive
                self.reference_parent = digest(archive.version(c))
            if self.graphs:
                reserve = 2 + (2 if not self.undo and (c._atomic.point or {}).get("recapture") else 0)
                if any(graph_room(r) < reserve for r in before):
                    raise tx.Refused("insufficient recovery budget", outcome="INSUFFICIENT_BUDGET")
            if self.undo:
                await trial_state.reopen(c, self.out)
            else:
                await trial_state.begin(c, self.spec, self.out)
            self.preparing = True
            ready = await self.phase("prepare")
            self.candidate, plan = ready[0]["digest"], ready[0]["plan"]
            tx._require(all(r["plan"] == plan and r["digest"] == self.candidate for r in ready),
                        "prepared identities differ")
            tx._require({k: plan[k] for k in ("site", "kind", "variant", "targets") if k in plan} == self.spec,
                        "different change scope")
            tx._require(digest(plan) == digest(self.out["plan"]), "prepared runtime plan changed")
            if self.undo:
                tx._require(self.candidate == c._atomic.point["parent_id"], "different parent")
            tx._graph_scope(c, before, spec=self.spec, plan=plan)
            c.journal.record("prepared", self.tx_id, digest=self.candidate, ranks=len(ready))
            self.options["installing"] = True
            installed = await self.phase("install")
            confirmed(all(r["installed_tx"] == self.tx_id for r in installed), "invalid install acknowledgment")
            self.options["building"] = True
            built = await self.phase("rebuild")
            self.built = inspect(c, built, stage="built", target=self.candidate)
            for old, now, row in zip(self.initial, self.built, built):
                confirmed(old["pid"] == now["pid"] and now["generation"] == old["generation"] + int(self.graphs)
                          and (self.graphs or old["graph"] == now["graph"])
                          and row["verification_tx"] == self.tx_id, "wrong graph generation or owner")
            self.captures = [r.get("capture_event") for r in built]
            self.windows += int(any(self.captures))
            await tx._confirm_drain(c)
            self.deadline = self.started + min(75., getattr(c.gate, "timeout", 90) - 15)
            if monotonic() + .1 >= self.deadline:
                raise tx.Refused("no remaining candidate lease", outcome="INSUFFICIENT_BUDGET")
        except tx.Refused as exc:
            scratch = self.out.get("trial_buffers")
            if (not self.preparing and scratch and len(scratch["events"]) == 1
                    and scratch["events"][0].get("refused") and not getattr(c, "_trial_buffers", None)):
                self.out.pop("trial_buffers")
            code = getattr(exc, "outcome", None) or "NOT_APPLIED"
            if self.undo:
                code = "RESTORED_AFTER_ERROR"
            return await self.restore("rollback.execute" if self.undo else "apply", code, str(exc))
        if self.undo:
            return await self.commit()
        self.renew()
        return result("apply", "CANDIDATE_INSTALLED", **self.view(), participants=self.built,
                      resource_budget=self.out["resource_budget"],
                      cost=self.cost(built, "rebuild"), cleanup={"confirmed": True, "open_windows": 0})

    async def ready(self):
        rows = await tx.ranks(self.c, "status")
        self.check_current({"worker": rows})
        blockers = []
        for row in rows:
            if self.graphs and not self.undo and graph_room(row) < 2:
                blockers.append("GRAPH_BUDGET_RANK_" + str(row["rank"]))
            if row.get("rss_limit_kb") and row["memory"]["rss_kb"] >= row["rss_limit_kb"]:
                blockers.append("RSS_LIMIT_RANK_" + str(row["rank"]))
        await tx._confirm_drain(self.c)
        return blockers

    async def commit(self, dry=False):
        c = self.c
        blockers = await self.ready()
        if self.undo and blockers:
            return await self.restore("rollback.execute", "RESTORED_AFTER_ERROR", ",".join(blockers))
        if blockers or dry:
            self.renew()
            return result("commit", "INSUFFICIENT_BUDGET" if blockers else "PREFLIGHT",
                          blockers=blockers, available=not blockers, **self.view())
        c.journal.record("commit", self.tx_id, tx=self.tx_id, digest=self.candidate, protocol=3)
        self.decided = True
        if not self.undo and history.whole(self.spec) and c.history:
            self.options["retire_after_commit"] = True
        rows = await self.phase("commit")
        after = inspect(c, rows, target=self.candidate, advance=True)
        for old, now in zip(self.built, after):
            confirmed(dict(old, stage="clean", epoch=old["epoch"] + 1) == now, "rank changed during decision")
        c.code_epoch += 1
        c.active_digest = self.candidate
        if self.undo:
            c.code_stack.pop()
        else:
            c.code_stack.append(self.candidate)
        confirmed(all(r["lineage"] == c.code_stack for r in rows), "post-commit lineage mismatch")
        c.committed_tx = self.tx_id if self.options.get("retire_after_commit") else None
        self.out["workers"] = rows
        await trial_state.reset(c, "rollback_final" if self.undo else "candidate_final", finish=True)
        await tx._confirm_drain(c)
        self.new_point = None
        if not self.undo:
            self.new_point = dict(publication_id=self.tx_id, point_id=uuid4().hex, version=self.candidate,
                                  spec=self.spec, revision=c.epoch+1, recapture=self.graphs,
                                  parent_id=self.parent, plan_id=self.plan_id, participants=self.initial,
                                  runtime=self.out["plan"])
            if self.reference_parent and "trial_buffers" not in self.out:
                self.new_point["reference_parent"] = self.reference_parent
        elif c._atomic.point.get("reference_parent") and "trial_buffers" not in self.out:
            # No references to the consumed point, source or executable history.
            point = c._atomic.point
            self.restored_link = dict(subject=point["reference_parent"], before=digest(point["participants"]),
                                      publication_id=point["publication_id"], recapture=self.graphs)
        return self.hold("rollback.execute" if self.undo else "commit",
                         "ROLLED_BACK" if self.undo else "COMMITTED", after)

    async def restore(self, op, code, reason=None, *, capture=None):
        c = self.c
        confirmed(not self.decided and not c.gate.open, "cannot reverse a decided operation")
        self.options["capture"] = capture
        rows = await self.phase("abort") if self.preparing else await tx.ranks(c, "status")
        after = inspect(c, rows)
        for old, now in zip(self.initial, after):
            same = ("rank", "role", "pid", "binding", "storage", "epoch", "stage")
            confirmed(all(old[k] == now[k] for k in same), "prior owner was not restored")
            if self.options.get("building") and self.graphs:
                confirmed(1 <= now["generation"] - old["generation"] <= 2, "graph restore missing")
            else:
                confirmed(old == now, "unexpected graph change")
        confirmed(all(r["lineage"] == c.code_stack for r in rows), "recovery lineage mismatch")
        await trial_state.reset(c, "abort_final", finish=True)
        await tx._confirm_drain(c)
        guard(c)
        self.captures = [r.get("capture_event") for r in rows]
        self.windows += int(any(self.captures))
        self.new_point = c._atomic.point
        self.out["workers"] = rows
        if op in ("commit", "rollback.execute"):
            return self.hold(op, code, after, reason)
        verified = recovery.proof(self.out, "abort_final", after)
        c.journal.record("aborted", self.tx_id, protocol=3, code=code)
        await tx._release(c)
        c._atomic.facts = after
        if self.graphs and self.options.get("building"):
            c._atomic.captures = self.captures
        c._atomic.previous = dict(tx_id=self.tx_id, state=code, published=self.parent, resident=self.parent)
        c._atomic.slot = None
        c.gate.open = True
        return result("abort" if op == "expired" else op, code, tx_id=self.tx_id, reason=reason,
                      published=self.parent, resident=self.parent, gate_open=True,
                      cleanup={"confirmed": True}, integrity=self.integrity(after),
                      verification=self.verification(), timings_ns=self.timings,
                      admission_closed_ns=tx_metrics.clock()-c.gate_closed_ns, cost=self.cost(rows, "abort"), **verified)

    def integrity(self, rows):
        return dict(participants=rows, managed_state_restored=True, restored=True, cleanup_confirmed=True,
                    graph_scope=recovery.graph_scope(self.initial, rows, self.out["workers"]),
                    checkpoint=self.out.get("trial_buffers", {}).get("verified"),
                    inference_verification="UNVERIFIED", requests=0)

    def hold(self, op, code, rows, reason=None):
        c = self.c
        confirmed(getattr(c, "_waiting_release", None) is None and not c.gate.open and not c.quarantined,
                  "cannot hold transaction for acknowledgment")
        actual = self.candidate if self.decided else self.parent
        epoch = self.epoch = c.epoch + int(self.decided)
        receipt = dict(tx_id=self.tx_id, instance=c.instance, plan_id=self.plan_id, code=code,
                       prior_version=self.parent, version=actual, before=self.initial, after=rows,
                       expected_revision=c.epoch, revision=epoch, point_digest=digest(self.new_point),
                       decision="restore" if not self.decided else "rollback" if self.undo else "commit",
                       **trial_state.attestation(self.out))
        self.receipt = receipt
        self.guard = dict(tx_id=self.tx_id, receipt_id=digest(receipt), revision=epoch)
        self.reverse, self.recovery = self.undo, not self.decided
        c._waiting_release = self
        self.timer = asyncio.get_running_loop().call_later(15., self._lost)
        return result(op, code, tx_id=self.tx_id, reason=reason, released=False, release_pending=True,
                      revision=epoch, gate_open=False, published=self.parent, resident=actual,
                      transaction=receipt, receipt_id=self.guard["receipt_id"], point=self.new_point,
                      scratch=self.out.get("trial_buffers"),
                      cost=self.cost(self.out["workers"], "commit" if self.decided else "abort"),
                      integrity=self.integrity(rows) if self.undo or not self.decided else None,
                      cleanup={"confirmed": True}, verification=self.verification(), timings_ns=self.timings)

    def _lost(self):
        if self.c._waiting_release is self:
            isolate(self.c, "decision acknowledgment timeout")

    def _remember(self):
        # Full idempotent decisions live in the controller's durable Records.
        # Only the current publication, its direct parent and this last reply
        # can still participate in local V3 operations (including TP1 scratch).
        c = self.c
        keep = {self.tx_id, *(rid for rid, _ in c.history)}
        if getattr(c, "snapshot_parent", None):
            keep.add(c.snapshot_parent[0])
        c.receipts[self.tx_id] = (digest(self.receipt), 200, dict(code=self.receipt["code"],
                request_id=self.tx_id, point_digest=digest(self.new_point),
                **({"trial_buffers": self.out["trial_buffers"]}
                   if not self.undo and "trial_buffers" in self.out else {})))
        for key in c._atomic.local_replies - keep:
            c.receipts.pop(key, None)
        c._atomic.local_replies = keep

    async def release(self, ack):
        c = self.c
        confirmed(not c.quarantined and not c.gate.open and self.guard == ack
                  and digest(self.receipt) == ack["receipt_id"] and c._waiting_release is self,
                  "wrong durable decision")
        if self.decided:
            if not self.undo:
                await history.finalize(c, self.spec, self.out)
            history.publish(c, self.spec, self.out, self.undo)
            c.epoch = self.epoch
            c._atomic.point = self.new_point
            self._remember()
        guard(c)
        c._atomic.facts = self.receipt["after"]
        if self.graphs:
            c._atomic.captures = self.captures
        c.journal.record("controller_verified", self.tx_id, epoch=c.epoch, decision=digest(ack))
        await tx._release(c)
        confirmed(not c.quarantined and c._waiting_release is self, "lost release")
        self.timer.cancel()
        if self.decided:
            c._atomic.restored_link = None
            if self.restored_link:
                from ..verifier import archive
                c._atomic.restored_link = archive.Record.seal(dict(self.restored_link, **ack,
                    current=digest(archive.version(c)), after=digest(c._atomic.facts)))
        c._atomic.previous = dict(tx_id=self.tx_id, state=self.receipt["code"],
                                  published=c.active_digest, resident=c.active_digest)
        c._atomic.slot = c._waiting_release = None
        c.gate.open = True
        return dict(code="RELEASED", gate_open=True, published=c.active_digest, resident=c.active_digest,
                    release_pending=False, admission_closed_ns=tx_metrics.clock()-c.gate_closed_ns, **ack)

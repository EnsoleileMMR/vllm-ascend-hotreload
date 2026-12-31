"""Explicit named persistence and one-switch online restoration. No inference policy."""
import asyncio
from time import time_ns, perf_counter_ns

from ..managed.definition_plan import Delivery
from ..managed.planner import Rejected, digest
from ..managed.tools import _freeze
from . import planning, sources, control
from .protocol import Invalid, require
from ..rollback.store import Store


def library(ctl):
    if not hasattr(ctl.atomic, "library"):
        from pathlib import Path
        import os
        from ..rollback.store import ENV
        destination = Path(os.environ.get(ENV, ctl.folder.parent / "checkpoints"))
        require(not ctl.workspace or not destination.resolve().is_relative_to(ctl.workspace.root),
                "store must be outside the workspace", "UNTRUSTED_SOURCE")
        obj = Store(ctl.folder)
        ctl.atomic.library = obj
        ctl.atomic.cache = {}
    return ctl.atomic.library


async def identity(ctl, path, state):
    require(state["code"] == "READY", "service busy", "TX_BUSY")
    answer = await ctl.request(path, state, "v3.identity", {"expected_revision": state["revision"]})
    require(answer["code"] == "LAYOUT", "cannot identify running version", answer["code"])
    require(answer["revision"] == state["revision"], "service changed", "STALE_REVISION")
    return answer


def environment(doc, cache, started_ns=None):
    return sources.dependencies(doc["environment"]["model"], cache, started_ns=started_ns)


async def workspace(ctl, active):
    try:
        disk = await _freeze(ctl)
        return {"workspace_diverged": disk.id != active.id, "workspace_snapshot": disk.id}
    except (OSError, ValueError, Rejected):
        return {"workspace_diverged": None, "workspace_snapshot": None}


async def save(ctl, path, state, data, store):
    live = await identity(ctl, path, state)
    active, source = sources.current(ctl, state, live)
    doc = dict(created_ns=time_ns(), base={}, effective={}, base_commit=ctl.workspace.base, base_tree=active.base_tree,
               origin=dict(instance=state["instance"], revision=state["revision"], version=live["version"],
                           participants=live["participants"], approval="agent_selected"),
               environment=live["environment"], origins=live["origins"],
               bindings=[digest(slots) for slots in live["slots"]], recipe={k: source[k] for k in
                   ("definitions", "changes", "strategy", "dependencies", "parameters", "launches", "executor_sites")
                   if k in source}, reference_id=data.get("reference_id"), specialization="unknown",
               startup=getattr(ctl, "startup_recipe", {}))
    if "reference_id" in data:
        sample = await ctl.request(path, state, "v3.export_reference", {"reference_id": data["reference_id"]})
        require(sample["code"] == "REFERENCE", "reference is not portable", sample["code"])
        doc["reference"] = sample["reference"]
    doc["dependencies"] = await asyncio.to_thread(environment, doc, ctl.atomic.cache,
                                                  getattr(ctl.workspace, "startup_ns", None))
    # No other controller mutation can run while this lock is held. Confirm a fresh
    # participant snapshot after any slow external-file hashing.
    again = await identity(ctl, path, state)
    require(again["participants"] == live["participants"] and again["version"] == live["version"]
            and again["slots"] == live["slots"] and again["origins"] == live["origins"]
            and again["environment"] == live["environment"], "publication changed", "STALE_REVISION")
    result = await asyncio.to_thread(store.write, data, doc, sources.chunks(ctl.workspace, active, doc))
    return dict(result, running_content_id=doc["content_id"], **await workspace(ctl, active))


def load(store, data, op):
    with store.connect() as db:
        key = store.select(db, data)
        doc = store.doc(db, key)
        snap = sources.read(store, db, doc)
        summary = store.summary(db, key, doc)
        if op in ("checkpoint.info", "checkpoint.startup"):
            summary.update(storage=store.measure(db), dependencies=doc["dependencies"],
                           environment=doc["environment"], recipe=doc["recipe"], startup=doc["startup"],
                           identity_verified=True, specialization=doc["specialization"])
        return key, doc, snap, summary


def budget(live, plan):
    if not plan["runtime"]["recapture"]:
        reserve = 0
    else:
        reserve = max(3, 2 + 2*int(live["prior_recapture"]))
    for item in live["budgets"]:
        require(item["room"] >= reserve and (not item["limit_kb"] or item["rss_kb"] < item["limit_kb"]),
                "insufficient graph or RSS recovery budget", "INSUFFICIENT_BUDGET")


async def restore(ctl, path, state, data, key, doc, snapshot):
    live = await identity(ctl, path, state)
    require(doc["dependencies"] == await asyncio.to_thread(environment, doc, ctl.atomic.cache),
            "external model, software or device identity changed", "DEPENDENCY_UNAVAILABLE")
    require(doc["environment"] == live["environment"] and doc["origins"] == live["origins"],
            "different running configuration", "RESTART_REQUIRED")
    prior, _ = sources.current(ctl, state, live)
    require(prior.base_tree == doc["base_tree"], "different installed tree", "RESTART_REQUIRED")
    current = sources.content(prior, doc["base"])
    info = dict(checkpoint_id=key, content_id=doc["content_id"], previous_content=current,
                cost=dict(requests=0, extra_requests=0))
    if current == doc["content_id"]:
        return dict(code="NO_CHANGE", running_content_id=current, **info, **await workspace(ctl, prior))
    delivery = Delivery(ctl.workspace)
    try:
        try:
            plan, snap = await planning.prepare(ctl, path, state, {"snapshot": snapshot.id},
                "L2", delivery, frozen=snapshot, restoring=True, cost=info["cost"])
        except (Invalid, Rejected) as exc:
            if exc.code in {"STALE_REVISION", "UNAVAILABLE", "QUARANTINED", "TX_BUSY", "STALE_INSTANCE"}:
                raise
            return dict(code="RESTART_REQUIRED", blocker=exc.code, reason=str(exc)[:300], **info)
        budget(live, plan)
        if data.get("dry_run"):
            return dict(code="ONLINE_READY", plan_id=digest(plan), levels=plan["runtime"]["levels"],
                        recapture=plan["runtime"]["recapture"], gate_open=True, **info,
                        running_content_id=current, **await workspace(ctl, prior))
        answer = await control.install(ctl, path, state, data, plan, snap, restored_id=key)
        if answer["code"] != "CANDIDATE_INSTALLED":
            return dict(answer, checkpoint_id=key)
        decision = dict(owner=data["owner"], tx_id=answer["tx_id"], expected_revision=state["revision"])
        reply = await control.decide(ctl, path, state, "commit", decision)
        if reply["code"] == "INSUFFICIENT_BUDGET":
            recovered = await ctl.request(path, state, "v3.abort", decision)
            if recovered["code"] == "ABORTED":
                ctl.atomic.pending = None
                return dict(recovered, code=reply["code"], checkpoint_id=key)
            return dict(recovered, checkpoint_id=key)
        if reply["code"] != "COMMITTED":
            return dict(reply, checkpoint_id=key)
        rows = reply["transaction"]["after"]
        info["cost"].update(reply["cost"])
        return dict(reply, code="CHECKPOINT_RESTORED", running_content_id=doc["content_id"],
                    integrity=dict(managed_state_restored=True, graph_ready=all(r["graph_ready"] for r in rows),
                                   ranks_confirmed=[r["rank"] for r in rows], data="NOT_APPLICABLE",
                                   cleanup_confirmed=reply["cleanup"]["confirmed"]),
                    **info, **await workspace(ctl, snapshot))
    finally:
        delivery.close()


async def dispatch(ctl, path, state, op, data):
    start = perf_counter_ns()
    store = library(ctl)
    if op == "checkpoint.list":
        reply = await asyncio.to_thread(store.listing)
    elif op == "checkpoint.release":
        reply = await asyncio.to_thread(store.release, data)
    elif op in ("checkpoint.create", "checkpoint.update"):
        reply = await save(ctl, path, state, data, store)
    else:
        with store.pin():
            key, doc, snap, summary = await asyncio.to_thread(load, store, data, op)
            if op in ("checkpoint.info", "checkpoint.startup"):
                reply = dict(summary, code="CHECKPOINT_INFO" if op.endswith("info") else "STARTUP_SPEC")
            elif op == "import_reference":
                require(doc["reference_id"] == data["reference_id"] and doc.get("reference"),
                        "no such reference", "NO_BASELINE")
                require(doc["environment"] == (await identity(ctl, path, state))["environment"]
                        and doc["dependencies"] == await asyncio.to_thread(environment, doc, ctl.atomic.cache),
                        "not a comparable deployment", "STALE_EVIDENCE")
                reply = await ctl.request(path, state, "v3.import_reference",
                                          dict(checkpoint_id=key, reference=doc["reference"]))
            elif op == "checkpoint.restore":
                reply = await restore(ctl, path, state, data, key, doc, snap)
            else:
                raise Invalid("unsupported checkpoint operation")
    reply.setdefault("cost", dict(requests=0, extra_requests=0, admission_closed_ns=0))
    reply["cost"].update(elapsed_ns=perf_counter_ns()-start,
                         admission_closed_ns=reply.get("admission_closed_ns", 0))
    return reply

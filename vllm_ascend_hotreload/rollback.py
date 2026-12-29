"""Management-only, single-parent recovery tools. No trigger or experiment policy."""
from .live import definition_history
from vllm_ascend_hotreload.tools.protocol import result, require
from .verifier import archive, tools
from .verifier.model import digest


def status(c, info=False):
    state = definition_history.snapshot(c)
    rid = state["rollback_target"]
    slot = getattr(c, "_candidate", None)
    point = c.snapshot_parent if getattr(c, "snapshot_parent", None) else None
    parent = point[1]["variant"] if point else "base"
    receipt = c.receipts.get(rid) if rid else None
    item = receipt[2] if receipt else {}
    plan = item.get("verification", {}).get("plan", {})
    parent_id = plan.get("parent", parent) if rid else None
    safe = not c.quarantined and not c.lock.locked() and c.gate.open
    available = bool(rid and receipt and safe and state.get("history_policy") == "single")
    extra = {}
    if info and rid:
        spec = c.history[-1][1]
        extra = dict(objects=spec.get("targets") or [spec["site"]], spec_digest=digest(spec),
                     participants=[{k: p.get(k) for k in ("role", "rank", "pid", "epoch", "rebuild", "graph")}
                                   for p in plan.get("participants", [])],
                     parent_receipt=point[0] if point else None, mode=item.get("verification", {}).get("mode"),
                     reference_digest=item.get("light", {}).get("reference_id"),
                     token_digest=item.get("before", {}).get("tokens"), dependencies=list(c.code_stack))
        if "trial_buffers" in item:
            rows = item["trial_buffers"]["events"][0]["fields"]
            extra["protected_fields"] = [r["field"] for r in rows]
            extra["checkpoint_bytes"] = sum(r["bytes"] for r in rows)
    return result("rollback.info" if info else "rollback.status",
                  "RECOVERY_INFO" if info else "RECOVERY_STATUS", available=available,
                  parent_id=parent_id, publication_id=rid, published=tools.content(c),
                  pending=slot.tx_id if slot else None, depth=state.get("rollback_depth"),
                  consumed=bool(getattr(c, "rollback_consumed", False)), isolated=bool(c.quarantined),
                  history_policy=state.get("history_policy"), mutable=False, **extra)


async def preflight(c):
    """No fence, writes, probes or inference. Execute revalidates under the real transaction lock."""
    from .live import transaction as tx
    row = status(c, True)
    # The caller owns c.lock for this read.
    require(row["publication_id"], "no unconsumed parent", "NO_HISTORY")
    require(row["mode"] == "LIGHT" and row["depth"] == 1, "need a protected LIGHT parent", "UNSUPPORTED")
    blockers = []
    try:
        definition_history.protect(c)
        doc = c.light_archive.read(c)
        require(doc is not None, "missing published evidence", "EVIDENCE_MISSING")
        groups = await tools.inventory(c)
        tx._healthy(c, groups["worker"])
        credential = tx.trial_state.resident(c)
        if any(w.get("checkpoint_binding") != credential for w in groups["worker"]):
            blockers.append("CHECKPOINT_BINDING_CHANGED")
        if digest(archive.physical(groups)) != digest(doc["facts"]):
            blockers.append("PHYSICAL_IDENTITY_CHANGED")
        if not c.gate.open or c.quarantined or getattr(c, "_candidate", None):
            blockers.append("GATE_NOT_READY")
        graph_required = any(p["rebuild"] for p in row["participants"])
        for w in groups["worker"]:
            if graph_required and w["graph"]["rebuilds"] + 2 > w["graph_limit"]:
                blockers.append("GRAPH_BUDGET_RANK_" + str(w["rank"]))
            if w["rss_limit_kb"] and w["memory"]["rss_kb"] >= w["rss_limit_kb"]:
                blockers.append("RSS_LIMIT_RANK_" + str(w["rank"]))
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, tx.Refused, tx.Uncertain) as exc:
        blockers.append("PREFLIGHT_UNCONFIRMED: " + str(exc)[:180])
    return dict(row, action="rollback.preflight", code="PREFLIGHT" if not blockers else "RECOVERY_BLOCKED",
                blockers=blockers, available=not blockers, complete=not blockers,
                errors=[dict(stage="preflight", reason=b) for b in blockers],
                cost=dict(waves_submitted=0, requests=0, extra_requests=0))


def integrity(engine):
    """Report mandatory restoration work separately from explicit observations."""
    check = engine.get("verification", {})
    light = engine.get("light", {})
    events = [r for r in light.get("waves", ()) if r["phase"] in ("parent", "recovery", "unwrapped")]
    sizes = {key: len(row) for key, row in zip(engine.get("before", {}).get("waves", ()),
                                              engine.get("before", {}).get("ids", ()))}
    groups = engine.get("recovered_participants") or {k: engine.get(k+"s", []) for k in ("worker", "engine")}
    participants = []
    for group in groups.values():
        for row in group:
            participants.append(dict(role=row["role"], rank=row["rank"], pid=row["pid"], epoch=row["epoch"],
                                     version=(row.get("active") or {}).get("digest", "base"),
                                     storage_digest=digest(row.get("resources")), graph=row.get("graph"),
                                     probe_active=row["probe_active"]))
    return dict(requests=sum(sizes.get(k, 0) for e in events for k in e["keys"]),
                waves=sum(len(e["keys"]) for e in events), inference_ns=sum(e["ns"] for e in events),
                graphs=[p.get("graph") for p in participants if p.get("graph")], participants=participants,
                execution=check.get("recovery_execution", check.get("execution")),
                accuracy=check.get("accuracy"), clean=check.get("clean"),
                checkpoint=engine.get("trial_buffers", {}).get("verified"),
                admission_closed_ns=engine.get("admission_closed_ns"),
                restored=bool(engine.get("baseline_restored") or engine.get("code") == "ROLLED_BACK"
                              or check.get("recovery") == "PASS" and check.get("clean") is True))


async def execute(controller, path, transfer, state, data, precheck):
    """Only an explicit rollback request reaches the existing journalled inverse transaction."""
    require(precheck["code"] == "PREFLIGHT" and precheck.get("available"),
            "unavailable parent", precheck["code"])
    require(precheck["publication_id"] == state["rollback_target"]
            and data.get("parent_id", precheck["parent_id"]) == precheck["parent_id"],
            "unrelated recovery point", "STALE_PARENT")
    from uuid import uuid4
    rid = uuid4().hex
    outcome = await controller._dispatch({"action": "rollback", "request_id": rid,
                                          "expected_revision": state["revision"], "max_level": "L2",
                                          "on_busy": "drain"}, transfer, defer_rollback=True)
    engine = outcome.get("evidence", {})
    code = outcome["code"]
    current = None
    if code in ("ROLLED_BACK", "RESTORED_AFTER_ERROR"):
        from .managed.tools import release
        controller.uncertain = rid
        await release(controller, path, state, engine)
        controller.uncertain = None
        if code == "RESTORED_AFTER_ERROR":
            current = precheck["published"]
    if code == "RECOVERY_REQUIRED":
        from .managed.tools import _isolate
        fenced = await _isolate(controller, path, state)
        return result("rollback.execute", code, tx_id=rid, isolated=fenced, reason=engine.get("reason"))
    detail = {}
    if data.get("detail"):
        detail["runtime_evidence"] = {k: v for k, v in engine.items() if k != "trial_buffers"}
        detail["restored_plan"] = precheck["spec_digest"]
    return result("rollback.execute", code, tx_id=rid, revision=outcome.get("revision") or state["revision"],
                  parent_id=precheck["parent_id"], publication_id=precheck["publication_id"],
                  integrity=integrity(engine), reason=engine.get("reason", outcome.get("reason")),
                  **detail, controller_operation_id=rid,
                  objects=precheck["objects"], restored_revision=outcome.get("restored_revision"),
                  published=current, resident=current, isolated=False,
                  gate_open=True if code in ("ROLLED_BACK", "RESTORED_AFTER_ERROR") else None,
                  cleanup=engine.get("light", {}).get(
                      "recovery_cleanup" if code == "RESTORED_AFTER_ERROR" else "cleanup"))

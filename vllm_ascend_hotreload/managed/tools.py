"""Controller adapter for Agent protocol 2. Never reinterpret v2 apply as legacy publication."""
import asyncio
from collections import OrderedDict
import logging
from uuid import uuid4

from .definition_plan import Delivery
from .ipc import private
from .planner import Rejected, digest
from .receipts import Records
from vllm_ascend_hotreload.tools.protocol import READ, SCHEMA, Invalid, require, result, validate


def _records(ctl):
    if not hasattr(ctl, "_agent_records"):
        ctl._agent_records = Records(private(ctl.folder / "agent", create=True))
        ctl._diffs = OrderedDict()
        ctl._staged = None
    return ctl._agent_records


def _wrap(op, reply):
    if reply.get("schema") == SCHEMA:
        return reply
    return result(op, reply.get("code", "UNAVAILABLE"),
                  **{k: v for k, v in reply.items() if k not in ("code", "action", "schema")})


async def _isolate(ctl, path, state):
    """An uncertain decision cannot be followed by another write or a speculative inverse."""
    try:
        answer = await ctl.request(path, state, "v2.isolate", {})
        return answer.get("code") == "QUARANTINED"
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
            ValueError, TypeError, AttributeError, RuntimeError):
        return None  # no reply is not a confirmed state


async def release(ctl, path, state, engine):
    """Open only after the durable publication receipt and all-rank proof agree."""
    from ..verifier.application import recovery_id
    from ..live.trial_state import attestation
    from ..live.transaction import Uncertain
    rid = engine["request_id"]
    item = ctl.records.get(rid)
    require(item and item["result"]["code"] in ("COMMITTED", "ROLLED_BACK", "RESTORED_AFTER_ERROR")
            and engine.get("release_pending") and digest(item["result"]["evidence"]) == digest(engine),
            "missing durable controller decision", "COMMIT_UNKNOWN")
    recovered = item["result"]["code"] == "RESTORED_AFTER_ERROR"
    proof_id = recovery_id(engine) if recovered else engine["verification"]["proof_id"]
    try:
        checkpoint = attestation(engine)
    except (Uncertain, ValueError, AttributeError, KeyError, TypeError, IndexError) as exc:
        raise RuntimeError("unconfirmed restoration transcript") from exc
    guard = dict(tx_id=rid, revision=engine["epoch"], proof_id=proof_id, **checkpoint)
    response = await ctl.request(path, state, "v2.release", guard)
    if (response.get("code") != "RELEASED" or response.get("gate_open") is not True
            or any(response.get(k) != v for k, v in guard.items())
            or response.get("release_pending") is not False):
        raise RuntimeError("unconfirmed release")
    timing = {k: response[k] for k in ("admission_closed_ns", "executor_fence_s", "release_pending")}
    engine.update(timing)
    item["result"]["evidence"].update(timing)
    ctl.records.save(rid, item["fingerprint"], item["result"])
    return timing


def _current(ctl, state):
    active = state.get("active_definition") or state.get("rollback_target")
    if not active:
        return {}
    record = ctl.records.get(active)
    require(record and record["result"]["code"] == "COMMITTED", "missing publication", "UNKNOWN_REVISION")
    return record["result"]["plan"].get("source") or {}


async def _freeze(ctl):
    from .restart import freeze
    require(ctl.workspace, "enrol a source workspace at serve time", "WORKSPACE_NOT_ENROLLED")
    return await asyncio.to_thread(freeze, ctl.workspace, str(ctl.workspace.root), complete=True)


async def _diff(ctl, state, data):
    if "spec" in data:
        source = {"spec": data["spec"]}
        changes = [{"spec_digest": digest(data["spec"])}]
    else:
        frozen = await _freeze(ctl)
        source = {"snapshot": frozen.id}
        parent = _current(ctl, state)
        old = {r["path"]: r for r in parent.get("files", ())}
        new = {r["path"]: r for r in frozen.report()["files"]}
        changes = [dict(path=k, previous=old[k]["target"] if k in old else new[k]["base"],
                        target=new[k]["target"] if k in new else old[k]["base"])
                   for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
        if parent.get("snapshot") == frozen.id or not frozen.files and not parent:
            return result("diff", "NO_CHANGE", changes=[])
    pin = dict(instance=state["instance"], revision=state["revision"], **source)
    key = digest(pin)
    ctl._diffs[key] = pin
    while len(ctl._diffs) > 128:
        ctl._diffs.popitem(last=False)
    return result("diff", "DIFF_READY", diff_id=key, changes=changes, snapshot=source.get("snapshot"))


def _supported(plan, state):
    runtime = plan["runtime"]
    require(plan["instance"] == state["instance"] and plan["base_revision"] == state["revision"],
            "deployment or publication changed", "STALE_PLAN")
    require((plan.get("verification") or {}).get("mode") == "LIGHT"
            and plan["spec"].get("kind") in ("python", "triton")
            and set(runtime["levels"]) <= {"L0", "L1", "L2"}
            and all(target.startswith("worker:") for target in plan["modify"])
            and not plan.get("workload") and not plan.get("logprob_ref")
            and not plan["spec"]["site"].startswith(("sample.token_ranks", "sample.log_softmax")),
            "only reversible Worker LIGHT updates are supported", "UNSUPPORTED")
    actions = set(runtime["actions"])
    require("unsupported_trial_state" not in actions, "unprotected mutable state", "UNSUPPORTED_STATE")
    if actions & {"checkpoint_cpu_mirrors", "check_trial_state"}:
        require(state["topology"]["tp"] == 1 and runtime["levels"] == ["L0"]
                and not state.get("publications"), "checkpoint requires startup, eager TP1", "UNSUPPORTED_STATE")


def _plan(ctl, state, key):
    entry = ctl.plans.get(key)
    require(entry and entry.id == key, "unknown plan", "UNKNOWN_PLAN")
    plan = entry.as_dict()
    _supported(plan, state)
    return plan


async def _resolve(ctl, path, state, data, transfer):
    pin = ctl._diffs.get(data["diff_id"])
    require(pin and digest(pin) == data["diff_id"] and pin["instance"] == state["instance"]
            and pin["revision"] == state["revision"], "unknown or stale source reference", "STALE_DIFF")
    if "spec" in pin:
        spec = pin["spec"]
        source = {"spec": spec} if "kind" in spec else {"desired": spec}
        require(spec.get("kind") in ("python", "triton") or
                (set(spec) == {"code"} and type(spec["code"]) is list and len(spec["code"]) == 1
                 and type(spec["code"][0]) is dict and spec["code"][0].get("kind") in ("python", "triton")),
                "unsupported change spec", "UNSUPPORTED")
    else:
        source = {"auto_resolve": True, "worktree": str(ctl.workspace.root)}
    reply = await ctl._dispatch(dict(action="plan", max_level=data.get("max_level", "L2"),
                                     expected_revision=state["revision"], **source), transfer)
    if reply["code"] != "PLANNED":
        return reply
    plan = _plan(ctl, state, reply["plan_id"])
    if "snapshot" in pin:
        require(plan["source"]["snapshot"] == pin["snapshot"], "source changed after diff", "STALE_DIFF")
    layout = await ctl.request(path, state, "v2.layout", {"recapture": plan["runtime"].get("recapture", False)})
    if layout["code"] != "LAYOUT":
        return layout
    return result("resolve", "PLANNED", plan_id=plan["plan_id"], plan=plan, diff_id=data["diff_id"],
                  objects=plan["verification"]["objects"], layout=layout,
                  levels=plan["runtime"]["levels"], actions=plan["runtime"]["actions"])


async def _install(ctl, state, data, transfer):
    plan = _plan(ctl, state, data["plan_id"])
    rid = uuid4().hex
    staged = {k: data[k] for k in ("owner", "plan_id", "baseline_id", "lease_ms") if k in data}
    request = dict(action="apply", plan_id=data["plan_id"], request_id=rid,
                   expected_revision=state["revision"], on_busy="drain", max_level=plan["max_level"])
    ctl._staged = (rid, data["owner"], plan)
    reply = await ctl._dispatch(request, transfer, staged=staged)
    reply.pop("engine", None)
    return reply


def _confirmed(engine, plan, rid):
    if (engine.get("instance") != plan["instance"] or engine.get("request_id") != rid
            or engine.get("epoch") != plan["base_revision"] + 1 or engine.get("code") != "COMMITTED"):
        return False
    if (plan.get("source") or {}).get("scope") == "complete_worktree":
        from .restart_reference import verified
        return verified(engine, plan, "apply")
    from ..verifier.application import confirm
    return (confirm(engine, contract=plan["verification"])
            and engine["verification"]["plan"]["spec"] == plan["spec"]
            and not engine["verification"]["plan"]["undo"])


async def _decision(ctl, path, state, op, data):
    rid = data["tx_id"]
    require(ctl._staged and ctl._staged[0] == rid, "no matching candidate", "STALE_TX")
    _, owner, plan = ctl._staged
    require(data["owner"] == owner, "different candidate owner", "NOT_OWNER")
    if op == "commit":
        _supported(plan, state)
        fingerprint = digest(["commit", rid, plan["plan_id"]])
        intent = dict(request_id=rid, base_revision=state["revision"], code="IN_PROGRESS", plan=plan)
        ctl.records.save(rid, fingerprint, intent)
        ctl.uncertain = rid
    reply = await ctl.request(path, state, "v2." + op, data)
    engine = reply.pop("engine", {})
    if data.get("detail") and engine:
        reply["runtime_evidence"] = {k: v for k, v in engine.items() if k != "trial_buffers"}
    if op == "commit":
        code = reply["code"]
        if code == "COMMITTED":
            if not _confirmed(engine, plan, rid):
                return result(op, "COMMIT_UNKNOWN", isolated=await _isolate(ctl, path, state), tx_id=rid)
            ctl.history.append(dict(revision=engine["epoch"], request_id=rid, outcome=code, change=plan["spec"]))
            reply.update(proof_id=engine["verification"]["proof_id"], decision="commit",
                         evidence_ids=engine["light"].get("evidence_ids", ()))
        elif code == "RESTORED_AFTER_ERROR":
            from ..verifier.application import recovered_decision
            if not recovered_decision(engine, rid, state["instance"], state["revision"], undo=False):
                return result(op, "COMMIT_UNKNOWN", isolated=await _isolate(ctl, path, state), tx_id=rid)
        elif code not in ("EVIDENCE_REQUIRED", "CONSTRAINT_CONFLICT", "STALE_TX", "LEASE_EXPIRED",
                          "INSUFFICIENT_BUDGET", "TX_BUSY", "NOT_OWNER"):
            return result(op, "COMMIT_UNKNOWN", tx_id=rid, isolated=await _isolate(ctl, path, state),
                          reason=reply.get("reason"), decision=reply.get("decision"))
        ctl.records.save(rid, fingerprint, dict(intent, code=code, revision=reply.get("revision", state["revision"]),
                                                evidence=engine))
        if code in ("COMMITTED", "RESTORED_AFTER_ERROR"):
            timing = await release(ctl, path, state, engine)
            reply.update(gate_open=True, **timing)
            if reply.get("integrity"):
                reply["integrity"]["admission_closed_ns"] = timing["admission_closed_ns"]
            if "runtime_evidence" in reply:
                reply["runtime_evidence"].update(timing)
        ctl.uncertain = None
    if reply["code"] in ("COMMITTED", "ABORTED", "LEASE_EXPIRED", "RESTORED_AFTER_ERROR"):
        ctl._staged = None
    return reply


async def _dispatch(ctl, path, state, op, data):
    if op in READ:
        reply = await ctl.request(path, state, "v2." + op, data)
        if op == "status" and ctl.uncertain:
            reply["unconfirmed"] = ctl.uncertain
        return reply
    require(not ctl.uncertain, "unconfirmed operation", "RECOVERY_REQUIRED")
    require(state.get("history_policy") == "single" and not ctl.companion
            and not state["features"].get("kv_transfer") and state["topology"].get("dp", 1) == 1,
            "requires single history and an independent TP service", "UNSUPPORTED")
    require(state["code"] != "RECOVERY_REQUIRED", "service isolated", "QUARANTINED")
    if op in ("commit", "abort"):
        return await _decision(ctl, path, state, op, data)
    if op == "collect" and data.get("tx_id"):
        return await ctl.request(path, state, "v2.collect", data)
    require(state["code"] == "READY", "another transaction is active", "TX_BUSY")
    if op == "diff":
        return await _diff(ctl, state, data)
    if op in ("collect", "baseline", "rollback.preflight"):
        if op == "baseline":
            plan = _plan(ctl, state, data["plan_id"])
            if set(plan["runtime"]["actions"]) & {"check_trial_state", "checkpoint_cpu_mirrors"}:
                require(not data.get("reuse"), "mutable state requires a fresh parent sample", "UNSUPPORTED_STATE")
                # Trial state discovery must use the exact signed recipe. The
                # original resolve grant was single-use and has been closed.
                delivery = Delivery(ctl.workspace)
                try:
                    resolved = await ctl._dispatch(dict(action="plan", plan_id=plan["plan_id"],
                                                        expected_revision=state["revision"],
                                                        max_level=plan["max_level"]), delivery)
                    require(resolved.get("plan_id") == plan["plan_id"], "plan changed", "STALE_PLAN")
                    data = dict(data, checkpoint={"spec": plan["spec"], "runtime": plan["runtime"]})
                    return await ctl.request(path, state, "v2.baseline", data)
                finally:
                    delivery.close()
        return await ctl.request(path, state, "v2." + op, data)
    transfer = Delivery(ctl.workspace)
    try:
        if op == "resolve":
            return await _resolve(ctl, path, state, data, transfer)
        if op == "apply":
            return await _install(ctl, state, data, transfer)
        if op == "rollback.execute":
            from .. import rollback
            preflight = await ctl.request(path, state, "v2.rollback.preflight", {
                "request_id": data["request_id"], "expected_revision": state["revision"]})
            return await rollback.execute(ctl, path, transfer, state, data, preflight)
        raise Invalid("unsupported action", "UNSUPPORTED_PROTOCOL")
    finally:
        if not ctl.uncertain and transfer.path is not None:
            try:
                transfer.close()
            except (OSError, ValueError):
                logging.getLogger(__name__).exception("Local signed transfer retained")


async def handle(ctl, msg):
    op = msg["action"][3:]
    data = {k: v for k, v in msg.items() if k not in ("action", "session", "owner", "inferred_revision")}
    rid = data.get("request_id")
    meta = dict(session=ctl.folder.name, request_id=rid)
    try:
        require(msg.get("session", ctl.folder.name) == ctl.folder.name, "different launch", "STALE_SESSION")
        validate(op, data)
        require("inferred_revision" not in msg or op not in READ and msg["inferred_revision"] is True,
                "invalid revision origin")
        if op in ("apply", "commit", "abort") or op == "collect" and "tx_id" in data:
            token = msg.get("owner")
            require(type(token) is str and 16 <= len(token) <= 256, "missing candidate owner", "NOT_OWNER")
            data["owner"] = digest(token)
        else:
            require("owner" not in msg, "unexpected client capability")
        records = _records(ctl)
        if op == "status" and "receipt_id" in data:
            record = records.get(data["receipt_id"])
            require(record, "no receipt", "UNKNOWN_REQUEST")
            return result(op, "RECEIPT", receipt=record["result"], **meta)
        members = await ctl.discover()
        require(len(members) == 1 and members[0][1].get("instance")
                and members[0][1].get("code") not in ("API_ONLY", "READ_ONLY"),
                "requires one managed API", "UNSUPPORTED" if members else "UNAVAILABLE")
        path, state = members[0]
        meta.update(instance=state["instance"], revision=state["revision"])
        require(data.get("instance", state["instance"]) == state["instance"], "changed instance", "STALE_INSTANCE")
        if op not in READ:
            require("session" in msg and "instance" in data and "expected_revision" in data,
                    "write requires a pinned launch and revision")
            # A retry after a successful commit sees the new revision. Only
            # compare the caller's original inputs for idempotent replay.
            fingerprint = digest([op, {k: v for k, v in data.items()
                                        if k != "expected_revision" or not msg.get("inferred_revision")}])
            prior = records.get(rid)
            if prior:
                require(prior["fingerprint"] == fingerprint, "different request with same id", "REQUEST_CONFLICT")
                return dict(prior["result"], replayed=True)
        require(data.get("expected_revision", state["revision"]) == state["revision"],
                "changed publication", "STALE_REVISION")

        async def invoke():
            try:
                reply = await _dispatch(ctl, path, state, op, data)
                reply = _wrap(op, reply)
                reply.pop("engine", None)
                if reply.get("published") is None and op in ("rollback.execute", "commit") and reply["code"] in (
                        "ROLLED_BACK", "COMMITTED"):
                    reply["published"] = reply["resident"] = reply.get("parent_id")
                for k, v in meta.items():
                    if reply.get(k) is None:
                        reply[k] = v
                return reply
            except (Invalid, Rejected) as exc:
                if ctl.uncertain and op in ("commit", "rollback.execute"):
                    return result(op, "COMMIT_UNKNOWN", tx_id=ctl.uncertain, reason=str(exc),
                                  isolated=await _isolate(ctl, path, state), **meta)
                return result(op, exc.code, reason=str(exc), **meta)
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                    ValueError, KeyError, TypeError, RuntimeError) as exc:
                if ctl.uncertain and op in ("commit", "rollback.execute"):
                    return result(op, "COMMIT_UNKNOWN", tx_id=ctl.uncertain, reason=type(exc).__name__,
                                  isolated=await _isolate(ctl, path, state), **meta)
                return result(op, "UNAVAILABLE", reason=type(exc).__name__, **meta)
        if op in READ:
            return await invoke()
        require(not ctl.lock.locked(), "busy controller", "TX_BUSY")
        async with ctl.lock:
            if ctl.uncertain:
                return result(op, "RECOVERY_REQUIRED", tx_id=ctl.uncertain,
                              isolated=True if state["code"] == "RECOVERY_REQUIRED" else None,
                              reason="earlier decision unconfirmed", **meta)
            records.save(rid, fingerprint, result(op, "IN_PROGRESS", **meta))
            reply = await invoke()
            records.save(rid, fingerprint, reply)
            return reply
    except (Invalid, Rejected) as exc:
        return result(op, exc.code, reason=str(exc), **meta)
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError) as exc:
        return result(op, "RECOVERY_REQUIRED" if ctl.uncertain else "UNAVAILABLE", reason=str(exc)[:250], **meta)

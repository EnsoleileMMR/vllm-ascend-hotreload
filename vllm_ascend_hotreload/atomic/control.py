"""Trusted local client boundary and durable V3 decision coordinator."""
import asyncio
import logging
from time import perf_counter_ns
from uuid import uuid4

from ..managed.definition_plan import Delivery
from ..managed.ipc import private
from ..managed.planner import digest, Rejected
from ..managed.receipts import Records
from . import diagnostics, planning, recovery
from ..verifier.v3 import selection
from .protocol import READ, Invalid, owned, require, result, validate


def _book(ctl):
    if not hasattr(ctl, "atomic"):
        ctl.atomic = planning.Book()
        ctl.atomic.records = Records(private(ctl.folder / "atomic", create=True))
    return ctl.atomic


def _check_decision(state, pending, reply, *, undo):
    d = reply["transaction"]
    start, end = d["before"], d["after"]
    recovered = reply["code"] == "RESTORED_AFTER_ERROR"
    expected = "RESTORED_AFTER_ERROR" if recovered else "ROLLED_BACK" if undo else "COMMITTED"
    rev = state["revision"] + int(not recovered)
    target = pending["prior"] if recovered else pending["target"]
    point = reply["point"]
    if (reply["code"] != expected or d["code"] != expected or reply["release_pending"] is not True
            or reply["released"] is not False or reply["resident"] != target
            or reply["published"] != pending["prior"]
            or reply["gate_open"] is not False or d["instance"] != state["instance"]
            or d["expected_revision"] != state["revision"] or reply["revision"] != rev or d["revision"] != rev
            or d["tx_id"] != pending["tx_id"] or reply["tx_id"] != d["tx_id"]
            or d["plan_id"] != pending["plan_id"] or d["prior_version"] != pending["prior"]
            or d["version"] != target or d["point_digest"] != digest(point)
            or d["decision"] != ("restore" if recovered else "rollback" if undo else "commit")
            or digest(d) != reply["receipt_id"] or reply["cleanup"]["confirmed"] is not True
            or len(start) != state["topology"]["tp"] or len(start) != len(end)):
        raise RuntimeError("inconsistent transaction decision")
    if not recovered and not undo:
        if (point["version"] != target or point["parent_id"] != pending["prior"]
                or point["plan_id"] != pending["plan_id"] or point["revision"] != rev
                or point["recapture"] is not pending["plan"]["runtime"]["recapture"]
                or point["publication_id"] != pending["tx_id"] or point["participants"] != start
                or point["spec"] != pending["plan"]["spec"]
                or digest(point["runtime"]) != digest(pending["plan"]["runtime"])):
            raise RuntimeError("incomplete rollback credential")
    elif not recovered and point is not None:
        raise RuntimeError("reverse did not consume rollback point")
    if undo or recovered:
        integrity = reply["integrity"]
        if (integrity["managed_state_restored"] is not True or integrity["restored"] is not True
                or integrity["cleanup_confirmed"] is not True or integrity["participants"] != end):
            raise RuntimeError("missing restoration acknowledgment")
    for i, (a, b) in enumerate(zip(start, end)):
        if (a["rank"] != i or a["role"] != "worker" or a["stage"] != "clean" or b["stage"] != "clean"
                or any(a[k] != b[k] for k in ("rank", "role", "pid", "storage"))
                or a["binding"] != pending["prior"] or b["binding"] != target
                or b["epoch"] != a["epoch"] + int(not recovered)
                or any(x["graph_ready"] is not True or x["probe_active"] is not False for x in (a, b))):
            raise RuntimeError("invalid participant receipt")
        change = b["generation"] - a["generation"]
        if pending["plan"]["runtime"]["recapture"]:
            if (not recovered and change != 1) or (recovered and change not in (0, 1, 2)):
                raise RuntimeError("invalid graph generation")
        elif change or a["graph"] != b["graph"]:
            raise RuntimeError("unexpected graph mutation")
    scratch = reply.pop("scratch", None)
    required = bool(set(pending["plan"]["runtime"]["actions"]) & {"check_trial_state", "checkpoint_cpu_mirrors"})
    stage = "abort_final" if recovered else "rollback_final" if undo else "candidate_final"
    verified = recovery.proof({"trial_buffers": scratch} if scratch else {}, stage, start)
    if ("data_recovery" in reply or required != bool(verified)
            or d.get("checkpoint_id") != verified.get("data_recovery", {}).get("checkpoint_id")):
        raise RuntimeError("incomplete data recovery evidence")
    reply.update(verified)


async def install(ctl, path, state, data, plan, snapshot, *, restored_id=None):
    key = digest(plan)
    txid = uuid4().hex
    body = dict(plan_id=key, tx_id=txid, spec=plan["spec"], runtime=plan["runtime"],
                expected_revision=state["revision"], owner=data["owner"])
    for k in ("lease_ms", "observe_id"):
        if k in data:
            body[k] = data[k]
    if restored_id is not None:
        # Only the checkpoint library can resolve a name to this immutable ID.
        body["checkpoint_id"] = restored_id
    reply = await ctl.request(path, state, "v3.install", body)
    if reply["code"] == "CANDIDATE_INSTALLED":
        require(reply["tx_id"] == txid and reply["plan_id"] == key and not reply["gate_open"]
                and reply["revision"] == state["revision"], "different installation", "STALE_TX")
        ctl.atomic.pending = dict(plan=plan, snapshot=snapshot, plan_id=key, tx_id=txid,
                                  owner=data["owner"], target=reply["resident"], prior=reply["published"])
    return reply


async def decide(ctl, path, state, op, data):
    book = ctl.atomic
    undo = op == "rollback.execute"
    if undo:
        require(book.current, "no reversible publication", "NO_HISTORY")
        check = await ctl.request(path, state, "v3.rollback.preflight", data)
        if check["code"] != "PREFLIGHT":
            return check
        pending = dict(book.current, tx_id=uuid4().hex, prior=check["published"], target=check["parent_id"])
        data = dict(data, tx_id=pending["tx_id"], point_id=check["point_id"], parent_id=check["parent_id"])
    else:
        pending = book.pending
        require(pending and pending["tx_id"] == data["tx_id"], "unknown candidate", "STALE_TX")
        require(pending["owner"] == data["owner"], "different candidate owner", "NOT_OWNER")
        if data.get("dry_run"):
            return await ctl.request(path, state, "v3.commit", data)
    rid = pending["tx_id"]
    fp = digest([op, rid, pending["plan_id"]])
    entry = dict(request_id=rid, code="IN_PROGRESS", plan=pending["plan"], revision=state["revision"])
    ctl.records.save(rid, fp, entry)
    ctl.uncertain = rid
    reply = await ctl.request(path, state, "v3." + op, data)
    if reply["code"] in ("STALE_TX", "NOT_OWNER", "LEASE_EXPIRED", "INSUFFICIENT_BUDGET",
                         "TX_BUSY", "RECOVERY_BLOCKED", "NO_HISTORY", "STALE_PARENT", "STALE_EVIDENCE",
                         "NOT_APPLICABLE", "STALE_REVISION"):
        ctl.records.save(rid, fp, dict(entry, code=reply["code"]))
        ctl.uncertain = None
        return reply
    _check_decision(state, pending, reply, undo=undo)
    guard = {k: reply[k] for k in ("tx_id", "receipt_id", "revision")}
    entry.update(code=reply["code"], evidence=reply["transaction"], revision=reply["revision"], release_pending=True)
    ctl.records.save(rid, fp, entry)
    if digest(ctl.records.get(rid)) != digest({"fingerprint": fp, "result": entry}):
        raise RuntimeError("decision persistence mismatch")
    ack = await ctl.request(path, state, "v3.release", guard)
    if (ack["code"] != "RELEASED" or ack.get("gate_open") is not True or ack.get("release_pending") is not False
            or any(ack.get(k) != v for k, v in guard.items()) or ack["published"] != reply["transaction"]["version"]
            or ack["resident"] != ack["published"]):
        raise RuntimeError("release unconfirmed")
    entry["release_pending"] = False
    ctl.records.save(rid, fp, entry)
    if reply["code"] == "COMMITTED":
        book.parent, book.current = book.current, pending
        book.undone = None
    elif reply["code"] == "ROLLED_BACK":
        impact = recovery.released(check, book.current, reply)
        reply.update(impact=impact, restored_objects=impact.get("affected_objects", []))
        try:
            reply["workspace"] = planning.rolled_back(book, ack["revision"])
        except (KeyError, AttributeError, TypeError, ValueError):
            # A diagnostic cannot veto a durably released rollback.
            book.undone = None
            reply["workspace"] = dict(action="PRESERVED", checked=False, status="UNKNOWN")
        book.current, book.parent = book.parent, None
    if ack["revision"] != state["revision"]:
        # Handles are revision-specific. A committed change invalidates the
        # whole planning cache, never the stable source or an audit receipt.
        book.diffs.clear()
        book.plans.clear()
    book.pending = None
    ctl.uncertain = None
    point = reply.pop("point") or {}
    reply.update(released=True, rollback=dict(depth=int(bool(point)), parent_id=point.get("parent_id"),
                 point_id=point.get("point_id")), **{k: v for k, v in ack.items() if k != "code"})
    return reply


async def dispatch(ctl, path, state, op, data):
    book = ctl.atomic
    if op in ("status", "last", "recorded", "rollback.status", "rollback.info"):
        return await ctl.request(path, state, "v3." + op, data)
    # An arbitrary Worker script can change live objects without advancing
    # the managed revision. Never reuse V3 plans, references or recovery
    # state across that boundary. Historical reads and disk release are safe.
    if op not in READ and op != "checkpoint.release":
        require(not getattr(ctl, "agent_generation", 0),
                "unmanaged Worker action ran; use a fresh V3 session", "INCOMPATIBLE_HISTORY")
    require(state["code"] != "RECOVERY_REQUIRED", "isolated service", "QUARANTINED")
    require(state["history_policy"] == "single" and not ctl.companion and not ctl.fixtures_only
            and not state["features"].get("kv_transfer") and state["topology"].get("dp", 1) == 1
            and ctl.restart.get("mode") not in ("approved_cold_target", "cold_directory"),
            "requires an independent single-history TP instance", "UNSUPPORTED")
    if op in ("commit", "rollback.execute"):
        return await decide(ctl, path, state, op, data)
    if op.startswith("checkpoint.") or op == "import_reference":
        from .checkpoints import dispatch as manage
        return await manage(ctl, path, state, op, data)
    if op in ("collect", "arm", "abort", "rollback.preflight", "baseline"):
        if data.get("selection") and data.get("objects") and data.get("source") != "base":
            subject = book.pending if "tx_id" in data else book.current
            if op == "arm" and "plan_id" in data:
                data = selection.aliases(data, planning.pinned(book.plans, state, data["plan_id"]))
            elif op == "collect" and subject and (not data.get("tx_id") or (
                    data["tx_id"] == subject["tx_id"] and data.get("owner") == subject["owner"])):
                data = selection.aliases(data, subject["plan"])
        if "plan_id" in data:
            plan = planning.pinned(book.plans, state, data["plan_id"])
            if (op == "arm" and data.get("selection", {}).get("parameters") and not data.get("objects")):
                selection.unique(set((plan.get("source") or {}).get("launches", ())), "Triton")
            if op == "baseline" and set(plan["runtime"]["actions"]) & {"checkpoint_cpu_mirrors", "check_trial_state"}:
                return await guarded_baseline(ctl, path, state, data, plan)
        answer = await ctl.request(path, state, "v3." + op, data)
        if op == "abort" and answer.get("code") == "ABORTED":
            book.pending = None
            if answer.get("integrity"):
                answer["participant_count"] = state["topology"]["tp"]
        if op == "collect" and answer.get("code") == "OBSERVED":
            if data.get("inputs") and book.pending:
                from . import readonly
                readonly.remember(ctl, data, answer)
            if data.get("selection") and not data.get("detail"):
                from ..verifier.v3.views import compact
                answer = compact(answer)
        return answer
    require(state["code"] == "READY", "other operation pending", "TX_BUSY")
    if op == "diff":
        return await planning.diff(ctl, state, data)
    transfer = Delivery(ctl.workspace)
    try:
        if op == "resolve":
            return await planning.resolve(ctl, path, state, data, transfer)
        if op == "apply":
            plan = planning.pinned(book.plans, state, data["plan_id"])
            change = {"snapshot": plan["source"]["snapshot"]} if plan["source"] else {"spec": plan["spec"]}
            cost = {}
            fresh, snap = await planning.prepare(ctl, path, state, change, plan["max_level"], transfer, cost=cost)
            require(fresh == plan, "target changed after planning", "STALE_PLAN")
            answer = await install(ctl, path, state, data, plan, snap)
            if "cost" in answer:
                answer["cost"].update(cost)
            return answer
        raise Invalid("unsupported tool", "UNSUPPORTED_PROTOCOL")
    finally:
        transfer.close()


async def guarded_baseline(ctl, path, state, data, plan):
    require(not data.get("reuse"), "mutable sample", "UNSUPPORTED_STATE")
    transfer = Delivery(ctl.workspace)
    try:
        cost = {}
        fresh, _ = await planning.prepare(ctl, path, state, {"snapshot": plan["source"]["snapshot"]},
                                          plan["max_level"], transfer, cost=cost)
        require(fresh == plan, "target changed after planning", "STALE_PLAN")
        answer = await ctl.request(path, state, "v3.baseline", dict(data, scratch={
            "spec": plan["spec"], "runtime": plan["runtime"]}))
        if "cost" in answer:
            answer["cost"].update(cost)
        return answer
    finally:
        transfer.close()


def _save_reply(book, rid, fp, reply):
    # This is the caller's retry ledger. Its IN_PROGRESS entry has already
    # been fsynced. The separate decision record remains mandatory before
    # release. A late disk error here cannot change either the decision or
    # an isolation result, and must never invite a second write.
    try:
        disk = dict(reply, hints=[], hints_omitted="EPHEMERAL") if reply.get("hints") else reply
        book.records.save(rid, fp, disk)
    except OSError:
        logging.getLogger(__name__).exception("V3 reply could not be persisted for %s", rid)
        return dict(reply, receipt_durable=False, receipt_warning="REPLY_PERSISTENCE_UNCONFIRMED")
    return reply


async def handle(ctl, msg):
    op = msg["action"][3:]
    data = {k: v for k, v in msg.items() if k not in ("action", "owner", "session", "inferred_revision")}
    rid = data.get("request_id")
    meta = dict(session=ctl.folder.name, request_id=rid)
    book = _book(ctl)
    path, state = None, None
    acquired = False
    try:
        require(msg.get("session", ctl.folder.name) == ctl.folder.name, "different session", "STALE_SESSION")
        validate(op, data)
        if owned(op, data):
            token = msg.get("owner")
            require(type(token) is str and 16 <= len(token) <= 256, "missing owner", "NOT_OWNER")
            data["owner"] = digest(token)
        else:
            require("owner" not in msg, "unexpected owner")
        if op == "receipt":
            from . import readonly
            return dict(readonly.receipt(ctl, data), session=ctl.folder.name)
        if op == "status" and "receipt_id" in data:
            item = book.records.get(data["receipt_id"])
            require(item, "unknown request", "UNKNOWN_REQUEST")
            return result(op, "RECEIPT", receipt=item["result"], **meta)
        members = await ctl.discover()
        require(len(members) == 1 and members[0][1].get("instance")
                and members[0][1].get("code") not in ("API_ONLY", "READ_ONLY"),
                "requires one managed API", "UNSUPPORTED" if members else "UNAVAILABLE")
        path, state = members[0]
        meta.update(instance=state["instance"], revision=state["revision"])
        require(data.get("instance", state["instance"]) == state["instance"], "stale instance", "STALE_INSTANCE")
        if op not in READ:
            require("session" in msg and "instance" in data and "expected_revision" in data,
                    "write requires a pinned session")
            fp = digest([op, {k: v for k, v in data.items()
                              if k != "expected_revision" or msg.get("inferred_revision") is not True}])
            old = book.records.get(rid)
            if old:
                require(old["fingerprint"] == fp, "different request with this ID", "REQUEST_CONFLICT")
                return dict(old["result"], replayed=True)
        require(data.get("expected_revision", state["revision"]) == state["revision"],
                "publication changed", "STALE_REVISION")

        async def invoke():
            try:
                start = perf_counter_ns()
                answer = await dispatch(ctl, path, state, op, data)
                if "cost" in answer and op in ("diff", "resolve", "apply", "commit", "abort",
                                                "rollback.execute", "checkpoint.restore"):
                    cost = answer["cost"]
                    cost["management_ns"] = perf_counter_ns() - start
                    if "admission_closed_ns" in answer:
                        cost["admission_closed_ns"] = answer["admission_closed_ns"]
                code = answer.pop("code")
                for key in ("action", "schema"):
                    answer.pop(key, None)
                for key, value in meta.items():
                    if answer.get(key) is None:
                        answer[key] = value
                return result(op, code, **answer)
            except (Invalid, Rejected) as exc:
                if ctl.uncertain:
                    raise
                return result(op, exc.code, reason=str(exc)[:300], **diagnostics.details(exc), **meta)

        if op in READ:
            return await invoke()
        require(not ctl.lock.locked(), "controller busy", "TX_BUSY")
        require(not ctl.uncertain, "unconfirmed operation", "RECOVERY_REQUIRED")
        async with ctl.lock:
            acquired = True
            book.records.save(rid, fp, result(op, "IN_PROGRESS", **meta))
            reply = await invoke()
            return _save_reply(book, rid, fp, reply)
    except (Exception, asyncio.CancelledError) as exc:
        if acquired and ctl.uncertain and op in ("commit", "rollback.execute", "checkpoint.restore"):
            fenced = None
            try:
                fenced = (await ctl.request(path, state, "v3.isolate", {})).get("code") == "QUARANTINED"
            except Exception:
                pass
            reply = result(op, "COMMIT_UNKNOWN", tx_id=ctl.uncertain, isolated=fenced,
                           gate_open=False if fenced else None, reason=type(exc).__name__, **meta)
            return _save_reply(book, rid, fp, reply)
        if not isinstance(exc, (Invalid, Rejected)):
            logging.getLogger(__name__).exception("V3 operation %s", op)
        return result(op, getattr(exc, "code", "UNAVAILABLE"), reason=str(exc)[:300], **diagnostics.details(exc), **meta)

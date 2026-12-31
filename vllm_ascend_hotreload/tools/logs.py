"""Local, read-only adapters for V3 history. No RPC, new probes, secondary index or retry."""
import asyncio
import os
import re
import stat
import time

from ..contracts.directory import private
from ..contracts.messages import Invalid, require
from ..contracts.projection import pick
from ..contracts.wire import MAX_OUT, decode, digest, valid_id
from ..managed.ipc import directory
from ..managed.receipts import Records

SESSION = re.compile(r"s-[a-z0-9_]{1,64}")
RECOVERY = ("abort", "rollback.execute", "checkpoint.restore", "expiry")
VERSION = ("apply", "commit")
OBSERVE = ("collect", "baseline")


def session_folder(target, session):
    root = directory(target)
    if session is None:
        choices = [p.name for p in root.iterdir() if SESSION.fullmatch(p.name) and not p.is_symlink() and p.is_dir()]
        require(len(choices) == 1, "supply the original --session", "AMBIGUOUS_SESSION" if choices else "NO_SESSION")
        session = choices[0]
    require(isinstance(session, str) and SESSION.fullmatch(session), "invalid session")
    return private(root / session)


def _load(folder, request_id, *, name="atomic"):
    require(valid_id(request_id) and request_id not in (".", ".."), "invalid request ID")
    try:
        root = private(folder / name) if name else folder
        records = Records(root, create=False)
        entry = records.get(request_id)
        if not entry:
            return None
        row = entry["result"]
        if name == "atomic":
            require(row.get("schema") == "hr.agent/3" and row.get("session") == folder.name,
                    "receipt from a different session or protocol", "INVALID_RECEIPT")
        elif name == "expired":
            require(digest(row) == entry["fingerprint"], "invalid expiry receipt", "INVALID_RECEIPT")
        # Receipt time only. It is not an NPU event timestamp or a request duration.
        if name:
            row["receipt_mtime_ns"] = records._path(request_id).stat(follow_symlinks=False).st_mtime_ns
        return row
    except FileNotFoundError:
        return None


def _last(folder, actions, following=None):
    # Only an explicit --last needs enumeration. The usual ID lookup is one file.
    stores = [private(private(folder / "atomic") / "transactions")]
    if actions == RECOVERY:
        try:
            stores.append(private(private(folder / "expired") / "transactions"))
        except FileNotFoundError:
            pass
    files = ((p.stat().st_mtime_ns, p) for store in stores for p in store.glob("*.json") if not p.is_symlink())
    expired = None
    for _, path in sorted(files, reverse=True):
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_size <= MAX_OUT,
                    "invalid receipt", "INVALID_RECEIPT")
            candidate = decode(f.read(MAX_OUT + 1))["result"]
        if (following is not None and path.parent == stores[0] and candidate.get("action") == "collect"
                and candidate.get("code") == "OBSERVED" and len(following) < 9):
            ref = candidate.get("reference") or {}
            if ref.get("kind") == "restored_parent" and ref.get("receipt_id"):
                following.append((ref["receipt_id"], candidate["request_id"]))
        if path.parent != stores[0]:
            # Expiry's internal tx_id is not the client's apply request ID.
            if expired is None:
                expired = candidate["tx_id"]
                require(path.name == digest(expired) + ".json", "wrong expiry name", "INVALID_RECEIPT")
            continue
        if expired is not None:
            if candidate.get("action") != "apply" or candidate.get("tx_id") != expired:
                continue
        elif candidate.get("action") not in actions and not (
                actions == RECOVERY and candidate.get("code") == "RESTORED_AFTER_ERROR"):
            continue
        rid = candidate["request_id"]
        require(path.name == digest(rid) + ".json", "receipt name mismatch", "INVALID_RECEIPT")
        return rid
    raise Invalid("no matching operation", "NO_LOG")


def _participants(rows, version, tp, stage):
    return (bool(version) and type(tp) is int and tp > 0 and len(rows) == tp
            and all(r.get("rank") == i and r.get("role") == "worker" and r.get("stage") == stage
                    and r.get("binding") == version and r.get("graph_ready") is True
                    and r.get("probe_active") is False and r.get("storage") and r.get("graph") and r.get("pid")
                    for i, r in enumerate(rows)))


def _operation(folder, row):
    """A successful API call alone is never proof of a released publication."""
    tx = row.get("transaction") or {}
    integrity = row.get("integrity") or {}
    installed = row["code"] == "CANDIDATE_INSTALLED"
    ranks = row.get("participants") or tx.get("after") or integrity.get("participants", [])
    version = row.get("resident")
    out = pick(row, "request_id", "action", "tx_id", "code", "instance", "revision", "plan_id", "published",
               "resident", "gate_open", "isolated", "released", "admission_closed_ns", "rollback",
               "receipt_mtime_ns", "reason", "progress", "errors", "release_pending")
    out["state"] = "UNCONFIRMED"
    out["ranks"] = [pick(r, "rank", "binding", "epoch", "generation", "stage", "graph_ready", "probe_active")
                    for r in ranks]
    out["cleanup_confirmed"] = (row.get("cleanup") or {}).get("confirmed")
    out["verification"] = pick(row.get("verification") or {}, "state", "inference_requests", "evidence_ids")
    if row["code"] in {"COMMIT_UNKNOWN", "QUARANTINED", "IN_PROGRESS", "RECOVERY_REQUIRED"} or row.get("isolated"):
        return out
    if installed:
        if (row.get("gate_open") is False and row.get("tx_id") and row.get("plan_id")
                and out["cleanup_confirmed"] is True and row.get("state") == "CANDIDATE"
                and _participants(ranks, version, (row.get("resource_budget") or {}).get("workers"), "built")):
            out["state"] = "INSTALLED"
        return out
    if not (version and row.get("published") == version and row.get("gate_open") is True
            and out["cleanup_confirmed"] is True):
        return out
    if not tx:
        if (row.get("integrity") and row["code"] in ("ABORTED", "LEASE_EXPIRED", "RESTORED_AFTER_ERROR")
                and _participants(ranks, version, row.get("participant_count", len(ranks)), "clean")):
            out["state"] = "RECOVERY_RECEIPT"
        return out

    decision = _load(folder, row["tx_id"], name="") or {}
    plan = decision.get("plan") or {}
    tp = (plan.get("topology") or {}).get("tp")
    before = tx.get("before", [])
    out.update(before=tx.get("prior_version"), plan_id=tx.get("plan_id"), receipt_id=row.get("receipt_id"))
    out["change"] = pick(plan.get("source") or {}, "base_commit", "snapshot", "parameters")
    out["change"]["objects"] = (plan.get("spec") or {}).get("targets", [])
    code = "COMMITTED" if row["code"] == "CHECKPOINT_RESTORED" else row["code"]
    expected = {"COMMITTED": "commit", "ROLLED_BACK": "rollback", "RESTORED_AFTER_ERROR": "restore"}
    checks = {
        "decision": (decision.get("evidence") == tx and decision.get("code") == code == tx.get("code")
                     and code in expected and tx.get("decision") == expected[code]
                     and decision.get("release_pending") is False and row.get("receipt_id") == digest(tx)),
        "identity": (all(row.get(k) == tx.get(k) for k in ("instance", "revision", "tx_id"))
                     and tx.get("version") == version and tx.get("plan_id") == digest(plan)),
        "release": (row.get("released") is True and row.get("release_pending") is False
                    and decision.get("revision") == tx.get("revision")),
        "participants": (_participants(ranks, version, tp, "clean")
                         and _participants(before, tx.get("prior_version"), tp, "clean")
                         and ranks == integrity.get("participants", ranks)
                         and all((a["pid"], a["storage"]) == (b["pid"], b["storage"]) for a, b in zip(before, ranks))),
    }
    out["missing"] = [k for k, ok in checks.items() if not ok]
    if not out["missing"]:
        out["state"] = "RELEASED"
    return out


def _link(operation, observed):
    require(observed.get("action") == "collect" and observed["code"] == "OBSERVED"
            and operation.get("instance") == observed.get("instance") and observed.get("evidence_id")
            and operation.get("resident") == observed.get("tested") and observed.get("tested"),
            "observation does not identify the same operation subject", "EVIDENCE_MISMATCH")
    if observed.get("tx_id"):
        plan_id = (operation.get("transaction") or operation).get("plan_id")
        require(operation["code"] in ("CANDIDATE_INSTALLED", "COMMITTED")
                and operation.get("tx_id") == observed["tx_id"]
                and plan_id and plan_id == observed.get("plan_id")
                and (operation["code"] != "COMMITTED" or observed["evidence_id"] in
                     (operation.get("verification") or {}).get("evidence_ids", [])),
                "different candidate or unlinked observation", "EVIDENCE_MISMATCH")
        return "CANDIDATE"
    ref = observed.get("reference") or {}
    restored = operation["code"] == "ROLLED_BACK" and ref.get("kind") == "restored_parent"
    require(operation.get("revision") == observed.get("revision") and operation.get("gate_open") is True
            and observed.get("published") == operation.get("published")
            and (restored or observed["receipt_mtime_ns"] >= operation["receipt_mtime_ns"]),
            "different published revision", "EVIDENCE_MISMATCH")
    return "SAME_REVISION"


def project(folder, kind, request_id, verify_id=None, *, detail=False):
    following = []
    if request_id is None:
        require(verify_id is None, "supply request_id when linking an observation")
        request_id = _last(folder, OBSERVE if kind == "verifier" else RECOVERY,
                           following if kind == "rollback" else None)
    row = _load(folder, request_id)
    require(row, "unknown V3 request", "UNKNOWN_REQUEST")
    action = row.get("action")
    if kind is None:  # Optimization Log reuses this read, without a second request lookup.
        kind = "rollback" if action in RECOVERY or row["code"] == "RESTORED_AFTER_ERROR" else "verifier"
    result = dict(schema="hr.log/1", kind=kind, code="LOG", session=folder.name, request_id=request_id,
                  live_now="NOT_QUERIED", source="RECEIPT")
    if action in OBSERVE and kind == "verifier":
        from ..verifier.v3.log import observation
        require(verify_id is None, "supply verify_id only with an operation")
        return dict(result, verification=observation(row, detail=detail))
    if kind == "rollback" and row["code"] == "CANDIDATE_INSTALLED":
        ended = _load(folder, row["tx_id"], name="expired")
        require(ended, "no automatic recovery receipt for this apply", "NO_TERMINAL_RECEIPT")
        require(ended.get("action") == "expiry" and ended.get("instance") == row["instance"]
                and ended.get("tx_id") == row["tx_id"] and ended.get("plan_id") == row["plan_id"],
                "wrong expiry subject", "INVALID_RECEIPT")
        result.update(source="LEASE_TERMINAL", candidate_request_id=request_id)
        row, action = ended, "expiry"
    allowed = action in RECOVERY or row["code"] == "RESTORED_AFTER_ERROR"
    require(allowed if kind == "rollback" else action in VERSION, "wrong log kind", "WRONG_OPERATION")
    operation = _operation(folder, row)
    result["operation"] = operation
    if detail:
        operation["evidence"] = pick(row, "transaction", "integrity", "participants", "cleanup", "timings_ns",
                                     "verification", "impact", "missing", "cost", "receipt_id", "participant_count",
                                     "data_recovery")
    if kind == "rollback":
        from ..rollback.log import linked, replay_summary, restoration
        result["rollback"] = restoration(row, operation["state"] in ("RELEASED", "RECOVERY_RECEIPT"))
        if following and row.get("receipt_id") and result["rollback"]["restoration"] == "CONFIRMED":
            # Reuse the existing --last enumeration. No look-ahead on an ID lookup.
            verify_id = [rid for key, rid in reversed(following[:8]) if key == row["receipt_id"]] or None
            if len(following) > 8:
                result["following_truncated"] = True
    if verify_id is not None:
        from ..verifier.v3.log import observation
        ids = verify_id if isinstance(verify_id, (list, tuple)) else [verify_id]
        require(1 <= len(ids) <= 8 and all(valid_id(i) for i in ids) and len(set(ids)) == len(ids)
                and (kind == "rollback" or len(ids) == 1), "select up to eight distinct rollback observations")
        evidence = []
        for rid in ids:
            observed = _load(folder, rid)
            require(observed, "unknown collect request", "UNKNOWN_REQUEST")
            result["link"] = _link(row, observed)
            if kind == "rollback" and row["code"] == "ROLLED_BACK":
                linked(row, observed)
            evidence.append(observation(observed, detail=detail))
        result["verification"] = evidence[-1]
        if kind == "rollback":
            result["association"] = "RESTORED_PARENT" if following else "EXPLICIT"
            result["rollback"]["recheck"] = "LINKED"
            if len(evidence) > 1:
                result["verifications"] = evidence
            if result["rollback"]["restoration"] == "CONFIRMED":
                result["rollback"]["graph_replay"] = replay_summary(evidence)
    return result


async def local(target, session, fn, *args, compact=False, detail=False, **kwargs):
    start = time.perf_counter_ns()

    def run():
        require(type(compact) is type(detail) is bool and not (compact and detail),
                "select compact or detail, not both")
        result = fn(session_folder(target, session), *args, detail=detail, **kwargs)
        if compact:
            from .log_views import compact as summarize
            return summarize(result)
        if detail and result.get("code") in ("LOG", "LOG_RECORDED"):
            result["view"] = "detail"
        return result

    try:
        result = await asyncio.to_thread(run)
    except Invalid as exc:
        result = dict(code=exc.code, reason=str(exc))
    except FileNotFoundError:
        result = dict(code="NO_LOG", reason="no private session or record")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        result = dict(code="LOG_UNAVAILABLE", reason=type(exc).__name__)
    return dict(result, target=target, elapsed_ns=time.perf_counter_ns()-start)

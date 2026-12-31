"""Versioned, bounded management messages. No model or accelerator imports."""
from ..managed.receipts import valid_id
from ..managed.ipc import encode, MAX_IN

SCHEMA = "hr.agent/2"
CHECKS = ("binding", "execution", "kernel", "graph", "ranks", "output", "resources")
DYNAMIC = frozenset({"execution", "kernel", "graph", "output"})
READ = frozenset({"last", "recorded", "status", "rollback.status", "rollback.info"})
OPS = {
    "diff": {"spec"},
    "resolve": {"diff_id", "max_level"},
    "apply": {"plan_id", "baseline_id", "lease_ms"},
    "abort": {"tx_id"},
    "commit": {"tx_id"},
    "status": {"tx_id", "receipt_id"},
    "collect": {"tx_id", "checks", "inputs", "baseline_id", "objects", "descriptors"},
    "baseline": {"plan_id", "inputs", "reuse"},
    "recorded": {"checks", "evidence_id", "objects", "descriptors"},
    "last": set(),
    "rollback.status": set(), "rollback.info": set(), "rollback.preflight": set(),
    "rollback.execute": {"parent_id"},
}
REQUIRED = {
    "resolve": {"diff_id"}, "apply": {"plan_id"}, "abort": {"tx_id"}, "commit": {"tx_id"},
    "baseline": {"plan_id", "inputs"}, "recorded": {"evidence_id"},
}
SUCCEEDED = {
    "OBSERVED", "LAST_REPORT", "NO_REPORT", "RECORDED", "BASELINE_RECORDED", "BASELINE_REUSED",
    "NO_CHANGE", "DIFF_READY",
    "PLANNED", "CANDIDATE_INSTALLED", "COMMITTED", "ABORTED", "ROLLED_BACK", "RECOVERY_STATUS",
    "RECOVERY_INFO", "PREFLIGHT", "STATUS", "RECEIPT",
}
UNSAFE = {"QUARANTINED", "RECOVERY_REQUIRED", "COMMIT_UNKNOWN", "CLEANUP_UNCONFIRMED", "UNAVAILABLE"}


class Invalid(ValueError):
    def __init__(self, reason, code="INVALID_INPUT"):
        self.code = code
        super().__init__(reason)


def require(test, reason, code="INVALID_INPUT"):
    if not test:
        raise Invalid(reason, code)


def validate(op, data, *, envelope=True):
    require(isinstance(op, str) and op in OPS and type(data) is dict, "unknown action", "UNSUPPORTED_PROTOCOL")
    allowed = OPS[op] | {"detail"}
    if envelope:
        allowed |= {"expected_revision", "instance"}
        if op not in READ:
            require(valid_id(data.get("request_id")), "invalid request_id")
            allowed.add("request_id")
    require(not data.keys() - allowed, "unexpected fields")
    require(REQUIRED.get(op, set()) <= data.keys(), "missing required field")
    require(type(data.get("detail", False)) is bool, "detail must be a boolean")
    require(type(data.get("reuse", False)) is bool, "reuse must be a boolean")
    if "expected_revision" in data:
        require(type(data["expected_revision"]) is int and data["expected_revision"] >= 0, "invalid revision")
    for k in data:
        if k.endswith("_id") or k == "instance":
            require(valid_id(data[k]), "invalid " + k)
    if "spec" in data:
        require(type(data["spec"]) is dict and data["spec"], "invalid spec")
    if "max_level" in data:
        require(data["max_level"] in ("L0", "L1", "L2"), "only L0, L1 and linked L2 are supported")
    if "lease_ms" in data:
        require(type(data["lease_ms"]) is int and 100 <= data["lease_ms"] <= 10000, "invalid idle lease")
    if op == "status":
        require(not ("receipt_id" in data and "tx_id" in data), "ambiguous status")
    if op in ("collect", "recorded"):
        require(data.get("checks"), "select one or more checks", "CHECKS_REQUIRED")
        for key in ("checks", "objects", "descriptors"):
            if key in data:
                items = data[key]
                require(type(items) is list and 0 < len(items) <= 512
                        and all(type(i) is str and 0 < len(i) <= 1024 for i in items)
                        and len(set(items)) == len(items), "invalid " + key)
        checks = set(data["checks"])
        require(checks <= set(CHECKS), "unsupported check")
        require("descriptors" not in data or "graph" in checks, "descriptors require graph")
        require("objects" not in data or checks & {"binding", "execution", "kernel", "graph"},
                "object selection needs an object check")
        if op == "collect":
            require(bool(checks & DYNAMIC) == ("inputs" in data), "dynamic checks require explicit input only")
            require("baseline_id" not in data or "output" in checks, "baseline_id requires output")
    if "inputs" in data:
        validate_inputs(data["inputs"])


def validate_inputs(value):
    require(type(value) is dict and value.keys() == {"schema", "waves", "sampling"}
            and value["schema"] == "hr.input/1" and len(encode(value)) <= MAX_IN - 2048,
            "invalid or oversized request set")
    p = value["sampling"]
    require(type(p) is dict and p.keys() == {"temperature", "seed", "ignore_eos"}
            and type(p["temperature"]) in (int, float) and p["temperature"] == 0
            and type(p["seed"]) is int and 0 <= p["seed"] < 2**31 and p["ignore_eos"] is True,
            "expected deterministic sampling and an integer seed")
    waves = value["waves"]
    require(type(waves) is list and 1 <= len(waves) <= 64, "invalid wave count")
    for w in waves:
        require(type(w) is dict and {"prompts", "count"} <= w.keys() <= {"prompts", "count", "scores"}
                and w.get("scores", False) is False and type(w["count"]) is int and 1 <= w["count"] <= 3
                and type(w["prompts"]) is list and w["prompts"]
                and all(type(row) is list and row and all(type(i) is int and i >= 0 for i in row)
                        for row in w["prompts"]), "invalid LIGHT batch")


def result(op, code, **values):
    doc = dict(schema=SCHEMA, action=op, code=code, session=None, instance=None, request_id=None,
               tx_id=None, plan_id=None, revision=None, published=None, resident=None, tested=None,
               objects=[], observations=[], missing=[], errors=[], cleanup=None, complete=code in SUCCEEDED)
    doc.update(values)
    if code not in SUCCEEDED and not doc["errors"]:
        doc["errors"] = [dict(stage=op, code=code, reason=doc.get("reason", code))]
    return doc


def exit_code(row):
    code = row["code"]
    if code in SUCCEEDED:
        return 0
    if code in {"INVALID_INPUT", "INVALID_ARGUMENTS", "CHECKS_REQUIRED", "UNSUPPORTED_PROTOCOL"}:
        return 2
    if code in UNSAFE or row.get("isolated"):
        return 5
    if code in {"RESTORED_AFTER_ERROR", "EXECUTION_ERROR", "REPORT_UNREADABLE"}:
        return 4
    return 3

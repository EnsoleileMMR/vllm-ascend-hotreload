"""One optional, explicitly requested experiment record. No benchmark runner or policy."""
import math
import os
import re
import stat
import time
from uuid import uuid4

from ..contracts.messages import require
from ..contracts.projection import pick
from ..contracts.wire import decode, digest, encode, valid_id

LIMIT = 64 * 1024
CASE_KEYS = {
    "name", "tool", "tool_version", "model", "tokenizer", "image", "devices", "tp", "mode", "environment",
    "input_tokens", "output_tokens", "concurrency", "requests", "warmup", "seed", "temperature", "ignore_eos",
    "dataset", "input_digest", "recipe", "rounds", "aggregation", "instrumented", "workload", "sampling",
}
# References, not files to open, commands to run or model inputs to replay.
SOURCE_KEYS = {"ref", "sha256", "version", "instance", "case_digest", "failures", "samples", "run_id"}


def _metadata(value, keys):
    require(type(value) is dict and value.keys() <= keys and all(
        type(v) in (int, bool) or type(v) is float and math.isfinite(v)
        or type(v) is str and 0 < len(v) <= 512 for v in value.values()), "invalid case or source fields")
    return value


def _metrics(values):
    require(type(values) is dict and 0 < len(values) <= 32 and all(
        valid_id(k) and type(v) in (int, float) and math.isfinite(v)
        for k, v in values.items()), "use finite numbers and the same names/units on both sides")
    return values


def _line(folder, row):
    import fcntl
    buf = encode(dict(row, checksum=digest(row)))
    require(len(buf) <= LIMIT, "optimization log exceeds 64 KiB")
    path = folder / "optimization.jsonl"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "a+b", buffering=0) as stream:
        _check_file(fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        end = stream.seek(0, os.SEEK_END)
        require(not end or os.pread(fd, 1, end-1) == b"\n", "incomplete previous log", "INCOMPLETE_LOG")
        if stream.write(buf) != len(buf):
            raise OSError("short log write")
        os.fsync(fd)
        if not end:
            d = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(d)
            finally:
                os.close(d)


def _check_file(fd):
    s = os.fstat(fd)
    require(stat.S_ISREG(s.st_mode) and s.st_uid == os.geteuid() and s.st_nlink == 1 and not s.st_mode & 0o077,
            "private optimization log required", "UNSAFE_LOG")


def _read(folder, log_id):
    import fcntl
    require(log_id is None or valid_id(log_id), "invalid log ID")
    fd = os.open(folder / "optimization.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        _check_file(fd)
        fcntl.flock(fd, fcntl.LOCK_SH)
        end = stream.seek(0, os.SEEK_END)
        fcntl.flock(fd, fcntl.LOCK_UN)
        if not log_id:
            # Bounded last-record lookup. Older IDs are an explicit offline scan.
            tail = os.pread(fd, min(end, LIMIT), max(0, end-LIMIT))
            pos = tail.rfind(b"\n", 0, -1)
            stream.seek(end-len(tail)+pos+1)
        else:
            stream.seek(0)
        while stream.tell() < end:
            buf = stream.readline(LIMIT+1)
            require(len(buf) <= LIMIT and buf.endswith(b"\n"), "incomplete log line", "INCOMPLETE_LOG")
            row = decode(buf)
            require(row.pop("checksum", None) == digest(row) and row["session"] == folder.name,
                    "log checksum or session mismatch", "INVALID_LOG")
            if log_id is None or row["log_id"] == log_id:
                return dict(row, code="LOG")
    return dict(code="NO_LOG")


def _record(folder, *, operation_id, case, trial, baseline=None, verify_id=None,
            change=None, decision=None, note=None, baseline_source=None, trial_source=None):
    from .logs import project
    require(valid_id(operation_id), "operation_id must be an existing V3 request ID")
    facts = project(folder, None, operation_id, verify_id)
    require("operation" in facts, "link an apply, commit, abort, rollback or restore request")
    require(type(case) is dict and type(case.get("tool")) is str and case["tool"].strip()
            and any(type(case.get(k)) is str and case[k].strip()
                    for k in ("name", "workload", "recipe", "dataset", "input_digest")),
            "supply a test tool and an identifiable workload")
    _metadata(case, CASE_KEYS)
    for k in ("input_tokens", "output_tokens", "requests", "concurrency", "tp", "warmup", "rounds"):
        if k in case:
            require(type(case[k]) is int and case[k] >= (0 if k == "warmup" else 1), "invalid " + k)
    case_id = digest(case)
    metrics = {"trial": _metrics(trial)}
    refs = {}
    for label, item in (("baseline", baseline_source), ("trial", trial_source)):
        if item is None:
            continue
        _metadata(item, SOURCE_KEYS)
        require(item.get("case_digest", case_id) == case_id, "different test cases", "CASE_MISMATCH")
        if "sha256" in item:
            require(isinstance(item["sha256"], str) and re.fullmatch("[a-f0-9]{64}", item["sha256"]),
                    "invalid artifact digest")
        refs[label] = item
    require(baseline is not None or baseline_source is None, "a baseline source needs measurements")
    op = facts["operation"]
    if trial_source:
        require(all(trial_source[k] == op.get(field) for k, field in (("instance", "instance"), ("version", "resident"))
                    if k in trial_source), "trial version differs from receipt", "EVIDENCE_MISMATCH")
    if baseline is not None:
        metrics["baseline"] = _metrics(baseline)
        require(baseline.keys() == trial.keys(), "metric names or units differ", "METRIC_MISMATCH")
        metrics["delta_pct"] = {k: (trial[k]-v)*100/abs(v) if v else None for k, v in baseline.items()}
        require(all(x is None or math.isfinite(x) for x in metrics["delta_pct"].values()),
                "percentage change is outside the supported range")
    for s in (change, decision, note):
        require(s is None or type(s) is str and len(s) <= 512, "use short text fields")
    entry = dict(schema="hr.log/1", kind="optimization", session=folder.name, log_id=uuid4().hex,
                 time_ns=time.time_ns(), case=case, case_id=case_id, metrics=metrics, artifacts=refs,
                 measurement_source="CALLER_SUPPLIED", decision=decision, change=change, note=note,
                 operation=pick(op, "action", "request_id", "instance", "tx_id", "code", "state", "before",
                                "revision", "resident", "published", "plan_id", "receipt_id", "admission_closed_ns"),
                 verification=pick(facts.get("verification") or {}, "request_id", "evidence_id", "tested",
                                   "input_digest", "scope", "instrumented"),
                 verification_link=facts.get("link", "NOT_ATTACHED"))
    if "rollback" in facts:
        entry["restoration"] = facts["rollback"]["restoration"]
    _line(folder, entry)
    return dict(entry, code="LOG_RECORDED")


class OptimizationLog:
    """Append one Agent-supplied case and measurements, or read a saved line offline."""
    def __init__(self, target, *, session=None):
        self.target, self.session = target, session

    async def record(self, **fields):
        from .logs import local
        return await local(self.target, self.session, _record, **fields)

    async def read(self, log_id=None):
        from .logs import local
        return await local(self.target, self.session, _read, log_id)

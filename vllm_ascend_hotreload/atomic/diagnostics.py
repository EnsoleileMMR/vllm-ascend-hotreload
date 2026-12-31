"""Bounded, non-executable V3 diagnostics for rejected requests."""
import re

from ..managed.ipc import MAX_IN, encode
from vllm_ascend_hotreload.tools.protocol import Invalid

INPUT_LIMIT = MAX_IN - 2048


class InputBudget(Invalid):
    def __init__(self, size, ranges, oversized):
        self.budget = dict(reason="INPUT_BYTE_LIMIT", encoded_bytes=size, max_bytes=INPUT_LIMIT,
                           wave_ranges=ranges, oversized_waves=oversized)
        super().__init__(f"input is {size} bytes, limit {INPUT_LIMIT} bytes (INPUT_BYTE_LIMIT)")


def check_bytes(value):
    """Half-open zero-based wave ranges, never a change to concurrency or dispatch."""
    size = len(encode(value))
    if size <= INPUT_LIMIT:
        return
    overhead = len(encode(dict(value, waves=[])))
    start, used, ranges, oversized = 0, overhead, [], []
    for index, wave in enumerate(value["waves"]):
        length = len(encode(wave)) - 1  # no trailing newline within an array
        if used + length + int(start < index) > INPUT_LIMIT:
            if start < index:
                ranges.append([start, index])
            start, used = index, overhead
        if overhead + length > INPUT_LIMIT:
            oversized.append(index)
            start = index + 1
        else:
            used += length + int(start < index)
    if start < len(value["waves"]):
        ranges.append([start, len(value["waves"])])
    raise InputBudget(size, ranges, oversized)


def _symbol(value):
    return isinstance(value, str) and len(value) <= 256 and all(p.isidentifier() for p in value.split("."))


def _path(path):
    return (isinstance(path, str) and len(path) <= 384
            and all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) for p in path.split("/")))


def details(exc):
    if isinstance(exc, InputBudget):
        return dict(budget=exc.budget)
    if getattr(exc, "code", None) != "COLD_START_REQUIRED":
        return {}
    report = getattr(exc, "report", {}) or {}
    raw = report.get("blockers", [])
    if not raw:
        return {}
    blockers = []
    for item in raw[:8]:
        code = item.get("code")
        row = dict(code=code if isinstance(code, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,95}", code)
                   else "UNRESOLVED_DEPENDENCY")
        if _path(item.get("path")):
            row["path"] = item["path"]
        for key in ("module", "symbol"):
            if _symbol(item.get(key)):
                row[key] = item[key]
        symbols = [s for s in item.get("symbols", ()) if _symbol(s)]
        if symbols:
            row["symbols"] = symbols[:8]
        blockers.append(row)
    # File scope is distinct from a blocker that names an exact declaration.
    paths = [v["path"] for v in report.get("files", ()) if _path(v.get("path"))]
    return dict(blockers=blockers, blocker_count=len(raw), blockers_truncated=len(raw) > 8,
                changed_paths=paths[:8], changed_path_count=len(paths))


def add_compilation(cost, rows, tx_id, through):
    """An optional listener cannot decide a write or abort a recovery."""
    try:
        view = compilation(rows, tx_id, through)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        view = dict(result="NOT_RECORDED", reason="INVALID_LISTENER_DATA", ns=None)
    cost.update(triton_compile_ns=view["ns"], triton_compilation=view)


def compilation(rows, tx_id, through):
    """Parallel ranks overlap. Only a recorded cache miss has a compilation time."""
    spans = []
    for i, r in enumerate(rows):
        s = r.get("local_spans", {}).get("atomic_compiler")
        item = dict(rank=i, result="NOT_RECORDED", compile_ns=None)
        if not s:
            item["reason"] = "NO_LISTENER_DATA"
        elif (s.get("tx") != tx_id or r.get("rank", i) != i or s.get("available") is not True
              or any(type(s.get(k)) is not int or s[k] < 0 for k in ("hits", "misses", "miss_ns", "hit_ns"))):
            item["reason"] = "LISTENER_UNAVAILABLE_OR_INCOMPLETE"
        else:
            item.update(hits=s["hits"], misses=s["misses"], hit_ns=s["hit_ns"])
            if s["misses"]:
                item.update(result="OBSERVED", compile_ns=s["miss_ns"])
            else:
                item["reason"] = "CACHE_HITS_ONLY" if s["hits"] else "NO_COMPILER_EVENTS"
        spans.append(item)
    count = sum(r["result"] == "OBSERVED" for r in spans)
    ok = bool(spans) and count == len(spans)
    return dict(scope="transaction_listener", through=through, aggregation="max_rank_sum_cache_miss_ns",
                result="OBSERVED" if ok else "PARTIAL" if count else "NOT_RECORDED",
                by_rank=spans, ns=max(r["compile_ns"] for r in spans) if ok else None)

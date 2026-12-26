"""Audit live_cycle evidence without starting a model. Publish aggregate numbers only.

    python -m benchmarks.live_summary RUN --rounds 100 --warmup 10 --require-serving --require-teacher

All cycles are checked. Warmup removes observations only from memory/time trends.
Growth compares the last rollback with the state at the warmup boundary. The slope
is least squares per cycle. A missing optional observation is never counted as a pass.
Apply/rollback time is measured by the server. Wall time includes the HTTP round trip.
Limits apply to every rank or candidate separately, using the maximum for duration.
The input is trusted local evidence. Digest agreement is not remote attestation.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from . import live_metrics


LIMITS = ("max_num_active_reqs", "max_num_scheduled_tokens")
PREFILL = "long_prefill_token_threshold"
QUOTA = "kv_allocatable_blocks"
MEMORY = ("rss_kb", "fds", "allocated", "reserved", "peak")
THRESHOLDS = {
    "max_rss_growth_kb": ("rss_kb", "growth"),
    "max_rss_slope_kb": ("rss_kb", "slope"),
    "max_fd_growth": ("fds", "growth"),
    "max_allocated_growth_bytes": ("allocated", "growth"),
    "max_reserved_growth_bytes": ("reserved", "growth"),
    "max_apply_s": ("apply_s", "max"),
    "max_rollback_s": ("rollback_s", "max"),
    "max_apply_wall_s": ("apply_wall_s", "max"),
    "max_rollback_wall_s": ("rollback_wall_s", "max"),
}


class Invalid(Exception):
    """Messages must be static. Input paths, server errors, identifiers and logits stay private."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _finite(value):
    n = float(value)
    require(math.isfinite(n), "nonfinite value")
    return n


def _parse(line):
    return json.loads(line, object_pairs_hook=_object, parse_constant=_finite, parse_float=_finite)


def _read(path):
    return _parse(path.read_text(encoding="utf-8"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _count(value, low=0):
    require(type(value) is int and value >= low, "invalid integer counter")
    return value


def _seconds(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid duration")
    return value


def _candidate(spec):
    kind = spec["kind"]
    if kind == "scheduler":
        updates = spec["limits"]
        require(set(spec) == {"kind", "limits"} and updates
                and (set(updates) <= set(LIMITS) or set(updates) in ({PREFILL}, {QUOTA})), "invalid limits")
        return dict(kind=kind, limits={k: _count(v, int(k != PREFILL)) for k, v in updates.items()})
    require(kind in ("python", "triton", "native") and set(spec) == {"kind", "site", "variant"},
            "invalid operation")
    site, variant = spec["site"], spec["variant"]
    require(len(site) <= 512 and re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+)*", site, re.ASCII)
            and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", variant), "invalid call site or variant")
    return dict(kind=kind, site=site, variant=("signed-" + _hash(variant)[:12]) if _digest(variant) else variant)


def _core(spec):
    return spec is not None and spec.get("site") == "engine.scheduler.schedule"


def _host(spec):
    return spec is not None and spec["kind"] == "python" and spec["site"].startswith("api.")


def _quota(spec):
    return spec is not None and spec["kind"] == "scheduler" and QUOTA in spec["limits"]


def _trend(values):
    x = range(len(values))
    return {"first": values[0], "last": values[-1], "max": max(values),
            "growth": values[-1] - values[0], "slope": statistics.linear_regression(x, values).slope}


def _timing(values):
    # Report actual sample counts. One hundred mixed cycles need not imply 100 per candidate.
    stats = live_metrics._distribution(values)
    stats.pop("p99")
    stats["max"] = max(values) if values else None
    stats["trend_s_per_trial"] = _trend(values)["slope"] if len(values) >= 2 else None
    return stats


def _replays(data, shapes):
    require(isinstance(data, dict) and set(data) == {str(n) for n in shapes}, "missing or unknown replay bucket")
    return sum(_count(v, 1) for v in data.values())


def _metrics(metrics, limits, executed):
    require(not _count(metrics["limit_violations"]) and not _count(metrics["observation_errors"]),
            "scheduler observation failed")
    if PREFILL in limits:
        require(not _count(metrics["prefill_limit_violations"]), "observed prefill limit violation")
    if executed:
        _count(metrics["steps"], 1)
        _count(metrics["total_scheduled_tokens"], 1)
        for peak, key in zip(("peak_active_reqs", "peak_scheduled_tokens"), LIMITS):
            require(_count(metrics[peak], 1) <= limits[key], "observed scheduler limit violation")


def _schedule(state, limits, capacity, epoch, depth):
    require(state["ok"] is True and _count(state["epoch"]) == epoch and _count(state["depth"]) == depth
            and _canonical(state["capacity"]) == _canonical(capacity)
            and (PREFILL in state) == (PREFILL in limits)
            and all(_count(state[k]) == limits[k] for k in limits), "scheduler state drift")
    _metrics(state["metrics"], limits, False)


def _scheduler_probe(receipt, a, b):
    """Changing batch layout invalidates direct whole-logits comparison for L4."""
    probes = receipt["before"], receipt["after"]
    admission = a[LIMITS[0]] != b[LIMITS[0]]
    budget = a[LIMITS[1]] != b[LIMITS[1]]
    contended = a.get(PREFILL) != b.get(PREFILL)
    n = max(a[LIMITS[0]], b[LIMITS[0]]) if admission else 0
    wave_sizes = ([n] if n else []) + ([1] if budget else []) + ([2] if contended else [])
    for probe, limits in zip(probes, (a, b)):
        require(_digest(probe["output"]) and probe["logits"] == [], "invalid scheduler probe")
        metrics = probe["metrics"]
        _metrics(metrics, limits, True)
        if "waves" in probe or "tokens" in probe:
            require(len(probe["waves"]) == len(wave_sizes) and all(_digest(d) for d in probe["waves"])
                    and [len(w) for w in probe["tokens"]] == wave_sizes
                    and all(_digest(d) for wave in probe["tokens"] for d in wave), "missing scheduler probe outputs")
        # The controller runs six output tokens per prompt. Scheduling accounts
        # for the prompt plus five decode steps. Infer input length independently.
        total = metrics["total_scheduled_tokens"]
        if admission:
            require(metrics["peak_active_reqs"] == limits[LIMITS[0]], "admission was not exercised")
        if budget:
            low, high = sorted((a[LIMITS[1]], b[LIMITS[1]]))
            length = total - 66 * n - 5
            require(low < length <= min(8192, high, max(low + 1, 1377))
                    and metrics["peak_scheduled_tokens"] == min(limits[LIMITS[1]], max(61 * n, length)),
                    "token budget was not exercised")
        elif contended:
            cap = limits[PREFILL]
            high = max(a[PREFILL], b[PREFILL])
            length = total // 2 - 5
            require(total % 2 == 0 and limits[LIMITS[0]] >= 2
                    and high < length <= min(limits[LIMITS[1]], 8192, max(high + 1, 1377))
                    and _count(metrics["peak_contended_prefill_tokens"]) == (cap or length)
                    and bool(_count(metrics["prefill_limit_hits"])) == bool(cap),
                    "contended prefill was not exercised")
        else:
            require(total == 66 * n, "unexpected admission workload")
    require(probes[0]["metrics"]["total_scheduled_tokens"] == probes[1]["metrics"]["total_scheduled_tokens"],
            "scheduler workload changed")
    return tuple(p["output"] for p in probes)


def _memory(snapshot):
    values = {key: _count(snapshot[key]) for key in MEMORY}
    require(values["peak"] >= values["allocated"] and values["reserved"] >= values["allocated"],
            "invalid allocator counters")
    return values


def _check_summary(report):
    samples = report["summary"]
    elapsed = _seconds(samples["elapsed_s"])
    require(elapsed > 0 and _canonical(live_metrics.summarize(report["records"], elapsed)) == _canonical(samples),
            "raw request summary mismatch")


class BlockPool:
    """Logical availability can change. The physical block ID space and layout cannot."""

    layout = None

    def check(self, state, target=None, *, probe=False):
        require(state["supported"] is True and state["quarantined"] is False and state.get("reason") is None,
                "KV pool unsupported or quarantined")
        physical = _count(state["physical_blocks"], 2)
        minimum = _count(state["minimum"], 1)
        layout = (physical, minimum, _canonical(state.get("groups")))
        if self.layout is None:
            self.layout = layout
        require(layout == self.layout, "KV pool layout drift")
        limit = _count(state[QUOTA], minimum)
        held = _count(state["held_blocks"])
        require(_count(state["null_blocks"]) == 1 and limit + held + 1 == physical
                and _count(state["free_blocks"]) == limit and _count(state["request_used_blocks"]) == 0
                and state["observing"] is bool(held), "KV pool accounting or observer drift")
        require((target is None and not held) or (target == limit and held > 0), "unexpected KV quota")
        m = state["metrics"]
        require(not _count(m["violations"]) and not _count(m["observation_errors"]), "KV allocation error")
        issued = _count(m["issued_blocks"], int(probe))
        peak = _count(m["peak_in_use"], int(issued > 0))
        last_id = _count(m["max_block_id"], int(issued > 0))
        require(peak + _count(m["min_free"]) == limit and peak <= issued <= limit * _count(m["allocations"])
                and peak <= last_id < physical and (issued or not last_id), "invalid KV allocation counters")
        return m

    def probe(self, check, target):
        state = check["quota"]
        metrics = self.check(state, target, probe=True)
        cap = check["capacity"]
        limit = state[QUOTA]
        # The pool can withhold any free IDs. The greatest returned ID can exceed Q.
        require(cap["overflow_rejected"] is True and cap["disjoint"] is True
                and _count(cap["held_blocks"]) == state["held_blocks"]
                and all(_count(cap[k]) == limit for k in (QUOTA, "issued_blocks", "free_before", "free_after"))
                and max(limit, metrics["max_block_id"]) <= _count(cap["max_block_id"]) < state["physical_blocks"],
                "KV capacity, overflow or isolation check failed")


class Audit:
    def __init__(self, root):
        self.root = Path(root)
        self.phase = "initial"
        self.index = 0
        self.seen = set()
        self.artifacts = {}
        self.branches = {}
        self.levels = {}
        self.references = {}
        self.pool = BlockPool()
        self.rebuilds = 0
        self.proof = dict(full_logits_cycles=0, scheduler_probes=0, graph_cycles=0, stream_capture_cycles=0,
                          per_bucket_recording_cycles=0,
                          host_cycles=0, schedule_patch_cycles=0, serving_snapshots=0, raw_hot_cycles=0, raw_restored_cycles=0,
                          teacher_comparisons=0, teacher_tokens=0, accuracy_cycles=0,
                          kv_quota_cycles=0, kv_capacity_probes=0, kv_serving_blocks=0)

    def binding(self, current, active):
        digest = current["digest"]
        require(current["site"] == active["site"] and current["variant"] == active["variant"]
                and _digest(digest) and self.artifacts.setdefault(_canonical(active), digest) == digest,
                "candidate or digest drift")
        stats = current["stats"]
        require(stats["installed"] is True and stats["current"] is True and not _count(stats.get("errors", 0)),
                "inactive or failed candidate")
        _count(stats["calls"], 1)
        for key in ("site", "variant", "digest"):
            require(key not in stats or stats[key] == current[key], "candidate metadata drift")
        if "launches" in stats:
            require(sum(_count(v) for v in stats["launches"].values()) == stats["calls"]
                    and stats["intact"] is True and stats["bindings"], "kernel execution or binding mismatch")
        return stats

    def workers(self, workers, active=None, recapture=False):
        require(len(workers) == self.tp, "missing workers")
        for rank, (w, start) in enumerate(zip(workers, self.initial["workers"])):
            require(_count(w["rank"]) == rank and w["ok"] is True and w["stage"] == "clean"
                    and _count(w["epoch"]) == self.code, "worker identity, state or epoch changed")
            require(w.get("compiled") is start.get("compiled"), "compilation mode drift")
            resource = w["resources"]
            require(_count(resource["world"], 1) == self.tp and _canonical(resource) == _canonical(start["resources"]),
                    "rank resource identity drift")
            _count(resource["device"])
            for key in ("pid", "group"):
                _count(resource[key], 1)
            for key in ("weights", "kv"):
                require(_count(resource[key]["count"], 1) and _digest(resource[key]["hash"]), "invalid storage")
            graph = w["graph"]
            require(graph["ready"] is True and _canonical(graph["shapes"]) == _canonical(self.shapes)
                    and _count(graph["rebuilds"]) == _count(start["graph"]["rebuilds"]) + self.rebuilds,
                    "graph plan or rebuild count drift")
            _memory(w["memory"])
            current = w["active"]
            if active is None:
                require(current is None, "binding remained active")
                continue
            stats = self.binding(current, active)
            if recapture:
                _count(w["capture_hits"], 1)
                _replays(graph["replays"], self.shapes)
                if "recordings" in w:
                    recordings = w["recordings"]
                    require(type(recordings) is dict and set(recordings) == set(map(str, self.shapes))
                            and sum(_count(v, 1) for v in recordings.values()) <= w["capture_hits"],
                            "missing per-bucket recording evidence")
                if stats.get("capture_calls") is not None:
                    require(_count(stats["capture_calls"], len(self.shapes)) <= stats["calls"],
                            "inconsistent capture counters")

    def snapshot(self, state, *, target=None, spec=None, recapture=False):
        require(state["code"] == "READY" and state["instance"] == self.instance
                and _count(state["epoch"]) == self.epoch and _count(state["code_epoch"]) == self.code
                and state["rollback_target"] == target, "unexpected engine status")
        quota = _quota(spec)
        scheduler = spec is not None and spec["kind"] == "scheduler" and not quota
        limits = {**self.startup, **spec["limits"]} if scheduler else self.startup
        _schedule(state["scheduler"], limits, self.capacity, self.schedule, int(scheduler))
        if scheduler:
            _metrics(state["scheduler"]["metrics"], limits, True)
        if self.has_quota and (self.pool.layout is not None or state.get("quota") is not None):
            self.pool.check(state["quota"], spec["limits"][QUOTA] if quota else None)
        elif state.get("quota") is not None:
            q = state["quota"]
            require(not q["quarantined"] and not q["held_blocks"] and not q["observing"], "unrelated KV mutation")
        if _host(spec):
            self.binding(state["host"], spec)
        else:
            require(state.get("host") is None and (not self.has_host or "host" in state), "host not restored")
        self.schedule_binding(state["scheduler"], spec)
        self.workers(state["workers"], None if quota or scheduler or _host(spec) or _core(spec)
                     else spec, recapture)

    def schedule_binding(self, scheduler, spec):
        require(_count(scheduler.get("schedule_generation", 0)) == self.generation,
                "unexpected schedule generation")
        patch = scheduler.get("schedule_patch")
        if _core(spec):
            stats = self.binding(patch, spec)
            require(_count(stats["original_calls"]) == stats["calls"]
                    and not any(_count(stats[k]) for k in ("fallbacks", "blocked_calls", "bypassed")),
                    "schedule did not call original exactly once")
        else:
            require(patch is None, "scheduler binding remained active")

    def canary(self, receipt, *, long_prefill=False):
        # Quota verification appends a long-prefill wave to the ordinary graph probes.
        reference = self.references.setdefault(long_prefill, receipt["before"])
        for check in (receipt["before"], receipt["after"]):
            require(_digest(check["output"]) and check["output"] == reference["output"]
                    and isinstance(check["logits"], list) and len(check["logits"]) == self.tp
                    and all(_digest(k) for k in check["logits"])
                    and check["logits"] == reference["logits"], "canary or full logits drift")
            require(isinstance(check["replay"], list) and len(check["replay"]) == self.tp, "incomplete rank replay")
            for replays in check["replay"]:
                _replays(replays, self.shapes)

    def quota_receipt(self, r, limit, applied):
        undo = applied is not None
        plan = r["plan"]
        require(plan["kind"] == "scheduler" and plan["levels"] == ["L4"] and plan["recapture"] is False
                and plan["site"] == "scheduler.kv_quota" and r.get("host") is None,
                "unexpected KV plan or host mutation")
        self.workers(r["workers"])
        if "scheduler" in r:
            _schedule(r["scheduler"], self.startup, self.capacity, self.schedule, 0)
        self.canary(r, long_prefill=True)
        self.pool.probe(r["before"], limit if undo else None)
        self.pool.probe(r["after"], None if undo else limit)
        require(_canonical(r["quota"]) == _canonical(r["after"]["quota"]), "KV receipt mismatch")
        if undo:
            require(plan == applied["plan"]
                    and r["before"]["capacity"]["max_block_id"] == applied["after"]["capacity"]["max_block_id"],
                    "KV rollback policy or available block IDs changed")
            self.proof["kv_quota_cycles"] += 1
            self.proof["full_logits_cycles"] += 1
            self.proof["kv_capacity_probes"] += 4

    def receipt(self, row, spec, applied=None):
        undo = applied is not None
        action, code = ("rollback", "ROLLED_BACK") if undo else ("apply", "COMMITTED")
        self.phase = action
        r = row["receipt"]
        rid = r["request_id"]
        require(row["event"] == action and _count(row["status"]) == 200 and r["code"] == code
                and not r.get("replayed") and r["instance"] == self.instance and _count(r["epoch"]) == self.epoch + 1
                and _count(r["expected_epoch"]) == self.epoch, "out of order or failed transaction")
        require(isinstance(rid, str) and rid and rid not in self.seen, "reused transaction ID")
        self.seen.add(rid)
        if undo:
            require(r["target_request_id"] == applied["request_id"], "wrong rollback target")
        self.epoch += 1
        require(_seconds(row["wall_s"]) + 0.001 >= _seconds(r["elapsed_s"]) > 0, "time mismatch")
        require("drain" in r["timings"] and sum(_seconds(v) for v in r["timings"].values()) <= r["elapsed_s"] + 0.001,
                "inconsistent phase durations")
        kind = spec["kind"]
        if not undo:
            levels = r["plan"]["levels"]
            require(self.levels.setdefault(_canonical(spec), levels) == levels, "candidate level changed")
        if _quota(spec):
            self.quota_receipt(r, spec["limits"][QUOTA], applied)
            return r
        if kind == "scheduler":
            if not undo:
                require(r["plan"]["kind"] == kind and r["plan"]["levels"] == ["L4"]
                        and r["plan"]["recapture"] is False, "invalid scheduler plan")
            self.schedule += 1
            desired = {**self.startup, **spec["limits"]}
            require(desired != self.startup and desired.keys() == self.startup.keys()
                    and all(desired[k] <= self.capacity[k] for k in LIMITS),
                    "unchanged or out-of-range scheduler limits")
            limits = self.startup if undo else desired
            _schedule(r["scheduler"], limits, self.capacity, self.schedule, int(not undo))
            require(r["scheduler"]["code"] == code and r["scheduler"]["drained"] is True, "scheduler receipt mismatch")
            if undo:
                old, hot = _scheduler_probe(applied, self.startup, desired)
                prior, restored = _scheduler_probe(r, desired, self.startup)
                require(hot == prior and restored == old, "scheduler did not restore accuracy")
                if old != hot:
                    require(applied.get("policy") == "approved-cold-target" and _digest(applied.get("reference_pin")),
                            "unapproved scheduler output change")
                    self.proof["reported_cold_pins"] = self.proof.get("reported_cold_pins", 0) + 1
                self.proof["scheduler_probes"] += 1
            return r

        plan = r["plan"]
        capture = plan["recapture"]
        require(type(capture) is bool and (not capture or self.shapes)
                and all(plan[k] == v for k, v in spec.items()), "inconsistent plan")
        if kind in ("native", "python"):
            model = kind == "native" or spec["site"].startswith("model.")
            require(capture == (model and bool(self.shapes)), "incorrect graph invalidation")
        if "actions" in plan:
            require(("recapture_plan" in plan["actions"]) == capture, "inconsistent graph actions")
        first = {"python": "L2" if capture else "L0", "triton": "L1", "native": "L3"}[kind]
        require(plan["levels"] == [first] + (["L2"] if capture and first != "L2" else []), "wrong levels")
        host = _host(spec)
        core = _core(spec)
        self.code += int(not (host or core))
        self.rebuilds += int(capture)
        self.workers(r["workers"], None if undo or host or core else spec, capture)
        require({"baseline", "verify"} <= r["timings"].keys(), "missing canary timings")
        if core:
            self.generation += 1
            _schedule(r["scheduler"], self.startup, self.capacity, self.schedule, 0)
            self.schedule_binding(r["scheduler"], None if undo else spec)
            require(r["scheduler"]["drained"] and r.get("host") is None, "missing drained scheduler")
        elif host and not undo:
            self.binding(r["host"], spec)
        elif host:
            require(r["host"] is None, "host rollback failed")
        else:
            require({"baseline", "prepare", "install", "rebuild", "verify", "commit"} <= r["timings"].keys(),
                    "incomplete phase timings")
        self.canary(r)
        if undo:
            require(plan == applied["plan"], "changed rollback plan")
            self.proof["full_logits_cycles"] += 1
            self.proof["host_cycles"] += int(host)
            self.proof["schedule_patch_cycles"] += int(core)
            self.proof["graph_cycles"] += int(capture)
            if capture and all((w["active"]["stats"].get("capture_calls") or 0) >= len(self.shapes)
                               for w in applied["workers"]):
                self.proof["stream_capture_cycles"] += 1
            if capture and all(w.get("recordings") for w in applied["workers"]):
                self.proof["per_bucket_recording_cycles"] += 1
        return r

    def kernel_coverage(self, spec, a, b):
        start, end = a["active"]["stats"], b["active"]["stats"]
        if "launches" not in start:
            require("launches" not in end, "missing preflight launch counters")
            return
        declared = set(start["probe_launches"])
        require(declared and declared == set(end["probe_launches"])
                and set(start["launches"]) <= set(end["launches"]) <= declared
                and all(re.fullmatch(r"[A-Za-z_]\w{0,127}", k, re.ASCII) for k in declared),
                "kernel branch definitions changed")
        group = self.branches.setdefault(_canonical(spec), {})
        for rank in group.values():
            require(declared == set(rank), "kernel branches disagree")
        counts = group.setdefault(str(a["rank"]), {})
        for key in declared:
            require(_count(start["probe_launches"][key], 1) == end["probe_launches"][key],
                    "preflight kernel evidence changed")
            pre = _count(start["launches"].get(key, 0))
            post = _count(end["launches"].get(key, 0))
            require(post >= pre, "kernel counters reset")
            item = counts.setdefault(key, dict(cycles=0, observed=0, request_dispatch=0, recorded=0))
            item["cycles"] += 1
            item["observed"] += int(post > 0)
            item["request_dispatch"] += int(post > pre)
            if "recorded_launches" in start:
                captured = _count(start["recorded_launches"].get(key, 0))
                require(captured <= pre and start["recorded_launches"] == end["recorded_launches"]
                        and sum(start["recorded_launches"].values()) == start["capture_calls"],
                        "kernel recording drift")
                item["recorded"] += int(captured > 0)

    def serving(self, state, applied, spec):
        self.phase = "serving"
        capture = applied["plan"]["recapture"]
        self.snapshot(state, target=applied["request_id"], spec=spec, recapture=capture)
        if _core(spec):
            require(state["scheduler"]["schedule_patch"]["stats"]["calls"]
                    > applied["scheduler"]["schedule_patch"]["stats"]["calls"],
                    "no new scheduler method execution")
        elif _host(spec):
            require(state["host"]["stats"]["calls"] > applied["host"]["stats"]["calls"],
                    "no new host execution")
        elif _quota(spec):
            before = applied["after"]["quota"]["metrics"]
            after = state["quota"]["metrics"]
            delta = after["issued_blocks"] - before["issued_blocks"]
            require(delta > 0 and after["min_free"] <= before["min_free"]
                    and after["allocations"] > before["allocations"]
                    and before["max_block_id"] <= after["max_block_id"] <= applied["after"]["capacity"]["max_block_id"],
                    "no new KV allocation or reset counters")
            self.proof["kv_serving_blocks"] += delta
        elif spec["kind"] == "scheduler":
            after = state["scheduler"]["metrics"]
            before = applied["after"]["metrics"]
            require(all(after[k] > _count(before[k], 1) for k in ("steps", "total_scheduled_tokens")),
                    "no new scheduler execution")
        else:
            for a, b in zip(applied["workers"], state["workers"]):
                self.kernel_coverage(spec, a, b)
                if capture:
                    before = _replays(a["graph"]["replays"], self.shapes)
                    after = _replays(b["graph"]["replays"], self.shapes)
                    require(all(b["graph"]["replays"][k] >= v for k, v in a["graph"]["replays"].items()),
                            "graph replay counter reset")
                else:
                    before, after = (w["active"]["stats"]["calls"] for w in (a, b))
                require(after > before, "no new user request execution")
        self.proof["serving_snapshots"] += 1

    def accuracy(self, cycle):
        self.phase = "accuracy"
        samples = cycle["samples"]
        require(_count(samples["failed_requests"]) == 0 and _count(samples["requests"]) == len(self.a["records"])
                and _count(samples["output_tokens"]) == self.accuracy_ref["tokens"] and samples["error_counts"] == {}
                and _count(samples["completed_sequences"]) == self.a["summary"]["completed_sequences"],
                "incomplete workload")
        for name, key in (("hot", "hot"), ("restored", "recovery")):
            require(_canonical(cycle[key]) == _canonical(self.accuracy_ref), "reported accuracy drift")
            path = self.root / f"{name}-{self.index}.json"
            if self.index < len(self.specs) or path.exists():
                raw = _read(path)
                require(live_metrics.compare(self.a, raw)["ok"] and raw["config"] == self.a["config"],
                        "raw accuracy drift")
                _check_summary(raw)
                if name == "hot":
                    require(samples == raw["summary"], "mismatched workload statistics")
                self.proof[f"raw_{name}_cycles"] += 1
        self.proof["accuracy_cycles"] += 1

    def teacher(self, record):
        from . import teacher_check
        self.phase = "teacher"
        name = "forced_a.json" if record else f"forced_b-{self.index}.json"
        data = _read(self.root / name)
        if record:
            self.profile, _, self.targets = teacher_check._workload(self.a, None, None)
        scores = teacher_check._baseline(data, self.profile, self.targets)
        summary = data["summary"]
        require(data["mode"] == ("record" if record else "compare") and _seconds(data["logprob_atol"]) == 0
                and _count(summary["expected_tokens"]) == _count(summary["scored_tokens"]) == len(scores)
                and summary["error_counts"] == {}, "incomplete teacher scores")
        if record:
            self.fixed = scores
        else:
            require(self.fixed == scores and summary["vs_baseline"] == teacher_check._delta(
                data["records"], self.fixed, 0), "teacher score drift")
            self.proof["teacher_comparisons"] += 1
            self.proof["teacher_tokens"] += len(scores)

    def cycle(self, events, snapshots, teacher):
        i = self.index
        spec = self.specs[i % len(self.specs)]
        self.phase = "events"
        a, b, c = (_parse(next(events, "")) for _ in range(3))
        require(c["event"] == "cycle" and _count(c["index"]) == i and _canonical(c["spec"]) == _canonical(spec),
                "unexpected cycle or candidate")
        apply = self.receipt(a, spec)
        if snapshots:
            self.serving(c["serving"], apply, spec)
        elif "serving" in c or "restored_status" in c:
            raise Invalid("snapshot records require a run manifest")
        rollback = self.receipt(b, spec, apply)
        self.phase = "restoration"
        if snapshots:
            self.snapshot(c["restored_status"])
        require(_seconds(c["installed_s"]) == apply["elapsed_s"] and _seconds(c["restored_s"]) == rollback["elapsed_s"]
                and _count(c["epoch"]) == self.epoch and c["owner"] == self.owner, "cycle identity drift")
        require(len(c["memory"]) == self.tp, "incomplete memory samples")
        for rank, row in enumerate(c["memory"]):
            initial = self.initial["workers"][rank]["graph"]["rebuilds"]
            require(_count(row["rank"]) == rank and _count(row["captures"]) == initial + self.rebuilds,
                    "memory rank or graph count drift")
            mem = _memory(row)
            if snapshots:
                require(mem == c["restored_status"]["workers"][rank]["memory"], "memory sample mismatch")
            self.memory[rank].append(mem)
        self.accuracy(c)
        if teacher and i < len(self.specs):
            self.teacher(False)
        if i >= self.warmup:
            group = self.timings[_canonical(spec)]
            for action, event in (("apply", a), ("rollback", b)):
                group[action + "_s"].append(event["receipt"]["elapsed_s"])
                group[action + "_wall_s"].append(event["wall_s"])

    def run(self, rounds, warmup, require_teacher, require_serving, thresholds):
        self.initial = start = _read(self.root / "initial.json")
        self.specs = _read(self.root / "specs.json")
        require(isinstance(self.specs, list) and self.specs, "missing candidates")
        groups = {_canonical(s): _candidate(s) for s in self.specs}
        self.has_host = any(_host(s) for s in self.specs)
        self.has_quota = any(_quota(s) for s in self.specs)
        self.instance = start["instance"]
        require(isinstance(self.instance, str) and self.instance, "missing instance")
        self.tp = _count(len(start["workers"]), 1)
        self.epoch = _count(start["epoch"])
        self.code = _count(start["code_epoch"])
        self.schedule = _count(start["scheduler"]["epoch"])
        self.generation = _count(start["scheduler"].get("schedule_generation", 0))
        self.capacity = {k: _count(start["scheduler"]["capacity"][k], 1) for k in LIMITS}
        self.startup = self.capacity.copy()
        if PREFILL in start["scheduler"]:
            self.startup[PREFILL] = _count(start["scheduler"][PREFILL])
        self.shapes = start["workers"][0]["graph"]["shapes"]
        require(isinstance(self.shapes, list) and all(_count(s, 1) for s in self.shapes)
                and self.shapes == sorted(set(self.shapes)), "invalid graph shapes")
        self.owner = _hash([w["resources"] for w in start["workers"]])
        self.snapshot(start)
        require(len({(w["resources"]["pid"], w["resources"]["device"]) for w in start["workers"]}) == self.tp,
                "duplicated rank ownership")
        self.memory = [[_memory(w["memory"])] for w in start["workers"]]
        self.timings = {k: defaultdict(list) for k in groups}
        self.phase = "manifest"
        manifest = self.root / "run.json"
        snapshots = manifest.exists()
        require(snapshots or not (require_serving or self.has_host or self.has_quota or any(map(_core, self.specs))), "missing serving snapshots")
        teacher = (self.root / "forced_a.json").exists() or any(self.root.glob("forced_b-*.json"))
        if snapshots:
            run = _read(manifest)
            require(run["teacher"] is teacher and (rounds is None or run["rounds"] == rounds), "run mismatch")
            rounds = _count(run["rounds"], 1)
        if rounds is not None:
            _count(rounds, 1)
        require(teacher or not require_teacher, "missing teacher evidence")
        self.warmup = _count(warmup)
        self.phase = "baseline"
        self.a = _read(self.root / "a.json")
        repeat = _read(self.root / "repeat.json")
        self.accuracy_ref = live_metrics.compare(self.a, repeat)
        require(self.accuracy_ref["ok"] and repeat["config"] == self.a["config"], "unstable A/A reference")
        _check_summary(self.a)
        _check_summary(repeat)
        if teacher:
            self.teacher(True)
        self.phase = "events"
        with (self.root / "cycles.jsonl").open(encoding="utf-8") as f:
            while (line := f.readline()):
                self.cycle(iter((line, f.readline(), f.readline())), snapshots, teacher)
                self.index += 1
        self.phase = "final"
        require(self.index >= len(self.specs) and self.index > warmup and (rounds is None or self.index == rounds),
                "unexpected cycle count or invalid warmup")
        for name in ("hot", "restored", "forced_b"):
            limit = len(self.specs) if name == "forced_b" else self.index
            for entry in self.root.glob(f"{name}-*.json"):
                index = entry.stem[len(name) + 1:]
                require(index.isdecimal() and str(int(index)) == index and int(index) < limit, "stray evidence")
        self.snapshot(_read(self.root / "final.json"))
        self.phase = "thresholds"
        ranks = []
        for rank, series in enumerate(self.memory):
            trends = {key: _trend([v[key] for v in series[warmup:]]) for key in MEMORY}
            ranks.append(dict(rank=rank, graph_rebuilds=self.rebuilds, **trends))
        candidates = []
        for key, groupspec in groups.items():
            durations = self.timings[key]
            trends = {k: _timing(durations[k]) for k in ("apply_s", "rollback_s", "apply_wall_s", "rollback_wall_s")}
            candidates.append(dict(spec=groupspec, levels=self.levels[key],
                                   kernels_by_rank=self.branches.get(key, {}), **trends))
        failures = []
        for name, bound in thresholds.items():
            require(name in THRESHOLDS, "unknown threshold")
            _seconds(bound)
            key, field = THRESHOLDS[name]
            group = ranks if key in MEMORY else candidates
            for i, entry in enumerate(group):
                value = entry[key][field]
                if value is None or value > bound:
                    failures.append(dict(threshold=name, index=i))
        return dict(ok=not failures, rounds=self.index, warmup=warmup, ranks=ranks, candidates=candidates,
                    graph_buckets=self.shapes, tokens_per_trial=self.accuracy_ref["tokens"],
                    proof=self.proof, thresholds=thresholds, violations=failures)


def summarize(root, *, rounds=None, warmup=0, require_teacher=False, require_serving=False,
              require_recordings=False, require_branches=False, **thresholds):
    audit = Audit(root)
    try:
        report = audit.run(rounds, warmup, require_teacher, require_serving, thresholds)
        if require_recordings:
            p = report["proof"]
            require(p["graph_cycles"] == p["stream_capture_cycles"] == p["per_bucket_recording_cycles"],
                    "not every graph change has per-bucket recording evidence")
        if require_branches:
            require(report["proof"]["serving_snapshots"] == report["rounds"], "missing serving evidence")
            for item in report["candidates"]:
                spec = item["spec"]
                branches = item["kernels_by_rank"]
                if spec["kind"] == "triton":
                    require(len(branches) == audit.tp, "missing Triton launcher evidence")
                require(all(t["observed"] == t["cycles"] for per_rank in branches.values()
                            for t in per_rank.values()), "preflight-only kernel branch")
        _canonical(report)  # Reject nonfinite derived trends before publishing.
        return report
    except (Invalid, OSError, KeyError, ValueError, TypeError, AttributeError,
            IndexError, ArithmeticError, RecursionError, ImportError) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "missing or invalid evidence"
        return {"ok": False, "phase": audit.phase, "completed_cycles": audit.index, "reason": reason}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--require-teacher", action="store_true")
    parser.add_argument("--require-serving", action="store_true")
    parser.add_argument("--require-recordings", action="store_true")
    parser.add_argument("--require-branches", action="store_true")
    parser.add_argument("--output", type=Path)
    for key in THRESHOLDS:
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=argparse.SUPPRESS)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    result = summarize(args.pop("directory"), **args)
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))
    if output:
        try:
            with output.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            parser.error("cannot create a fresh summary")
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

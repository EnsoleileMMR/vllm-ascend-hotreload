"""Offline task coverage from trusted hr --full JSON/JSONL receipts. No device access."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from vllm_ascend_hotreload.managed.evaluator import _summary, confirmed_group, evaluate
from vllm_ascend_hotreload.managed.ipc import decode
from vllm_ascend_hotreload.managed.planner import Plan, Rejected, digest
from vllm_ascend_hotreload.managed.restart_reference import verified

CASES = Path(__file__).with_name("cases")
LEVELS = tuple(f"L{i}" for i in range(7))
METRICS = ("recognized", "discovered", "planned", "executed", "hit", "accuracy", "restored", "no_full_restart")
PHYSICAL = ("single_device", "multi_device", "multi_node")


def read(path):
    data = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [decode(line) for line in data.splitlines() if line.strip()]
    doc = decode(data)
    return doc if isinstance(doc, list) else [doc]


def _positive(n):
    return type(n) is int and n > 0


def _tier(meta, code):
    if code == "PLANNED" or meta.get("device") == "static":
        return "static"
    if meta.get("device") == "cpu":
        return "cpu"
    if meta.get("device") not in ("npu", "gpu"):
        return "unspecified"
    n, hosts = meta.get("devices"), meta.get("nodes")
    if not (_positive(n) and _positive(hosts) and hosts <= n):
        raise ValueError("physical runs require integer devices >= nodes >= 1")
    return "multi_node" if hosts > 1 else "multi_device" if n > 1 else "single_device"


def _performance(engine, plan=None):
    report = engine.get("benchmark") or {}
    if not report:
        return None
    try:
        phases = [report[k] for k in ("before", "candidate", "restored")]
        repeats = len(phases[0]["samples"])
        if not 3 <= repeats <= 15:
            return None
        for phase in phases:
            speeds = [row["tokens_s"] for row in phase["samples"]]
            if (len(speeds) != repeats or not phase["output_digest"] or phase["stable_output"] is not True
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in speeds)
                    or phase["summary"]["tokens_s"] != _summary(speeds)):
                return None
        if "replica_output_digests" in phases[0]:
            workload = (plan or {}).get("workload")
            dp = plan["topology"].get("dp", 1) if workload else phases[0]["concurrency"]
            if not confirmed_group(report, repeats, dp, workload, operator_only=engine.get("operator_only")):
                return None
        if evaluate(*phases, operator_only=engine.get("operator_only")) == report:
            return report["verdict"]
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def _same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        if (a and isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(x.get("output") and x.get("code") == "OK" for x in a + b)):
            return all(x["output"] == y["output"] for x, y in zip(a, b))
        return None
    if a.get("output") and b.get("output") and "logits" in a and "logits" in b:
        return (a["output"], a["logits"]) == (b["output"], b["logits"])
    return None


def _hits(engine, plan):
    if plan["runtime"].get("scope") == "frontend_group":
        members = engine.get("after") or []
        if len(members) == len(plan["modify"]):
            return all(_positive(x.get("calls")) for x in members)
        return None
    if plan["spec"].get("kind") == "scheduler":
        before = engine.get("before", {}).get("per_core_metrics", [])
        metrics = engine.get("after", {}).get("per_core_metrics", [])
        limits = plan["spec"]["limits"]
        peaks = dict(max_num_active_reqs="peak_active_reqs", max_num_scheduled_tokens="peak_scheduled_tokens",
                     long_prefill_token_threshold="peak_contended_prefill_tokens")
        if (limits and limits.keys() <= peaks.keys() and len(before) == len(metrics) == len(plan["modify"])
                and all(engine.get("scheduler", {}).get(k) == v for k, v in limits.items())
                and all(_positive(b.get("steps")) and b.get("observation_errors") == b.get("limit_violations") == 0
                        and all(_positive(b.get(peaks[k])) and _positive(a.get(peaks[k])) and a[peaks[k]] != b[peaks[k]]
                                for k in limits) for a, b in zip(before, metrics))):
            return True
        return None
    from vllm_ascend_hotreload.live.family import evidence_groups
    results = [_group_hits(engine.get(role) or [], count, targets, plan, role == "workers")
               for role, (count, targets) in evidence_groups(plan).items()]
    return None if None in results else all(results)


def _group_hits(workers, count, targets, plan, devices):
    from vllm_ascend_hotreload.live.family import matches_owner
    if not count or not targets or len(workers) != count:
        return None
    for rank, worker in enumerate(workers):
        active = worker.get("active") or {}
        stats = active.get("stats") or {}
        calls = stats.get("member_calls", [stats.get("calls")])
        if (worker.get("ok") is not True or type(worker.get("rank")) is not int or worker["rank"] != rank
                or worker.get("stage") != "clean" or len(calls) != targets or stats.get("errors")
                or not matches_owner(plan, worker, not devices)
                or active.get("site") != plan["spec"].get("site")
                or plan["spec"].get("variant") not in (active.get("variant"), active.get("digest"))
                or any(type(n) is not int or n < 0 for n in calls) or sum(calls) != stats.get("calls")):
            return None
        if not all(calls):
            return False
        if devices and plan["runtime"].get("recapture"):
            graph = worker.get("graph") or {}
            if (not _positive(stats.get("capture_calls")) or not graph.get("shapes")
                    or not all(_positive(graph["replays"].get(str(s))) for s in graph["shapes"])):
                return None
    return True


def _stages(row, receipt, plan, source, engine):
    code = receipt["code"]
    files = source.get("files")
    if source.get("snapshot") and files and source.get("base_tree"):
        if source["snapshot"] != digest({"tree": source["base_tree"], "files": files}):
            raise ValueError("source snapshot mismatch")
        if source.get("definitions") or source.get("qualname") or source.get("blockers"):
            row["recognized"] = True
    elif source.get("qualname") and source.get("module") and source.get("after"):
        row["recognized"] = True
    elif code == "INVALID_SOURCE":
        row["recognized"] = False
    if code == "NO_LIVE_TARGET" or any(b.get("code") == "NO_COMPLETE_WORKER_SCOPE" for b in source.get("blockers", [])):
        row["discovered"] = False
    if code in ("NO_LIVE_TARGET", "LEVEL_EXCEEDED", "UNKNOWN_DEPENDENCIES", "COLD_START_REQUIRED", "BUILD_REQUIRED",
                "REQUIRES_L5", "REQUIRES_L6", "UNSUPPORTED_L4"):
        row["planned"] = False
    if not plan:
        return
    reproduced = Plan.inputs({**plan, "revision": plan["base_revision"]}, plan["spec"], plan["runtime"],
                             plan["max_level"], plan["source"], plan.get("logprob_ref"), plan.get("workload"))
    if "verification" in plan:
        from vllm_ascend_hotreload.verifier.planning import contract
        reproduced["verification"] = contract(reproduced, frozen=plan["verification"])
    reproduced["plan_id"] = digest(reproduced)
    if not plan["modify"] or reproduced != plan:
        raise ValueError("invalid plan or digest")
    row.update(discovered=True, planned=True)
    if row["tier"] == "static" or code not in ("TRIAL_RESTORED", "COMMITTED", "REJECTED"):
        return

    evidence = receipt["evidence"]
    # Preserve the original receipt. Older screening runs are regraded
    # with the current noise guard after reproducing the reported verdict.
    measurement = engine.get("benchmark")
    if measurement and "min_effect_pct" not in measurement and "before" in measurement:
        phases = [measurement[k] for k in ("before", "candidate", "restored")]
        if evaluate(*phases, legacy=True) == measurement:
            engine = {**engine, "benchmark": evaluate(*phases)}
    rid = receipt["request_id"]
    if not (rid and receipt.get("session") and rid == evidence["request_id"] == engine["request_id"]
            and code == evidence["code"] == engine["code"] and plan["instance"] == evidence["instance"]
            and receipt["base_revision"] == plan["base_revision"]
            and receipt["revision"] == evidence["epoch"] == plan["base_revision"] + (code == "COMMITTED")):
        raise ValueError("inconsistent transaction identifiers or revisions")
    if "engine" in evidence and code != "REJECTED":
        runtime = plan["runtime"]
        if engine["epoch"] != runtime["engine_revision"] + (code == "COMMITTED") or engine["cores"] != runtime["cores"]:
            raise ValueError("inconsistent engine group")
    before, after = engine.get("before") or {}, engine.get("after") or {}
    recovery = engine.get("restoration") or {}
    restored = recovery if isinstance(recovery, list) else recovery.get("after") or engine.get("restored") or {}
    if recovery and isinstance(recovery, dict) and recovery["request_id"] != rid:
        raise ValueError("unrelated restoration")
    if engine.get("baseline_restored") is True:
        row["restored"] = _same(before, restored)
    if code == "REJECTED":
        if after or "install" in engine.get("timings", {}):
            row["executed"] = False
        if engine.get("outcome") == "NOT_HIT":
            row["hit"] = False
        if engine.get("outcome") == "ACCURACY_FAILED":
            row["accuracy"] = False
        return
    trial = code == "TRIAL_RESTORED"
    if trial and (receipt.get("baseline_restored") is not True or evidence.get("baseline_restored") is not True
                  or receipt.get("trial_id") != rid):
        raise ValueError("invalid trial receipt")
    row["executed"] = True
    if set(row["levels"]) <= set(LEVELS[:5]):
        row["no_full_restart"] = True
    row["hit"] = _hits(engine, plan)
    validation = engine.get("validation") or {}
    if plan["runtime"].get("scope") == "frontend_group":
        row["accuracy"] = _same(before, after)
    if validation.get("basis") == "unchanged_baseline" and validation.get("matches_baseline") is True:
        row["accuracy"] = _same(before, after)
    if engine.get("policy") == "unchanged" and engine.get("matches_reference") is True:
        row["accuracy"] = _same(before, after)
    if source.get("scope") == "complete_worktree":
        if verified(engine, plan, "trial" if trial else "apply"):
            row["accuracy"] = True
        elif not verified(engine, plan, "apply"):
            row["hit"] = False if row["hit"] is False else None
            row["accuracy"] = None
        elif row["restored"] is True:
            row["restored"] = None
    if (plan.get("verification") or {}).get("mode") == "LIGHT":
        from vllm_ascend_hotreload.verifier.application import confirm
        checked = confirm(engine, trial=trial, contract=plan["verification"])
        if not checked or source.get("scope") == "complete_worktree" and row.get("accuracy") is not True:
            raise ValueError("invalid LIGHT evidence")
        row.update(hit=True, restored=True if trial else None, short_tokens=True, accuracy=None)
    if "workload" in plan:
        from vllm_ascend_hotreload.managed.workload import confirmed
        repeats = len(engine["benchmark"]["before"]["samples"]) if "benchmark" in engine else 0
        if not confirmed(plan["workload"], engine, "trial" if trial else "apply", plan["topology"].get("dp", 1),
                         repeats=repeats):
            raise ValueError("incomplete workload evidence")
    row["performance"] = _performance(engine, plan)


def _task(meta, receipt, cases, prior):
    code = receipt["code"]
    plan = receipt.get("plan") or {}
    if code == "PLANNED" and "plan_id" in receipt:
        plan = {k: v for k, v in receipt.items() if k not in ("code", "target", "session", "seconds")}
    source = plan.get("source") or receipt.get("source") or {}
    evidence = receipt.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    runtime = plan.get("runtime") or {}
    levels = runtime.get("levels") or meta.get("levels") or []
    if not isinstance(levels, list) or set(levels) - set(LEVELS):
        raise ValueError("expected levels L0-L6")
    row = dict.fromkeys(METRICS)
    workers = engine.get("workers") or [{}]
    blockers = source.get("blockers") or [{}]
    failure = engine.get("failure_at") or {}
    row.update(tier=_tier(meta, code), levels=sorted(set(levels)), device=meta.get("device"),
               devices=meta.get("devices"), nodes=meta.get("nodes"), session=receipt.get("session"),
               request_id=receipt.get("request_id"), snapshot=source.get("snapshot"),
               basis=(engine.get("validation") or {}).get("basis") or engine.get("policy"),
               model=meta.get("model"), optimization=meta.get("optimization", runtime.get("kind")),
               graph=meta.get("graph") or workers[0].get("graph", {}).get("kind"),
               topology=meta.get("topology") or plan.get("topology"),
               scope=meta.get("scope", "minimal"), case_id=meta.get("case_id"), code=code,
               reason=engine.get("outcome") or blockers[0].get("code")
               or (failure.get("first_error") or failure).get("step")
               or (None if code in ("PLANNED", "COMMITTED", "TRIAL_RESTORED") else code))
    if row["case_id"] and row["case_id"] not in cases:
        raise ValueError("unknown case_id")
    _stages(row, receipt, plan, source, engine)
    if "rollback" in meta:
        undo = meta["rollback"]
        outer = undo["evidence"]
        inner = outer.get("engine", outer)
        if not (code == "COMMITTED" and source.get("scope") == "complete_worktree"
                and receipt["session"] == undo["session"] and outer["instance"] == plan["instance"]
                and undo["code"] == outer["code"] == inner["code"] == "ROLLED_BACK"
                and undo["request_id"] == outer["request_id"] == inner["request_id"] != receipt["request_id"]
                and inner["target_request_id"] == receipt["request_id"] and inner["instance"] == engine["instance"]
                and undo["restored_revision"] == receipt["base_revision"]
                and undo["base_revision"] == receipt["revision"] and inner["epoch"] == engine["epoch"] + 1
                and undo["revision"] == outer["epoch"] == receipt["revision"] + 1):
            raise ValueError("unrelated rollback")
        if "workload" in plan:
            from vllm_ascend_hotreload.managed.workload import confirmed, previous_output
            if not confirmed(plan["workload"], inner, "rollback", plan["topology"].get("dp", 1),
                             previous_output(receipt, "apply")):
                raise ValueError("incomplete rollback workload evidence")
        if verified(inner, plan, "rollback", engine):
            row["restored"] = True
    if meta.get("full_restart") is True:
        row["no_full_restart"] = False
    row["validated"] = all(row.get(k) is True for k in ("executed", "hit", "accuracy", "restored", "no_full_restart"))
    if row["scope"] == "full_pr":
        case = cases[row["case_id"]]
        if (meta["base"] != case["base"] or meta["target"] != case["target"] or row["validated"] and (
                not row["recognized"] or source.get("scope") != "complete_worktree"
                or source["base_commit"] != case["base"] or source["excluded_files"] != 0
                or meta["target_snapshot"] != source["snapshot"]
                or case.get("target_snapshot") != source["snapshot"]
                or sorted(f["path"] for f in source["files"]) != sorted(case["files"]))):
            raise ValueError("full PR provenance mismatch")
    elif row["scope"] == "compatible_patch":
        case = cases[row["case_id"]]
        compatible = case.get("compatible")
        if (not compatible or meta.get("patch_sha256") != compatible["patch_sha256"]
                or meta.get("compatible_base") != compatible["label"]
                or sorted(case["files"]) != sorted(f["path"] for f in compatible["files"])
                or (row["validated"] and (not row["recognized"] or source.get("scope") != "complete_worktree"
                                          or source["excluded_files"] != 0 or source["files"] != compatible["files"]))):
            raise ValueError("compatible patch provenance mismatch")
    elif row["scope"] != "minimal":
        raise ValueError("expected scope minimal, compatible_patch or full_pr")
    if "stability_limits" in meta:
        limits = meta["stability_limits"]
        if (set(limits) != {"rss_kb", "fds", "allocated", "reserved"}
                or any(type(v) is not int for v in limits.values())):
            raise ValueError("integer stability_limits required for rss_kb, fds, allocated and reserved")
        identity = digest([limits, receipt.get("session"), plan.get("plan_id")])
        series = prior.get("stability", dict(id=identity, rounds=0, complete=True, growth=dict.fromkeys(limits, 0)))
        if series["id"] != identity:
            raise ValueError("stability runs require the same session, plan and limits")
        series["rounds"] += 1
        series["complete"] &= row["validated"]
        for phase in (engine, engine.get("restoration")):
            delta = phase.get("resource_delta", {}) if isinstance(phase, dict) else {}
            if all(type(delta.get(k)) is int for k in limits):
                for k in limits:
                    series["growth"][k] += delta[k]
            else:
                series["complete"] = False
        series["within_limits"] = (all(series["growth"][k] <= limits[k] for k in limits)
                                    if series["complete"] and series["rounds"] >= 10 else None)
        row["stability"] = series
    return row


def _summary_rows(rows):
    counts = {}
    for key in METRICS:
        passed = sum(r[key] is True for r in rows)
        known = sum(r[key] is not None for r in rows)
        counts[key] = dict(passed=passed, failed=known-passed, known=known, unknown=len(rows)-known,
                           rate=passed/known if known else None)
    npus = [r for r in rows if r["device"] == "npu" and r["tier"] in PHYSICAL]
    hours = sum(r["device_seconds"] for r in npus) / 3600 if all(r["device_seconds"] for r in npus) else None
    conclusions = sum(r["validated"] and r.get("performance") in ("IMPROVEMENT", "REGRESSION") for r in npus)
    stability = [r["stability"]["within_limits"] for r in rows if "stability" in r]
    full = {r["case_id"] for r in rows if r["scope"] == "full_pr"}
    return dict(tasks=len(rows), metrics=counts, performance=Counter(r.get("performance") or "unknown" for r in rows),
                full_pr=dict(represented=len(full), verified=len(_verified_prs(rows))),
                stability=dict(tested=len(stability), passed=stability.count(True), unknown=stability.count(None)),
                npu_hours=hours, conclusions=conclusions, conclusions_per_npu_hour=conclusions/hours if hours else None)


def _verified_prs(rows):
    return {r["case_id"] for r in rows if r["scope"] == "full_pr" and r["validated"] and r["tier"] in PHYSICAL}


def report(records=(), context=None):
    catalog = [case for path in sorted(CASES.glob("*.json")) for case in read(path)]
    cases = {case["id"]: case for case in catalog}
    if not cases or len(cases) != len(catalog) or len({(c["repo"], c["pr"]) for c in catalog}) != len(cases):
        raise ValueError("empty or duplicate PR inventory")
    tasks, seen = {}, {}
    for item in records:
        receipt = item.get("receipt", item)
        meta = {**(context or {}), **({k: v for k, v in item.items() if k != "receipt"} if "receipt" in item else {})}
        event = (receipt.get("session"), receipt.get("request_id") or receipt.get("plan_id"))
        task = meta.get("task_id") or ("/".join(event) if all(event) else None)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task_id or a session-bound receipt is required")
        token = digest({k: v for k, v in receipt.items() if k not in ("replayed", "seconds")})
        key = event if all(event) else (task, token)
        if key in seen:
            if seen[key] != (task, token, meta):
                raise ValueError("conflicting duplicate receipt")
            continue
        seen[key] = (task, token, meta)
        row = _task(meta, receipt, cases, tasks.get(task, {}))
        seconds = meta.get("device_seconds")
        if seconds is not None and (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("device_seconds must be positive")
        if task in tasks:
            prior = tasks[task]
            fields = ("case_id", "scope", "tier", "device", "devices", "nodes", "model", "topology", "graph")
            if ("stability" in row) != ("stability" in prior) or any(row[k] != prior[k] for k in fields):
                raise ValueError("use distinct task_id values for different deployments")
            seconds = seconds + prior["device_seconds"] if seconds and prior["device_seconds"] else None
        row["device_seconds"] = seconds
        tasks[task] = row

    groups = defaultdict(lambda: defaultdict(list))
    passed = _verified_prs(tasks.values())
    for row in tasks.values():
        for field in ("tier", "device", "scope", "levels", "model", "optimization", "graph", "topology", "reason"):
            if field == "reason" and not row[field]:
                continue
            for key in (row[field] if field == "levels" else [row[field]]) or ["unknown"]:
                if isinstance(key, dict):
                    key = json.dumps(key, sort_keys=True, separators=(",", ":"))
                groups[field][key or "unknown"].append(row)
    inventory = dict(total=len(cases), status=Counter(c["status"] for c in cases.values()),
                     compatible_patches=sorted({r["case_id"] for r in tasks.values()
                                                if r["scope"] == "compatible_patch" and r["validated"]
                                                and r["tier"] in PHYSICAL}),
                     by_level={level: sum(level in c["levels"] for c in cases.values()) for level in LEVELS},
                     verified_by_level={level: sum(level in cases[k]["levels"] for k in passed) for level in LEVELS},
                     verified=sorted(passed), unverified=sorted(set(cases)-passed),
                     verified_fraction=len(passed)/len(cases) if cases else None)
    return dict(historical_pr=inventory, tasks=tasks, overall=_summary_rows(list(tasks.values())),
                by={field: {k: _summary_rows(v) for k, v in buckets.items()} for field, buckets in groups.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--context", default="{}", help="JSON metadata shared by input receipts")
    args = parser.parse_args(argv)
    try:
        result = report((row for path in args.paths for row in read(path)), decode(args.context))
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError, Rejected) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

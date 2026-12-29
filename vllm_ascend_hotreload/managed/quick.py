"""Edit a serving engine's isolated sources, try the diff, keep it or undo it."""

import asyncio
import json
from pathlib import Path
import re
import sys
import time
import uuid

from .cli import _JsonParser, launch, read_spec, request, serve_arguments
from .discovery import _candidates, discover
from .planner import Rejected

_ACTION = {"try": "trial", "reload": "apply", "rollback": "rollback"}
_SUCCESS = {"TRIAL_RESTORED", "COMMITTED", "ROLLED_BACK", "NOOP", "PLANNED", "DEPLOYMENTS",
            "PASS", "BASELINE_ESTABLISHED", "LAST_REPORT"}
_TRANSPORT = (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError)


def parse(argv):
    if not argv or argv == ["--json"]:
        return None
    parser = _JsonParser(prog="hr", description=__doc__, allow_abbrev=False,
                         epilog="Agent tools: diff, resolve, apply, commit, abort, status. "
                                "Use hr --protocol 2 verify --help or hr --protocol 2 rollback --help.")
    subs = parser.add_subparsers(dest="action", required=True)
    verify = subs.add_parser("verify", allow_abbrev=False, help="check the active service with LIGHT",
                             epilog="Select observations with --binding --execution --kernel --graph "
                                    "--ranks --resources --output. See hr --protocol 2 verify --help.")
    verify.add_argument("--target", help="required if more than one local controller exists")
    verify.add_argument("--last", action="store_true", help="read only the last completed verification report")
    verify.add_argument("--full", action="store_true", help="include detailed evidence, still LIGHT")
    verify.add_argument("--json", action="store_true", help="JSON is the default")
    start = subs.add_parser("serve", allow_abbrev=False, help="start native vLLM with an edit workspace",
                            usage="hr serve [--name NAME] [--workspace DIR] [options] -- vllm serve MODEL ...")
    serve_arguments(start, quick=True)
    for name, help_text in (("try", "validate edits and restore the baseline, with optional timing"),
                            ("reload", "keep edits or apply a verified trial"),
                            ("rollback", "undo the last runtime update, leaving source files intact")):
        sub = subs.add_parser(name, allow_abbrev=False, help=help_text)
        sub.add_argument("--target", help="required if more than one local controller exists")
        sub.add_argument("--request-id", help="reuse for retries within the same session")
        sub.add_argument("--session", help="pin the service launch for safe retries")
        sub.add_argument("--expected-revision", type=int)
        sub.add_argument("--max-level", choices=tuple(f"L{i}" for i in range(7)),
                         help="upper bound on the inferred plan, default L4. Does not authorize restart")
        sub.add_argument("--full", action="store_true", help="include the complete controller receipt")
        sub.add_argument("--json", action="store_true", help="JSON is the default")
        if name != "rollback":
            inputs = sub.add_mutually_exclusive_group()
            inputs.add_argument("--spec", type=Path, help="desired settings, code or kernels as JSON (file or -)")
            sub.add_argument("--workload", type=Path, help="deterministic token batch for coverage and timing (JSON file or -)")
            sub.add_argument("--logprob-ref", type=Path, help="frozen teacher-forced reference (JSON file or -)")
        if name == "try":
            from ..live.coverage import MODES
            sub.add_argument("--coverage", choices=MODES,
                             help="L0 entry counts by phase, plus changed statements and branches for diff")
            sub.add_argument("--benchmark", type=int, choices=(0, *range(3, 16)),
                             default=0, help="optional benchmark samples per phase (default 0)")
        if name == "reload":
            inputs.add_argument("--trial", help="apply a verified trial if its inputs still match")
            sub.add_argument("--dry-run", action="store_true", help="plan the diff without changing the service")
            sub.add_argument("--require-gain", action="store_true", help="require a measured improvement")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.action == "serve":
        args.native = argv[split + 1:]
        if not args.native or any(v == "" for v in (args.workspace, args.native_dir, args.name)):
            parser.error("expected -- vllm serve MODEL ...")
    elif split != len(argv) or any(getattr(args, k, None) == "" for k in ("target", "trial", "session", "request_id")):
        parser.error("unexpected or empty option")
    elif args.action == "reload" and ((args.require_gain and not args.trial)
                                     or (args.dry_run and (args.trial or args.request_id))):
        parser.error("unexpected options")
    if args.action == "try" and args.coverage and not args.workload:
        parser.error("--coverage requires --workload")
    if args.action in ("try", "reload"):
        files = (args.spec, args.workload, args.logprob_ref)
        if files.count(Path("-")) > 1:
            parser.error("only one JSON input can use stdin")
        if getattr(args, "trial", None) and (args.workload or args.logprob_ref):
            parser.error("a verified trial already freezes its validation inputs")
    return args


def _schedule_result(out, engine):
    """The old reference and an approved cold target can legitimately differ."""
    policy = engine.get("policy")
    if policy not in ("approved-cold-target", "unchanged", "restore-startup"):
        return
    if "reference_status" in engine:
        out["reference_status"] = engine["reference_status"]
    match = out.pop("matches_reference", None)
    if type(match) is bool:
        out["matches_baseline"] = match
    if policy == "approved-cold-target":
        out["validation"] = "cold_target"
        pin = engine.get("reference_pin")
        if isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin):
            out["reference_pin"] = pin
            if out["code"] in ("TRIAL_RESTORED", "COMMITTED"):
                out["canary_match"] = True
    else:
        out["validation"] = "startup" if policy == "restore-startup" else "unchanged_baseline"
        if type(match) is bool:
            out["canary_match"] = match
    restored = (engine.get("restoration") or {}).get("after") or engine.get("restored")
    observed = {}
    for phase, sample in (("before", engine.get("before")), ("after", engine.get("after")),
                          ("restored", restored)):
        if not sample:
            continue
        cores = sample.get("per_core_metrics") or [sample.get("metrics") or {}]
        peaks = {k: [m[k] for m in cores] for k in ("peak_active_reqs", "peak_scheduled_tokens",
                                                    "peak_contended_prefill_tokens")
                 if all(type(m.get(k)) is int for m in cores)}
        if peaks:
            observed[phase] = peaks
    if observed:
        out["observed"] = observed


def compact(reply):
    out = {k: reply[k] for k in ("code", "request_id", "revision", "base_revision", "replayed",
                                 "trial_id", "baseline_restored", "performance", "reason", "next_action",
                                 "blockers", "blocked_settings", "snapshot", "failure_at", "restored_revision")
           if k in reply}
    plan = reply if reply["code"] == "PLANNED" else reply.get("plan") or {}
    source = plan.get("source") or reply.get("source") or {}
    if isinstance(source.get("definitions"), list):
        out["changed"] = [d["module"] + "." + d["qualname"] for d in source["definitions"]]
    elif source.get("qualname"):
        out["changed"] = [source["module"] + "." + source["qualname"]]
    if source.get("snapshot"):
        out["snapshot"] = source["snapshot"]
    if source.get("changes"):
        out.update(changes=source["changes"], launches=source["launches"])
        out["changed"] = [row["symbol"] for row in source["changes"] if row["operation"] != "observe"]
        if reply["code"] == "PLANNED":
            out["dependencies"] = source["dependencies"]
    if source.get("blockers"):
        out["blockers"] = [{k: v for k, v in item.items() if k != "processes"}
                           for item in source["blockers"][:8]]
        if len(source["blockers"]) > 8:
            out["blocker_count"] = len(source["blockers"])
    if isinstance(source.get("next_action"), str):
        out["hint"] = source["next_action"]
    runtime = plan.get("runtime") or {}
    if runtime.get("levels"):
        out["levels"] = runtime["levels"]
        out["route"] = ("graph_recapture" if runtime.get("recapture") else
                        "native_load" if "L3" in out["levels"] else
                        "jit_rebuild" if "L1" in out["levels"] else "in_place")
    if source.get("scope") == "native_artifact":
        out["artifact"] = {k: source[k] for k in ("site", "abi", "sha256")}
    if source.get("artifacts"):
        out["artifacts"] = {name: row["sha256"] for name, row in source["artifacts"].items()}
    if reply["code"] == "PLANNED":
        out.update(affected=len(plan["modify"]), recapture=bool(runtime.get("recapture")),
                   invalidate_prefix_cache=plan["invalidate_prefix_cache"])
    evidence = reply.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    state = engine.get("trial_buffers")
    if state and state.get("events"):
        fields = state["events"][0].get("fields", ())
        out["trial_buffers"] = {"fields": [r["field"] for r in fields],
                                "bytes": sum(r["bytes"] for r in fields),
                                "verified": state.get("verified") is True}
    if engine.get("verification"):
        out["verification"] = {k: engine["verification"].get(k) for k in
                               ("version", "mode", "scope", "status", "candidate", "recovery", "plan_id",
                                "first_failure", "clean", "active_version")}
    elif plan.get("verification") and reply["code"] == "PLANNED":
        out["verification"] = plan["verification"]
    if engine.get("outcome"):
        out["outcome"] = engine["outcome"]
    if engine.get("workload"):
        checks = engine["workload"]
        out["workload"] = {"id": checks.get("id"), "matched": {
            k: item.get("matched") for k, item in checks.items() if isinstance(item, dict)}}
    if engine.get("logprob"):
        out["reference_checks"] = {stage: row.get("passed") for stage, row in engine["logprob"].items()}
    before, after = engine.get("before"), engine.get("after")
    if isinstance(before, dict) and isinstance(after, dict) and "sample_scores" in after:
        out["matches_before"] = {k: before[k] == after[k] for k in ("tokens", "sample_scores", "logits")
                                 if k in before and k in after}
    if (isinstance(engine.get("restoration"), dict)
            and engine["restoration"].get("before_source") == "trial_unwrapped"):
        out["reused_unwrapped"] = True
    if "executor_fence_s" in engine:
        out["executor_fence_s"] = round(engine["executor_fence_s"], 4)
    if engine.get("resource_delta"):
        out["resource_delta"] = engine["resource_delta"]
    if engine.get("timings"):
        fields = ("prepare", "install", "rebuild", "seal", "collect", "commit")
        timings = engine["timings"]
        if any(field in timings for field in fields):
            out["update_s"] = round(sum(timings.get(k, 0) for k in fields), 5)
    for record in (engine, evidence):
        for key in ("reason", "failure_at", "baseline_restored", "limit_difference", "matches_reference"):
            if key in record:
                out.setdefault(key, record[key])
    if reply["code"] == "RECOVERY_REQUIRED":
        if out.get("verification"):
            from ..verifier.session import unconfirmed
            unconfirmed(out["verification"], "controller could not verify publication or recovery")
        out.pop("baseline_restored", None)
        out["next_action"] = ["hr"]
    elif reply["code"] in ("COMMITTED", "ROLLED_BACK"):
        out.pop("baseline_restored", None)
    validation = engine.get("validation") or {}
    if validation.get("basis"):
        out["validation"] = validation["basis"]
        key = "matches_target" if validation["basis"] == "cold_target" else "matches_baseline"
        if isinstance(validation.get(key), bool):
            out["canary_match"] = validation[key]
    _schedule_result(out, engine)
    if runtime.get("kind") in ("python", "native", "triton") and plan.get("modify"):
        from ..live.family import evidence_groups
        for role, (count, targets) in evidence_groups(plan).items():
            stats = [(w.get("active") or {}).get("stats") or {} for w in engine.get(role, [])]
            hits = [row.get("member_calls", [row.get("calls", 0)]) for row in stats]
            if not hits or not all(all(type(v) is int and v >= 0 for v in values) for values in hits):
                continue
            coverage = out.setdefault("coverage", {"calls": 0})
            coverage[role] = count
            coverage["hit_" + role] = sum(len(v) == targets and min(v, default=0) > 0 for v in hits)
            coverage["calls"] += sum(map(sum, hits))
            if role == "engines":
                continue
            if runtime.get("recapture"):
                out["coverage"]["capture_calls"] = sum(s.get("capture_calls", 0) for s in stats)
                graphs = [w.get("graph", {}) for w in engine.get(role, [])]
                if graphs and all(g.get("descriptors") for g in graphs):
                    coverage["graph_programs"] = sum(len(g["descriptors"]) for g in graphs)
                    coverage["replayed_programs"] = sum(
                        sum(g.get("replays", {}).get(key, 0) > 0 for key in g["descriptors"]) for g in graphs)
            if stats[0].get("rebuilt_chain"):
                out["rebuilt_chain"] = stats[0]["rebuilt_chain"]
            if "joint" in stats[0]:
                for field in ("rebound_references", "invalidated_caches", "compiled_programs"):
                    value = sum(s.get("joint", {}).get(field, 0) for s in stats)
                    if value:
                        coverage[field] = value
                if source.get("executor_sites"):
                    coverage["executor_calls"] = {
                        path: [s.get("joint", {}).get("helpers", {}).get(path + "@executor", 0) for s in stats]
                        for path in source["executor_sites"]}
                if runtime.get("capture_owners"):
                    coverage["capture_owners"] = runtime["capture_owners"]
                if source.get("parameters"):
                    out["coverage"]["parameters"] = [s["joint"]["parameters"] for s in stats]
                out["coverage"]["launches"] = {
                    name: [s.get("joint", {}).get("launches", {}).get(name, 0) for s in stats]
                    for name in source.get("launches", [])}
                if source.get("artifacts"):
                    memory = [w.get("memory", {}) for w in engine.get(role, [])]
                    if memory and all("extension_slots_free" in m for m in memory):
                        coverage["min_extension_slots_free"] = min(m["extension_slots_free"] for m in memory)
                    coverage["native_calls"] = {
                        name: [s.get("joint", {}).get("helpers", {}).get(name, 0) for s in stats]
                        for name in source["artifacts"]}
                if source.get("private_methods"):
                    coverage["private_calls"] = {
                        name: [s.get("joint", {}).get("helpers", {}).get(name, 0) for s in stats]
                        for name in source["private_methods"]}
                    coverage["checkpoint_bytes"] = [
                        sum(r["nbytes"] for r in s.get("joint", {}).get("cpu_mirrors", [])) for s in stats]
                out["coverage"]["retired_calls"] = sum(s.get("joint", {}).get("retired_calls", 0) for s in stats)
                reused = [s.get("joint", {}).get("reused_jit", []) for s in stats]
                if any(reused):
                    coverage["reused_jit"] = reused
    if "phase_coverage" in engine:
        from ..live.coverage import checked, summary
        phases = checked(engine, plan)
        out.setdefault("coverage", {})["by_phase"] = summary(phases)
        if "diff_coverage" in engine:
            from ..live.diff_coverage import summary as diff_summary
            out["coverage"]["diff"] = diff_summary(engine, plan, phases)
    if isinstance(engine.get("benchmark"), dict) and "performance" in out:
        runs = engine["benchmark"]
        medians = {k: runs[k]["summary"]["tokens_s"]["median"]
                   for k in ("before", "candidate", "restored") if k in runs and "summary" in runs[k]}
        if len(medians) == 3:
            out["performance"] = {**out["performance"], "tokens_s": medians}
    return out


def _actions(result, status):
    """Only return commands whose preconditions can be bound to this service."""
    if result.get("replayed"):
        result["current_revision"] = status.get("revision")
        if status.get("revision") != result.get("revision"):
            result["next_action"] = ["hr"]
            return
    options = ["--target", result["target"], "--session", result["session"]]
    code = result["code"]
    if code in ("IN_PROGRESS", "RECOVERY_REQUIRED", "UNAVAILABLE") and result.get("request_id"):
        result["receipt"] = ["ascend-hotreload", *options, "receipt", "--request-id", result["request_id"], "--json"]
    if code in ("IN_PROGRESS", "RECOVERY_REQUIRED", "BUSY", "STARTING", "STALE_SESSION", "STALE_REVISION"):
        result["next_action"] = ["hr"]
    elif (code == "ACTIVE_REVISION" and type(status.get("revision")) is int
          and not any(m.get("rollback_depth") == 0 for m in status.get("frontends", ()))):
        result["undo"] = ["hr", "rollback", *options, "--expected-revision", str(status["revision"])]
    elif code in ("TRIAL_RESTORED", "COMMITTED") and type(result.get("revision")) is int:
        options.extend(["--expected-revision", str(result["revision"])])
        if code == "COMMITTED":
            result["undo"] = ["hr", "rollback", *options]
        else:
            result["apply"] = ["hr", "reload", "--trial", result["trial_id"], *options]


async def execute(args):
    target = args.target
    if not target:
        names = [p.parent.name for p in _candidates("")]
        if len(names) != 1:
            return {"code": "AMBIGUOUS_TARGET" if names else "NO_TARGET", "targets": names,
                    "hint": "use --target NAME" if names else "start hr serve"}
        target = names[0]
    if args.action == "verify":
        # No status, workspace, plan, request journal or routing via a write RPC.
        action = "verify-last" if args.last else "verify-active"
        return {"target": target, **await request(target, action, detail=args.full)}
    status = await request(target, "status")
    if not status.get("session"):
        return {"code": status.get("code", "UNAVAILABLE"), "target": target}
    session = args.session or status["session"]
    if session != status["session"]:
        return {"code": "STALE_SESSION", "target": target, "session": status["session"], "next_action": ["hr"]}
    meta = {"target": target, "session": session, "request_id": args.request_id}
    fields = {"session": session, "request_id": args.request_id, "on_busy": "refuse"}
    action = _ACTION[args.action]
    if getattr(args, "dry_run", False):
        action = "plan"
        meta.pop("request_id")
        fields = {"session": session}
    if args.expected_revision is not None:
        fields["expected_revision"] = args.expected_revision
    if args.max_level is not None:
        fields["max_level"] = args.max_level
    if args.action == "reload" and args.trial:
        fields["trial_id"] = args.trial
        if args.require_gain:
            fields["require_gain"] = True
    elif getattr(args, "spec", None) is not None:
        fields["desired"] = read_spec(args.spec)
    elif args.action != "rollback":
        if not status.get("workspace"):
            return {**meta, "code": "WORKSPACE_NOT_ENROLLED", "hint": "start hr serve"}
        fields["worktree"] = status["workspace"]
        fields["auto_resolve" if status.get("auto_resolve") else "restart_equivalent"] = True
    if args.action in ("try", "reload"):
        if args.workload:
            from .workload import validate
            fields["workload"] = read_spec(args.workload)
            validate(fields["workload"])
        if args.logprob_ref:
            from .reference import validate
            fields["logprob_ref"] = read_spec(args.logprob_ref)
            validate(fields["logprob_ref"])
    if args.action == "try":
        if args.coverage:
            fields["coverage"] = args.coverage
        fields["benchmark"] = args.benchmark
    try:
        reply = await request(target, action, **fields)
    except _TRANSPORT as exc:
        # Losing an acknowledgment does not establish whether a write happened.
        # Preserve both identifiers. Never retry against a new launch.
        reply = {"code": "UNAVAILABLE", "reason": str(exc) or type(exc).__name__}
    result = {**meta, **(reply if args.full else compact(reply))}
    if not args.full:
        _actions(result, status)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    from vllm_ascend_hotreload.tools import cli as tools_cli
    if tools_cli.selected(argv):
        return tools_cli.main(argv)
    # Keep the upstream explicitly configured, offline CLI disjoint from
    # live observations. Never treat its arguments as an inference request.
    if argv[:1] == ["verify"] and any(v.split("=", 1)[0] == "--config" for v in argv[1:]):
        from ..verifier.full.runner import main as offline
        return offline(argv[1:])
    args = parse(argv)
    start = time.monotonic()
    try:
        if args is None:
            result = asyncio.run(discover())
        elif args.action == "serve":
            return asyncio.run(launch(args, quick=True))
        else:
            if args.action != "verify":
                args.request_id = args.request_id or uuid.uuid4().hex
            result = asyncio.run(execute(args))
    except (OSError, ValueError, Rejected, asyncio.TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError) as exc:
        code = "INVALID_INPUT" if isinstance(exc, ValueError) else "UNAVAILABLE"
        result = {"code": getattr(exc, "code", code), "reason": str(exc) or type(exc).__name__}
        if args is not None and args.action not in ("serve", "verify") and not getattr(args, "dry_run", False):
            result["request_id"] = args.request_id
    result["seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result["code"] in _SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())

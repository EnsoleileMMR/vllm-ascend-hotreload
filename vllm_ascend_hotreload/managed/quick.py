"""Edit a serving engine's isolated sources, try the diff, keep it or undo it."""

import asyncio
import json
import os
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
            "EVALUATED_RESTORED", "PASS", "BASELINE_ESTABLISHED", "LAST_REPORT"}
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
    inspect = subs.add_parser("inspect", allow_abbrev=False, help="query live sites without planning an update")
    inspect.add_argument("--target")
    inspect.add_argument("--session")
    inspect.add_argument("--prefix", default="")
    inspect.add_argument("--after", default="")
    inspect.add_argument("--resources", action="store_true", help="include Worker memory, programs and graphs")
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
            inputs.add_argument("--runtime-spec", type=Path, help="agent: direct runtime change JSON, skip diff inference")
            inputs.add_argument("--worker-hook", type=Path, help="agent: trusted local build(worker, owner, original) for --site")
            inputs.add_argument("--file", action="append", help="agent: select tracked Python files (repeatable)")
            inputs.add_argument("--joint", action="store_true", help="agent: link the complete change and live callers")
            scope = sub.add_mutually_exclusive_group()
            scope.add_argument("--site", help="agent: target a matching live receiver")
            scope.add_argument("--all-matches", action="store_true", help="agent: all matching model receivers")
            sub.add_argument("--workload", type=Path, help="deterministic token batch for coverage and timing (JSON file or -)")
            sub.add_argument("--logprob-ref", type=Path, help="frozen teacher-forced reference (JSON file or -)")
        if name == "try":
            sub.add_argument("--compare-only", action="store_true",
                             help="agent: compare supplemental branch outputs in a non-promotable trial")
            sub.add_argument("--graph-scope", choices=("auto", "rebuild"), default="auto",
                             help="agent: recapture on rollback instead of retaining the baseline graph")
            sub.add_argument("--keep-on-success", action="store_true",
                             help="with -- COMMAND, keep the candidate only on exit code 0")
            from ..live.coverage import MODES
            sub.add_argument("--coverage", choices=MODES,
                             help="L0 entry counts by phase, plus changed statements and branches for diff")
            sub.add_argument("--benchmark", type=int, choices=(0, *range(3, 16)),
                             default=0, help="optional benchmark samples per phase (default 0)")
        if name == "reload":
            inputs.add_argument("--worker-action", type=Path,
                                help="agent: run trusted run(worker, tools) on drained Workers, without automatic undo")
            inputs.add_argument("--agent-action", choices=("update", "restart"),
                                help="agent: run a deployment command locally after --, outside HR transactions")
            inputs.add_argument("--trial", help="apply a verified trial if its inputs still match")
            sub.add_argument("--dry-run", action="store_true", help="plan the diff without changing the service")
            sub.add_argument("--require-gain", action="store_true", help="require a measured improvement")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.action == "inspect":
        if split != len(argv):
            parser.error("inspect does not accept a command")
        return args
    if args.action == "serve":
        args.native = argv[split + 1:]
        if not args.native or any(v == "" for v in (args.workspace, args.native_dir, args.name)):
            parser.error("expected -- vllm serve MODEL ...")
    elif getattr(args, "agent_action", None):
        args.command = argv[split + 1:]
        if (not args.command or not args.command[0] or args.dry_run or args.require_gain or args.max_level
                or args.workload or args.logprob_ref or args.request_id or args.site is not None or args.all_matches
                or args.target == "" or args.session == ""):
            parser.error("external action requires a command and cannot take transaction options")
    elif args.action == "try" and (split != len(argv) or args.keep_on_success):
        args.command = argv[split + 1:]
        if (args.compare_only or args.graph_scope != "auto" or not args.command or not args.command[0]
                or args.benchmark not in (0, None)
                or "" in (args.target, args.session, args.request_id)):
            parser.error("expected hr try [--keep-on-success] -- COMMAND without internal benchmarks")
    elif split != len(argv) or any(getattr(args, k, None) == "" for k in ("target", "trial", "session", "request_id")):
        parser.error("unexpected or empty option")
    elif args.action == "reload" and ((args.require_gain and not args.trial)
                                     or (args.dry_run and (args.trial or args.request_id))):
        parser.error("unexpected options")
    if getattr(args, "compare_only", False):
        if (args.benchmark not in (None, 0) or args.workload or args.logprob_ref or args.spec
                or args.file or args.site or args.all_matches or args.runtime_spec):
            parser.error("--compare-only requires an isolated full-worktree trial without benchmark")
        args.benchmark = 0
    if args.action == "try" and args.coverage and not args.workload:
        parser.error("--coverage requires --workload")
    if args.action in ("try", "reload"):
        if getattr(args, "worker_action", None) and (
                args.dry_run or args.workload or args.logprob_ref or args.site or args.all_matches or args.max_level):
            parser.error("--worker-action runs an independent script without managed planning options")
        if args.worker_hook and (not args.site or not args.site.startswith(("runner.", "model."))):
            parser.error("--worker-hook requires a Worker --site from hr inspect")
        if (args.site is not None or args.all_matches) and (
                args.spec or args.runtime_spec or args.joint or getattr(args, "trial", None)
                or args.site == "" or (args.site and len(args.file or []) > 1)):
            parser.error("invalid receiver selection")
        files = (args.spec, args.runtime_spec, args.workload, args.logprob_ref)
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


def _recorded_programs(workers, stats, owners):
    """Count distinct graph programs per symbol. Never credit warmup or an unknown bucket."""
    from ..live.graph_runtime import capture_keys
    joints = [s.get("joint") or {} for s in stats]
    names = set().union(*(j.get("in_graph", ()) for j in joints))
    if not names or not all(w.get("graph", {}).get("descriptors") for w in workers):
        return {}
    try:
        scopes = [capture_keys(w["graph"], owners) for w in workers]
    except (KeyError, TypeError, ValueError):
        # A partial failure receipt must not hide the original error.
        return {}
    from ..live.branch_calls import unselected
    from ..live.paths import recording_scope
    try:
        paths = [recording_scope(j, labels, w["graph"]["rebuilds"], skipped=unselected(j))
                 if j.get("paths") else {}
                 for j, labels, w in zip(joints, scopes, workers)]
    except (KeyError, TypeError, ValueError):
        return {}
    return {name: {"expected": sum(len(p.get(name, keys)) for p, keys in zip(paths, scopes)),
                   "hit": sum(j.get("recordings", {}).get(k, {}).get(name, 0) > 0
                              for j, labels in zip(joints, scopes) for k in labels)}
        for name in sorted(names)}


def _path_details(coverage, stats, recorded):
    """Separate graph, post-install eager and private direct verification."""
    joints = [s.get("joint", {}) for s in stats]
    paths = [j.get("paths") or {} for j in joints]
    if not any(paths):
        return
    coverage["path_basis"] = [p.get("basis", "warmup" if p else "strict") for p in paths]
    isolated = {}
    for name in recorded:
        rows = [sorted(int(k) for k, v in p.get("boundaries", {}).items() if name in v["after"])
                for p in paths]
        if any(rows):
            isolated[name] = rows
    if isolated:
        coverage["operator_probe_rows"] = isolated
    eager = {name: [j.get("eager_launches", {}).get(name, 0) for j in joints]
             for name, counts in recorded.items() if counts["expected"] == 0}
    if any(any(v) for v in eager.values()):
        coverage["eager_launches"] = {k: v for k, v in eager.items() if any(v)}


def _retired_programs(rows, tx, retiring):
    """Report just the candidate, not unrelated releases at the same safe point."""
    from collections import Counter
    if not (tx or retiring):
        return None
    observed = [(w.get("rank"), r) for w in rows if (r := w["programs"].get("retired"))]
    if retiring:
        # The rollback RPC is a different transaction. Match exactly the
        # Workers observed owning the outgoing version before the switch.
        tx = tx or retiring[0]["tx"]
        expected = {r["rank"] for r in retiring}
        if (not tx or any(r["tx"] != tx for r in retiring) or len(observed) != len(expected)
                or {rank for rank, _ in observed} != expected):
            return {"private_status": "unconfirmed"}
    if not observed:
        return None
    retired = [r for _, r in observed]
    if any(r["tx"] != tx or sum(r["opened"].values()) != sum(r["closed"].values()) + sum(r["pending"].values())
           for r in retired):
        return {"private_status": "unconfirmed"}
    summary = {"workers": len(retired)}
    for key in ("opened", "closed", "pending", "framework_managed"):
        counts = Counter()
        for row in retired:
            counts.update(row[key])
        if counts:
            summary[key] = dict(counts)
    summary["pending_code_bytes"] = sum(r["pending_code_bytes"] for r in retired)
    summary["pending_unknown"] = sum(r["pending_unknown"] for r in retired)
    summary["private_status"] = ("pending" if summary.get("pending") else
                                 "released" if summary.get("opened") else "no_private_programs")
    return summary


def _device_programs(engine, *, rollback=False):
    from collections import Counter
    final = engine.get("restoration") or engine
    rows = (final.get("aborted") or {}).get("worker") or final.get("workers") or []
    states = [w.get("programs") for w in rows]
    if not states or not all(states) or not any(s["opened"] or s["framework_managed"] for s in states):
        return {}
    result = {"workers": len(states)}
    for key in ("opened", "closed", "live", "pending", "framework_managed"):
        counts = Counter()
        for state in states:
            counts.update(state[key])
        if counts:
            result[key] = dict(counts)
    for key in ("active", "rollback", "graph_pinned", "device_code_bytes"):
        result[key] = sum(state[key] for state in states)
    for key in ("pending_code_bytes", "pending_unknown"):
        if result.get("pending") and all(key in state for state in states):
            result[key] = sum(state[key] for state in states)
    retiring = final.get("retiring") if rollback or final is not engine else None
    if retired := _retired_programs(rows, engine.get("activation_tx"), retiring):
        result["retired"] = retired
    phases = [engine] if final is engine else [engine, final]
    delta = [phase.get("resource_delta") or {} for phase in phases]
    if all("programs_opened" in row and "programs_closed" in row for row in delta):
        result["change"] = {key: sum(row["programs_" + key] for row in delta) for key in ("opened", "closed")}
    workers = engine.get("workers") or ()
    if workers and all(row.get("programs", {}).get("bindings") for row in workers):
        bindings = [p for w in workers for p in w["programs"]["bindings"]]
        observed = {"used": 0, "captured": 0, "listed": len(bindings), "omitted": 0}
        for worker in workers:
            state = worker["programs"]
            observed["omitted"] += state.get("omitted_bindings", 0)
            proof = state.get("evidence") or {}
            if "checked" in proof:
                observed["used"] += proof["used"]
                observed["captured"] += proof["captured"]
            else:
                observed["used"] += sum(p.get("verified_calls", 0) > 0 for p in state["bindings"])
                observed["captured"] += sum(p.get("recorded_calls", 0) > 0 for p in state["bindings"])
        result["observed"] = observed
    return result


def compact(reply):
    out = {k: reply[k] for k in ("code", "request_id", "revision", "base_revision", "replayed",
                                 "trial_id", "compare_only", "baseline_restored", "performance", "evaluation", "reason", "next_action",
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
        if source.get("withdrawn"):
            out["withdrawn"] = source["withdrawn"]
        if source.get("restored_bindings"):
            out["restored_bindings"] = source["restored_bindings"]
        if reply["code"] == "PLANNED":
            out["dependencies"] = source["dependencies"]
    if source.get("blockers"):
        out["blockers"] = [{k: v for k, v in item.items() if k != "processes"}
                           for item in source["blockers"][:8]]
        if len(source["blockers"]) > 8:
            out["blocker_count"] = len(source["blockers"])
    if isinstance(source.get("next_action"), str):
        out["hint"] = source["next_action"]
    if any(d.get("reason") == "NO_LIVE_RECEIVER" for item in source.get("blockers") or ()
           if isinstance(item, dict) for d in item.get("diagnostics") or () if isinstance(d, dict)):
        out["hint"] = "No live receiver found in the inspected scope."
    runtime = plan.get("runtime") or {}
    if runtime.get("levels"):
        out["levels"] = runtime["levels"]
        out["route"] = ("aot_recompile_and_capture" if "recompile_aot" in runtime.get("actions", ()) else
                        "graph_recapture" if runtime.get("recapture") else
                        "native_load" if "L3" in out["levels"] else
                        "jit_rebuild" if "L1" in out["levels"] else "in_place")
    if source.get("scope") == "native_artifact":
        out["artifact"] = {k: source[k] for k in ("site", "abi", "sha256")}
    if source.get("artifacts"):
        out["artifacts"] = {name: row["sha256"] for name, row in source["artifacts"].items()}
    if source.get("native_build"):
        out["native_build"] = source["native_build"]
    if reply.get("native_build_stats"):
        out["native_build_stats"] = reply["native_build_stats"]
    if reply["code"] == "PLANNED" and "modify" in plan:
        out.update(affected=len(plan["modify"]), recapture=bool(runtime.get("recapture")),
                   invalidate_prefix_cache=plan["invalidate_prefix_cache"])
    evidence = reply.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    if runtime.get("levels") and source.get("strategy"):
        out["update_scope"] = {
            "operator": source["strategy"],
            "graph": ("none" if not runtime.get("recapture") else
                      "retain_and_capture" if engine.get("trial_graphs") else
                      "auto" if reply["code"] == "PLANNED" else "recapture"),
        }
    if programs := _device_programs(engine, rollback=reply["code"] == "ROLLED_BACK"):
        out["device_programs"] = programs
    budget = engine.get("resource_budget")
    if budget and (budget["blocked"] or budget["pending"]):
        out["resource_budget"] = budget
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
    if engine.get("native_observation"):
        rows = engine["native_observation"]
        out["native_observation"] = rows
        absent = sorted({row["symbol"] for row in rows if not row["host_calls"]})
        if absent:
            out["unreached_native_entries"] = absent
            out["hint"] = "Host entry bound but not observed on all ranks. Check the workload and dispatch branch."
    if engine.get("first_wave"):
        out["runtime_input_hints"] = engine["first_wave"]
    if engine.get("reused_inputs"):
        out["reused_inputs"] = engine["reused_inputs"]
        out["attempts"] = 1
    if engine.get("operator_only"):
        out["operator_only"] = engine["operator_only"]
        out["workload_coverage"] = "PARTIAL" if (set(plan.get("spec", {}).get("targets", ()))
                                                   - set(engine["operator_only"])) else "OPERATOR_ONLY"
    if engine.get("unexercised"):
        out["unexercised"] = engine["unexercised"]
        out["workload_coverage"] = "NOT_HIT" if _dormant(engine) else "PARTIAL"
    if engine.get("retries"):
        out["attempts"] = 1 + len(engine["retries"])
        out["retries"] = []
        for row in engine["retries"]:
            retry = {k: row[k] for k in ("attempt", "outcome", "missing", "probe_rows", "seconds")}
            retry["baseline_restored"] = row["before"] == row["restored"]
            if programs := _device_programs(row):
                retry["device_programs"] = programs
            out["retries"].append(retry)
    if engine.get("branches"):
        from ..live.activation import SAMPLING_PROBES
        from ..live.branch_calls import summary
        branches = engine["branches"]
        out["branch_probes"] = {"prompt_lengths": branches["rows"], "matched": {
            k: branches[k] == branches.get("before") for k in ("after", "unwrapped", "restored") if k in branches}}
        if "limit" in branches:
            out["branch_probes"]["clipped_to"] = branches["limit"]
        out["branch_probes"].update({k: True for k in SAMPLING_PROBES if branches.get(k)})
        missed = engine.get("outcome") == "NOT_HIT" or bool(engine.get("unexercised"))
        if calls := summary(branches.get("execution", {}), missed=missed):
            out["branch_probes"]["triton"] = calls
    if engine.get("workload"):
        checks = engine["workload"]
        out["workload"] = {"id": checks.get("id"), "matched": {
            k: item.get("matched") for k, item in checks.items() if isinstance(item, dict)}}
    if engine.get("logprob"):
        out["reference_checks"] = {stage: row.get("passed") for stage, row in engine["logprob"].items()}
    before, after = engine.get("before"), engine.get("after")
    if expansion := engine.get("graph_expansion"):
        out["attempts"] = 2 + len(engine.get("retries", ()))
        out["graph_expansion"] = {
            "attempt": expansion["attempt"], "seconds": expansion["seconds"],
            "baseline_restored": expansion["before"] == expansion["restored"],
        }
    if change := engine.get("graph_transition"):
        reported = {"previous_shapes": change["previous"]["shapes"], "waves": change["waves"]}
        if engine.get("validation", {}).get("basis") == "cold_target" and not engine.get("graph_expansion"):
            reported["planned_from"] = "cold_target"
            out.setdefault("attempts", 1)
        if isinstance(after, dict) and after.get("replay"):
            reported["candidate_replay"] = after["replay"][0]
            if (isinstance(before, dict)
                    and len(before.get("waves", ())) == len(after.get("waves", ())) == len(change["waves"])):
                reported["changed_outputs"] = [wave for wave, a, b in zip(
                    change["waves"], before["waves"], after["waves"]) if a != b]
        out["graph_transition"] = reported
    if isinstance(before, dict) and isinstance(after, dict) and "sample_scores" in after:
        out["matches_before"] = {k: before[k] == after[k] for k in ("tokens", "sample_scores", "logits")
                                 if k in before and k in after}
    if (isinstance(engine.get("restoration"), dict)
            and engine["restoration"].get("before_source") == "trial_unwrapped"):
        out["reused_unwrapped"] = True
    if engine.get("graph_admission"):
        out["graph_admission"] = engine["graph_admission"]
    if engine.get("trial_graphs") and reply["code"] == "TRIAL_RESTORED":
        out["graph_rollback"] = "restored_original_graphs"
    if "executor_fence_s" in engine:
        out["executor_fence_s"] = round(engine["executor_fence_s"], 4)
    if engine.get("resource_delta"):
        delta = engine["resource_delta"]
        # Activation deltas are not the remaining balance after restore.
        if (reply.get("baseline_restored") is True and reply["code"] == "TRIAL_RESTORED"
                and not out.get("resource_budget") and isinstance(delta, dict)):
            delta = {key: value for key, value in delta.items() if value != 0}
        out["resource_delta"] = delta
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
            if any(s.get("receiver_type_sample") for s in stats):
                coverage.setdefault("receiver_type_sample", {})[role] = [
                    s.get("receiver_type_sample", {}) for s in stats]
            coverage[role] = count
            coverage["hit_" + role] = sum(len(v) == targets and min(v, default=0) > 0 for v in hits)
            coverage["calls"] += sum(map(sum, hits))
            if engine.get("operator_only") and role == "workers":
                checks = [s.get("device_checks", {}) for s in stats]
                isolated = sum(row["calls"] for group in checks for row in group.values())
                coverage["operator_calls"] = isolated
                coverage["calls"] -= isolated
                coverage["verified_workers"] = coverage["hit_workers"]
                coverage["hit_workers"] = sum(not group and len(v) == targets and min(v, default=0) > 0
                                              for group, v in zip(checks, hits))
                coverage["direct_rows"] = {k: r["operands"]["rows"] for k, r in checks[0].items()}
            if role == "engines":
                continue
            if runtime.get("recapture"):
                out["coverage"]["capture_calls"] = sum(s.get("capture_calls", 0) for s in stats)
                idle = [s.get("member_recordings", {}).get("inactive", {}) for s in stats]
                if any(idle):
                    coverage["inactive_graph_receivers"] = [len(group) for group in idle]
                    coverage["inactive_examples"] = sorted(set().union(*idle))[:4]
                    warm = [len(s.get("member_recordings", {}).get("warmup_only", ())) for s in stats]
                    if any(warm):
                        coverage["warmup_only_graph_receivers"] = warm
                    out["workload_coverage"] = "PARTIAL"
                if stats and all(s.get("aot") for s in stats):
                    proofs = [s["aot"] for s in stats]
                    # Compiled members are inlined at trace time. Report their
                    # compiler events separately from real device capture calls.
                    coverage["compiler_inlines"] = coverage.pop("calls")
                    coverage["capture_calls"] = sum(sum(p["recordings"].values()) for p in proofs)
                    coverage["fresh_aot_workers"] = sum(p["fresh"] and p["bound"] for p in proofs)
                    coverage["aot_warmups"] = [p["warmups"] for p in proofs]
                if any(s.get("driver_calls") for s in stats):
                    coverage["capture_driver_calls"] = [s.get("driver_calls", 0) for s in stats]
                    controls = [s.get("joint", {}).get("driver_helpers", {}) for s in stats]
                    if any(controls):
                        coverage["capture_driver_helpers"] = controls
                graphs = [w.get("graph", {}) for w in engine.get(role, [])]
                if graphs and all("capture_queue" in g for g in graphs):
                    coverage["capture_queue"] = [g["capture_queue"] for g in graphs]
                if graphs and all(g.get("descriptors") for g in graphs):
                    from ..live.graph_runtime import dispatch_summary
                    if dispatch := dispatch_summary(graphs):
                        coverage["graph_dispatch"] = dispatch
                    coverage["graph_programs"] = sum(len(g["descriptors"]) for g in graphs)
                    coverage["replayed_programs"] = sum(
                        sum(g.get("replays", {}).get(key, 0) > 0 for key in g["descriptors"]) for g in graphs)
            if stats[0].get("rebuilt_chain"):
                out["rebuilt_chain"] = stats[0]["rebuilt_chain"]
            if "joint" in stats[0]:
                for field in ("rebound_references", "invalidated_caches", "compiled_programs",
                              "rebuilt_executors"):
                    value = sum(s.get("joint", {}).get(field, 0) for s in stats)
                    if value:
                        coverage[field] = value
                for field in ("executor_specializations", "saved_dispatches"):
                    per_worker = [s.get("joint", {}).get(field, {}) for s in stats]
                    if any(per_worker):
                        coverage[field] = per_worker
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
                if runtime.get("recapture"):
                    recorded = _recorded_programs(engine[role], stats, runtime.get("capture_owners"))
                    if recorded:
                        coverage["recorded_programs"] = recorded
                        _path_details(coverage, stats, recorded)
                if source.get("artifacts"):
                    from ..live.extensions import binding_evidence
                    if images := binding_evidence(engine.get(role, [])):
                        coverage["native_observation"] = images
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
        elif result.get("trial_id") and not result.get("compare_only"):
            result["apply"] = ["hr", "reload", "--trial", result["trial_id"], *options]


async def _external(args, status, target):
    # Only the local caller supplies argv. No script or command crosses the controller socket.
    context = {"target": target, "session": status["session"], "revision": status.get("revision"),
               "workspace": status.get("workspace"), "native_pid": status.get("native_pid"),
               "action": args.agent_action}
    if args.expected_revision is not None and args.expected_revision != context["revision"]:
        return {**context, "code": "STALE_REVISION"}
    env = {**os.environ, "HR_CONTEXT": json.dumps(context)}
    proc = await asyncio.create_subprocess_exec(*args.command, env=env, stdout=sys.stderr)
    code = await proc.wait()
    return {**context, "policy": "agent", "code": "EXTERNAL_EXITED" if code == 0 else "EXTERNAL_FAILED",
            "exit_code": code, "verified": False, "managed_transaction": False}


def _dormant(engine):
    workers = engine.get("workers")
    return bool(engine.get("unexercised") and workers and all(
        ((w.get("active") or {}).get("stats") or {}).get("calls") == 0 for w in workers))


def _experiment(reply):
    """A restored transaction alone proves neither a workload hit nor cold parity."""
    evidence = reply.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    perf = reply.get("performance") or {}
    verdict = perf.get("verdict", "UNMEASURED")
    validation = engine.get("validation") or {}
    cold = validation.get("matches_target") if validation.get("basis") == "cold_target" else None
    partial = bool(engine.get("unexercised") or engine.get("operator_only")
                   or any(not r.get("host_calls") for r in engine.get("native_observation") or [])
                   or any(((w.get("active") or {}).get("stats") or {}).get("member_recordings", {}).get("inactive")
                          for w in engine.get("workers") or []))
    if engine.get("outcome") == "NOT_HIT" or _dormant(engine):
        scope = "not_hit"
    elif partial or engine.get("outcome") == "PARTIAL_HIT":
        scope = "partial"
    elif reply.get("code") in ("REJECTED", "RECOVERY_REQUIRED", "UNAVAILABLE", "IN_PROGRESS"):
        scope = "unknown"
    else:
        scope = ("managed_publication" if reply.get("evaluation") or reply.get("code") == "COMMITTED"
                 else "managed_trial") if engine else "unknown"
    code = reply.get("code")
    restored = (code in ("TRIAL_RESTORED", "EVALUATED_RESTORED", "EVALUATION_FAILED", "REJECTED")
                and reply.get("baseline_restored", evidence.get("baseline_restored",
                              engine.get("baseline_restored"))) is True)
    # An accepted generation may already have been rolled back. Only the
    # transaction certifies activation, never a hit, canary or evaluator exit.
    accepted = (code in ("COMMITTED", "TRIAL_RESTORED") or
                code in ("EVALUATED_RESTORED", "EVALUATION_FAILED") and restored
                and reply.get("evaluation", {}).get("candidate_revision") is not None)
    compared = cold if validation.get("basis") == "cold_target" else validation.get("matches_baseline")
    branches = engine.get("branches") or {}
    if ((engine.get("outcome") == "ACCURACY_FAILED" or reply.get("compare_only")) and branches.get("before")
            and any(branches[k] != branches["before"] for k in ("after", "unwrapped") if k in branches)):
        compared = False
    return {
        "runtime_update": "ACCEPTED" if accepted else "UNCONFIRMED",
        "output_check": "MATCH" if compared is True else "MISMATCH" if compared is False else "UNVERIFIED",
        "restored": restored,
        "restoration": ("CONFIRMED" if restored else "NOT_REQUESTED" if code == "COMMITTED" else "UNCONFIRMED"),
        "execution": scope,
        "performance": verdict,
        "cold_canary": "MATCH" if cold is True else "MISMATCH" if cold is False else "UNVERIFIED",
        "cold_equivalence": "UNVERIFIED",
        "benchmark_decisive": (accepted and restored and scope == "managed_trial" and compared is True
                               and not reply.get("compare_only")
                               and perf.get("output_match") is True and perf.get("recovery_match") is True
                               and verdict in ("IMPROVEMENT", "REGRESSION")),
    }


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
    if args.action == "inspect":
        selector = {"prefix": args.prefix, "after": args.after}
        if args.resources:
            selector["resources"] = True
        reply = await request(target, "sites", session=session, selector=selector)
        return {"target": target, "session": session, **reply}
    meta = {"target": target, "session": session, "request_id": args.request_id}
    agent = status.get("policy") == "agent"
    directed = any(getattr(args, key, None) for key in ("file", "site", "all_matches", "runtime_spec", "agent_action", "joint"))
    if directed and not agent:
        return {**meta, "code": "AGENT_POLICY_REQUIRED", "hint": "start hr serve --policy agent"}
    if getattr(args, "agent_action", None):
        return await _external(args, status, target)
    if getattr(args, "worker_action", None):
        if not agent:
            return {**meta, "code": "AGENT_POLICY_REQUIRED"}
        if type(status.get("revision")) is not int or type(status.get("agent_generation")) is not int:
            return {**meta, "code": "UNAVAILABLE", "status": status.get("code")}
        from ..live.agent_hook import ACTION, stage
        spec = stage(target, session, ACTION, args.worker_action)
        revision = args.expected_revision if args.expected_revision is not None else status["revision"]
        try:
            reply = await request(target, ACTION, session=session, request_id=args.request_id,
                                  variant=spec["variant"], expected_revision=revision,
                                  agent_generation=status["agent_generation"])
        except _TRANSPORT:
            reply = {"code": "UNAVAILABLE", "reason": "check the receipt before any retry"}
        return {**meta, "policy": "agent", **reply, "verified": False, "managed_transaction": False}
    if agent:
        meta["policy"] = "agent"
    fields = {"session": session, "request_id": args.request_id, "on_busy": "refuse"}
    action = _ACTION[args.action]
    if getattr(args, "dry_run", False):
        action = "plan"
        meta.pop("request_id")
        fields = {"session": session}
    if getattr(args, "compare_only", False):
        if not agent:
            return {**meta, "code": "AGENT_POLICY_REQUIRED", "hint": "start hr serve --policy agent"}
        fields.update(agent_directed=True, compare_only=True)
    if getattr(args, "graph_scope", "auto") == "rebuild":
        if not agent:
            return {**meta, "code": "AGENT_POLICY_REQUIRED", "hint": "start hr serve --policy agent"}
        fields.update(agent_directed=True, graph_scope="rebuild")
    if args.expected_revision is not None:
        fields["expected_revision"] = args.expected_revision
    if args.max_level is not None:
        fields["max_level"] = args.max_level
    if directed:
        fields["agent_directed"] = True
    if getattr(args, "worker_hook", None):
        from ..live.agent_hook import stage
        fields["spec"] = stage(target, session, args.site, args.worker_hook)
        if type(status.get("revision")) is int:
            fields.setdefault("expected_revision", status["revision"])
    elif getattr(args, "runtime_spec", None):
        fields["spec"] = read_spec(args.runtime_spec)
    elif args.action == "reload" and args.trial:
        fields["trial_id"] = args.trial
        if args.require_gain:
            fields["require_gain"] = True
    elif getattr(args, "spec", None) is not None:
        fields["desired"] = read_spec(args.spec)
    elif args.action != "rollback":
        if not status.get("workspace"):
            return {**meta, "code": "WORKSPACE_NOT_ENROLLED", "hint": "start hr serve"}
        fields["worktree"] = status["workspace"]
        if directed:
            if args.joint:
                fields.update(auto_resolve=True, joint=True)
            if args.file:
                if len(args.file) == 1:
                    fields["file"] = args.file[0]
                else:
                    fields["files"] = args.file
            if args.site:
                fields["site"] = args.site
            if args.all_matches:
                fields["all_matches"] = True
        else:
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
    if args.action == "try" and getattr(args, "command", None):
        from .evaluation import measure
        from .ipc import CONTROL, call, directory
        from .planner import digest
        fields.setdefault("expected_revision", status.get("revision"))
        fields.update(action="evaluate", keep_on_success=args.keep_on_success, command_digest=digest(args.command))

        async def decide(active):
            if active.get("request_id") != args.request_id or active.get("session") != session:
                return {}
            return await measure(args.command, {**active, "target": target})

        action = "evaluate"
    elif args.action == "try":
        if args.coverage:
            fields["coverage"] = args.coverage
        samples = args.benchmark
        if samples is None:
            cold = status.get("restart", {}).get("mode") in ("approved_cold_target", "cold_directory")
            paired = any(row.get("features", {}).get("kv_transfer") for row in status.get("frontends", []))
            samples = 0 if cold or paired or args.coverage else 3
        fields["benchmark"] = samples
    try:
        if action == "evaluate":
            reply = await call(directory(target) / CONTROL, fields, timeout=3750, evaluate=decide)
        else:
            reply = await request(target, action, **fields)
    except _TRANSPORT as exc:
        # Losing an acknowledgment does not establish whether a write happened.
        # Preserve both identifiers. Never retry against a new launch.
        reply = {"code": "UNAVAILABLE", "reason": str(exc) or type(exc).__name__}
    result = {**meta, **(reply if args.full else compact(reply))}
    evidence = reply.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    missed = engine.get("outcome") in ("PARTIAL_HIT", "NOT_HIT")
    if (missed or (action in ("apply", "trial", "evaluate") and engine
                   and reply.get("code") in ("REJECTED", "RECOVERY_REQUIRED"))
            or (action == "apply" and reply.get("code") == "COMMITTED")
            or (action == "trial" and reply.get("code") == "TRIAL_RESTORED")
            or (action == "evaluate" and reply.get("evaluation", {}).get("candidate_revision") is not None)):
        result["experiment"] = _experiment(reply)
        if action == "evaluate" and reply.get("evaluation", {}).get("candidate_revision") is not None:
            result["experiment"]["performance"] = "EXTERNAL_UNVERIFIED"
    # Reuse per-rank verification counters. A replay proves the bucket ran,
    # not that a particular operator or the external workload reached it.
    if action in ("apply", "trial", "evaluate", "rollback"):
        after = engine.get("after")
        samples = {"candidate": after, "restored": (engine.get("restoration") or {}).get("after")
                   or engine.get("restored")}
        if action == "rollback":
            samples = {"restored": after} if reply.get("code") == "ROLLED_BACK" else {}
        elif action == "evaluate" and reply.get("baseline_restored") is True:
            samples["restored"] = {"replay": (reply.get("evaluation") or {}).get("rollback_replay")}
        observed = {k: v["replay"] for k, v in samples.items()
                    if isinstance(v, dict) and v.get("replay") and any(v["replay"])}
        if observed:
            result["graph_replay"] = observed
    if agent and (missed or engine.get("unexercised") or engine.get("operator_only")):
        # Give the caller evidence for choosing a different workload. Never
        # turn a guessed input size into an automatic redeploy or restart.
        from ..live.activation import dispatch_sample
        failure = engine.get("failure_at") or {}
        result["coverage_gap"] = {
            "stage": (failure.get("first_error") or failure).get("step"),
            "unexercised": engine.get("unexercised", []),
            "operator_only": engine.get("operator_only", []),
            "candidate_active": reply.get("code") == "COMMITTED",
            "tested_rows": (engine.get("branches") or {}).get("rows", []),
            "sample": engine.get("dispatch_sample") or dispatch_sample(engine.get("workers") or []),
            "action": "inspect_capture" if engine.get("outcome") == "PARTIAL_HIT" else "vary_workload",
        }
    if agent and reply["code"] not in _SUCCESS and args.action != "rollback":
        result.update({k: reply[k] for k in ("planner_code", "matches", "count") if k in reply})
        # The initial status is preflight, never proof of recovery.
        if args.full:
            result["runtime_context"] = {
                "revision": status.get("revision"),
                "runtime": status.get("runtime"),
                "frontends": [{k: row[k] for k in ("code", "topology", "features", "restrictions") if k in row}
                              for row in status.get("frontends", [])],
            }
        else:
            result["runtime_context"] = {"revision": status.get("revision"), "workspace": status.get("workspace")}
            result["runtime_context"]["frontends"] = [
                {k: row[k] for k in ("code", "restrictions") if k in row} for row in status.get("frontends", [])]
        matches = reply.get("matches") or []
        if (not args.joint and type(status.get("revision")) is int and not status.get("restart", {}).get("calibratable")
                and reply["code"] in ("AMBIGUOUS_OWNER", "NO_LIVE_TARGET", "MULTIPLE_EDITS", "UNSUPPORTED_METHOD")):
            result["inspect_joint"] = ["hr", "reload", "--dry-run", "--target", target, "--session", session,
                                       "--expected-revision", str(status["revision"]), "--joint"]
        if (reply["code"] == "AMBIGUOUS_OWNER" and type(status.get("revision")) is int
                and matches and not getattr(args, "site", None) and getattr(args, "file", None)
                and len(args.file) == 1 and all(isinstance(m, str) and m.startswith("model.") for m in matches)
                and len(matches) == reply.get("count")):
            result["inspect_all"] = ["hr", "reload", "--dry-run", "--target", target, "--session", session,
                                     "--expected-revision", str(status["revision"]), "--file", args.file[0],
                                     "--all-matches"]
        if reply["code"] == "AGENT_DECISION_REQUIRED":
            result["agent_options"] = ["--file/--site/--all-matches", "--joint", "--runtime-spec",
                                       "hr inspect --resources", "--worker-hook FILE --site SITE",
                                       "hr reload --worker-action FILE", "hr reload --agent-action update|restart -- CMD"]
    if not args.full:
        _actions(result, status)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["log"]:
        from vllm_ascend_hotreload.tools.log_cli import main as log
        return log(argv[1:])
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
            if args.action not in ("verify", "inspect"):
                args.request_id = args.request_id or uuid.uuid4().hex
            result = asyncio.run(execute(args))
    except (OSError, ValueError, Rejected, asyncio.TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError) as exc:
        code = "INVALID_INPUT" if isinstance(exc, ValueError) else "UNAVAILABLE"
        result = {"code": getattr(exc, "code", code), "reason": str(exc) or type(exc).__name__}
        if args is not None and args.action not in ("serve", "verify", "inspect") and not getattr(args, "dry_run", False):
            result["request_id"] = args.request_id
    result["seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    inspected = args is not None and args.action == "inspect" and result["code"] == "OK"
    returned = result["code"] in ("EXTERNAL_EXITED", "WORKER_ACTION_RETURNED")
    return 0 if inspected or result["code"] in _SUCCESS or returned else 1


if __name__ == "__main__":
    sys.exit(main())

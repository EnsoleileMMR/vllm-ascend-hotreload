"""Edit a serving engine's isolated sources, try the diff, keep it or undo it."""

import asyncio
import json
from pathlib import Path
import sys
import time
import uuid

from .cli import _JsonParser, read_spec, request
from .discovery import _candidates, discover
from .planner import Rejected

_ACTION = {"try": "trial", "reload": "apply", "rollback": "rollback"}
_SUCCESS = {"TRIAL_RESTORED", "COMMITTED", "ROLLED_BACK", "NOOP", "PLANNED", "DEPLOYMENTS"}


def parse(argv):
    if not argv or argv == ["--json"]:
        return None
    parser = _JsonParser(prog="hr", description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    launch = subs.add_parser("serve", allow_abbrev=False, help="start native vLLM with an edit workspace",
                             usage="hr serve [--name NAME] [--workspace DIR] -- vllm serve MODEL ...")
    launch.add_argument("--name", default="dev")
    launch.add_argument("--workspace", help="isolated Git checkout (created if missing)")
    for name, help_text in (("try", "validate edits, measure and restore the baseline"),
                            ("reload", "keep edits or apply a verified trial"),
                            ("rollback", "undo the last runtime update, leaving source files intact")):
        sub = subs.add_parser(name, allow_abbrev=False, help=help_text)
        sub.add_argument("--target", help="required if more than one local controller exists")
        sub.add_argument("--request-id", help="reuse for retries within the same session")
        sub.add_argument("--session", help="pin the service launch for safe retries")
        sub.add_argument("--expected-revision", type=int)
        sub.add_argument("--full", action="store_true", help="include the complete controller receipt")
        sub.add_argument("--json", action="store_true", help="JSON is the default")
        if name != "rollback":
            inputs = sub.add_mutually_exclusive_group()
            inputs.add_argument("--spec", type=Path, help="desired settings, code or kernels as JSON (file or -)")
        if name == "try":
            sub.add_argument("--benchmark", type=int, choices=(0, *range(3, 16)), default=3,
                             help="samples per phase (default 3, use 0 to skip measurement)")
        if name == "reload":
            inputs.add_argument("--trial", help="apply a verified trial if its inputs still match")
            sub.add_argument("--dry-run", action="store_true", help="plan the diff without changing the service")
            sub.add_argument("--require-gain", action="store_true", help="require a measured improvement")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.action == "serve":
        args.native = argv[split + 1:]
        if not args.native:
            parser.error("expected -- vllm serve MODEL ...")
    elif split != len(argv) or any(getattr(args, k, None) == "" for k in ("target", "trial", "session", "request_id")):
        parser.error("unexpected or empty option")
    elif args.action == "reload" and ((args.require_gain and not args.trial)
                                     or (args.dry_run and (args.trial or args.request_id))):
        parser.error("unexpected options")
    return args


def compact(reply):
    out = {k: reply[k] for k in ("code", "request_id", "revision", "base_revision", "replayed",
                                 "trial_id", "baseline_restored", "performance", "reason", "next_action",
                                 "blockers", "blocked_settings", "decision", "snapshot", "failure_at") if k in reply}
    plan = reply if reply["code"] == "PLANNED" else reply.get("plan") or {}
    source = plan.get("source") or reply.get("source") or {}
    if isinstance(source.get("definitions"), list):
        out["changed"] = [d["module"] + "." + d["qualname"] for d in source["definitions"]]
    elif source.get("qualname"):
        out["changed"] = [source["module"] + "." + source["qualname"]]
    for key in ("snapshot", "blockers", "next_action"):
        if source.get(key):
            out[key] = source[key]
    runtime = plan.get("runtime") or {}
    if runtime.get("levels"):
        out["levels"] = runtime["levels"]
    if reply["code"] == "PLANNED":
        out.update(affected=len(plan["modify"]), recapture=bool(runtime.get("recapture")),
                   invalidate_prefix_cache=plan["invalidate_prefix_cache"])
    evidence = reply.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    for record in (engine, evidence):
        for key in ("reason", "failure_at", "baseline_restored"):
            if key in record:
                out.setdefault(key, record[key])
    validation = engine.get("validation") or {}
    if validation.get("basis"):
        out["validation"] = validation["basis"]
        key = "matches_target" if validation["basis"] == "cold_target" else "matches_baseline"
        if isinstance(validation.get(key), bool):
            out["canary_match"] = validation[key]
    if source.get("scope") == "complete_worktree":
        rows = engine.get("workers") or []
        hits = [((w.get("active") or {}).get("stats") or {}).get("member_calls") or [] for w in rows]
        expected = len(plan["spec"]["targets"])
        if any(hits):
            out["coverage"] = {"workers": len(plan["modify"]),
                               "hit_workers": sum(len(v) == expected and min(v, default=0) > 0 for v in hits),
                               "calls": sum(map(sum, hits))}
    if isinstance(engine.get("benchmark"), dict) and "performance" in out:
        runs = engine["benchmark"]
        medians = {k: runs[k]["summary"]["tokens_s"]["median"]
                   for k in ("before", "candidate", "restored") if k in runs and "summary" in runs[k]}
        if len(medians) == 3:
            out["performance"] = {**out["performance"], "tokens_s": medians}
    return out


async def execute(args):
    target = args.target
    if not target:
        names = [p.parent.name for p in _candidates("")]
        if len(names) != 1:
            return {"code": "AMBIGUOUS_TARGET" if names else "NO_TARGET", "targets": names,
                    "next_action": "use --target NAME" if names else "start hr serve"}
        target = names[0]
    status = await request(target, "status")
    if not status.get("session"):
        return {"code": status.get("code", "UNAVAILABLE"), "target": target}
    session = args.session or status["session"]
    if session != status["session"]:
        return {"code": "STALE_SESSION", "target": target, "session": status["session"]}
    meta = {"target": target, "session": session, "request_id": args.request_id}
    fields = {"session": session, "request_id": args.request_id, "on_busy": "refuse"}
    action = _ACTION[args.action]
    if getattr(args, "dry_run", False):
        action = "plan"
        meta.pop("request_id")
        fields = {"session": session}
    if args.expected_revision is not None:
        fields["expected_revision"] = args.expected_revision
    if args.action == "reload" and args.trial:
        fields["trial_id"] = args.trial
        if args.require_gain:
            fields["require_gain"] = True
    elif getattr(args, "spec", None) is not None:
        fields["desired"] = read_spec(args.spec)
    elif args.action != "rollback":
        if not status.get("workspace"):
            return {**meta, "code": "WORKSPACE_NOT_ENROLLED", "next_action": "start hr serve"}
        fields.update(worktree=status["workspace"], restart_equivalent=True)
    if args.action == "try":
        fields["benchmark"] = args.benchmark
    reply = await request(target, action, **fields)
    result = {**meta, **(reply if args.full else compact(reply))}
    if not args.full and reply.get("replayed") and "revision" in status:
        result["current_revision"] = status["revision"]
    if not args.full and result["code"] in ("TRIAL_RESTORED", "COMMITTED"):
        if reply.get("replayed") and status.get("revision") != result.get("revision"):
            result["next_action"] = ["hr"]
        elif "revision" in result:
            options = ["--target", target, "--session", session, "--expected-revision", str(result["revision"])]
            if result["code"] == "COMMITTED":
                result["undo"] = ["hr", "rollback", *options]
            else:
                result["apply"] = ["hr", "reload", "--trial", result["trial_id"], *options]
    return result


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    start = time.monotonic()
    try:
        if args is None:
            result = asyncio.run(discover())
        elif args.action == "serve":
            from .serve import serve
            return asyncio.run(serve(args.name, args.native, args.workspace, auto_workspace=True))
        else:
            args.request_id = args.request_id or uuid.uuid4().hex
            result = asyncio.run(execute(args))
    except (OSError, ValueError, Rejected, asyncio.TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError) as exc:
        code = "INVALID_INPUT" if isinstance(exc, ValueError) else "UNAVAILABLE"
        result = {"code": getattr(exc, "code", code), "reason": str(exc) or type(exc).__name__}
        if args is not None and args.action != "serve" and not getattr(args, "dry_run", False):
            result["request_id"] = args.request_id
    result["seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result["code"] in _SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())

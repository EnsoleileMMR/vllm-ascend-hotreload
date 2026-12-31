"""Command-line client and async Python API for a named deployment."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
import uuid

from .ipc import CONTROL, call, decode, directory
from .planner import Rejected

SUCCESS = {"OK", "PLANNED", "READY", "READ_ONLY", "API_ONLY", "GROUP_READY", "KV_FORMAT", "KV_MATCH",
           "TRIAL_RESTORED", "COMMITTED", "ROLLED_BACK", "NOOP", "REFERENCE_READY", "REFERENCE",
           "ARCHIVED_RECEIPT", "WORKSPACE_READY", "DEPLOYMENTS"}


class _JsonParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default message can include arbitrary command arguments.
        detail = {"code": "INVALID_ARGUMENTS", "reason": "invalid arguments, see the action's --help"}
        self.exit(2, json.dumps(detail) + "\n")


async def request(target, action, *, timeout=1550, **fields):
    """Send the same protocol used by the CLI. Persist a caller-supplied ID for retries."""
    if fields.pop("archived", False):
        from .receipts import archived
        if action != "receipt" or set(fields) != {"session", "request_id"}:
            raise ValueError("use --session SESSION receipt --archived --request-id ID")
        return await asyncio.to_thread(archived, target, fields["session"], fields["request_id"])
    return await call(directory(target) / CONTROL, {"action": action, **fields}, timeout=timeout)


def serve_arguments(parser, *, quick=False):
    parser.add_argument("--name", required=not quick, default="dev" if quick else None)
    if quick:
        parser.add_argument("--policy", choices=("strict", "agent"), default="strict",
                            help="strict (default) or agent-directed scope, plan and external deployment actions")
        parser.add_argument("--native-dir", help="trust reviewed digest-named native builds in a private directory")
        parser.add_argument("--native-builder", metavar="NAME",
                            help="trust a private script in --native-dir to build frozen native inputs at planning")
    parser.add_argument("--enable-reconfigure", action="store_true",
                        help="serve RFC-compatible HTTP methods on a private admin.sock")
    parser.add_argument("--workspace", help="isolated Git checkout (created if missing)" if quick else
                        "trust code edits from this separate local Git checkout")
    parser.add_argument("--boot-worktree", help="cold boot a private snapshot of this trusted checkout")
    parser.add_argument("--store", help="private absolute path to the stable checkpoint library")
    parser.add_argument("--from-checkpoint", help="start an isolated service from this stable checkpoint ID")
    parser.add_argument("--restart-profile", help="same release ID for fresh target and hot deployment")
    parser.add_argument("--restart-ref", type=Path, metavar="FILE_OR_DIR",
                        help="trusted receipt or private directory containing <snapshot>.json cold references")
    parser.add_argument("--limits-profile", help="operator ID binding the cold and hot scheduler environments")
    parser.add_argument("--limits-pin", action="append", default=[],
                        help="approve the exact SHA256 from an independent limits-reference run (repeatable)")
    parser.add_argument("--limits-ref", metavar="FILE_OR_DIR",
                        help="trust a private limits-reference receipt or directory of approved <pin>.json files")
    parser.add_argument("--pd-peer", help="experimental paired verification with a named peer or private socket")
    parser.add_argument("--queue-capacity", type=int, default=256,
                        help="maximum waiting HTTP requests per frontend during reload (0 to refuse)")
    parser.add_argument("--queue-timeout", type=int, default=90,
                        help="maximum time an arrival can wait for admission in seconds")


def launch(args, *, quick=False):
    from .serve import serve
    return serve(args.name, args.native, args.workspace, args.enable_reconfigure,
                 policy=getattr(args, "policy", "strict"),
                 queue_capacity=args.queue_capacity, queue_timeout=args.queue_timeout,
                 pd_peer=args.pd_peer, limits_profile=args.limits_profile, limits_pins=args.limits_pin,
                 limits_ref=args.limits_ref,
                 boot_worktree=args.boot_worktree, restart_profile=args.restart_profile,
                 restart_ref=args.restart_ref, auto_workspace=quick and not args.boot_worktree,
                 native_builder=getattr(args, "native_builder", None),
                 native_dir=getattr(args, "native_dir", None),
                 **({"checkpoint_store": args.store} if getattr(args, "store", None) else {}),
                 **({"checkpoint_id": args.from_checkpoint} if getattr(args, "from_checkpoint", None) else {}))


def parse(argv):
    parser_type = _JsonParser if "--json" in argv and argv[:1] != ["serve"] else argparse.ArgumentParser
    parser = parser_type(prog="ascend-hotreload", description=__doc__, allow_abbrev=False)
    if argv[:1] == ["list"]:
        parser.add_argument("action", choices=["list"])
        parser.add_argument("--after", default="", help="exclusive deployment-name cursor from next_after")
        parser.add_argument("--limit", type=int, default=32, help="maximum deployments to query (1-64)")
        parser.add_argument("--timeout", type=int, default=3, help="seconds per controller (1-60)")
        parser.add_argument("--json", action="store_true")
        return parser.parse_args(argv)
    if argv[:1] == ["init-workspace"]:
        from .checkout import PACKAGES
        parser.add_argument("action", choices=["init-workspace"])
        parser.add_argument("--dest", type=Path, required=True, help="new directory outside the installed tree")
        parser.add_argument("--package", action="append", choices=PACKAGES,
                            help="installed package to snapshot (repeatable, default vllm_ascend)")
        parser.add_argument("--json", action="store_true")
        return parser.parse_args(argv)
    if argv[:1] == ["reference"]:
        parser.add_argument("action", choices=["reference"])
        parser.add_argument("--base-url", required=True, help="stock vLLM server URL")
        parser.add_argument("--model", required=True)
        parser.add_argument("--tokens", required=True, type=Path, help="JSON array of token ID arrays")
        parser.add_argument("--atol", type=float, required=True, help="maximum absolute logprob error")
        parser.add_argument("--max-bias", type=float, help="maximum absolute signed mean error (defaults to atol)")
        parser.add_argument("--rounds", type=int, choices=range(2, 6), default=3)
        parser.add_argument("--api-key-env", help="name of an environment variable holding the stock API key")
        parser.add_argument("--json", action="store_true")
        return parser.parse_args(argv)
    if argv[:1] == ["verify-restart"]:
        parser.add_argument("action", choices=["verify-restart"])
        for stage in ("cold", "trial", "apply", "rollback"):
            parser.add_argument("--" + stage, required=True, type=Path, help="trusted JSON receipt")
        parser.add_argument("--json", action="store_true")
        return parser.parse_args(argv)
    if argv[:1] == ["pair"]:
        parser.add_argument("action", choices=["pair"])
        parser.add_argument("--prefill", required=True, type=Path, help="prefill kv-format report")
        parser.add_argument("--decode", required=True, type=Path, help="decode kv-format report")
        parser.add_argument("--json", action="store_true")
        return parser.parse_args(argv)
    if argv[:1] == ["serve"]:
        parser.usage = "%(prog)s serve --name NAME [options] -- vllm serve MODEL [native options]"
        parser.add_argument("action", choices=["serve"])
        serve_arguments(parser)
        pos = argv.index("--") if "--" in argv else len(argv)
        args = parser.parse_args(argv[:pos])
        if pos == len(argv):
            parser.error("end options with -- vllm serve MODEL ...")
        args.native = argv[pos + 1:]
        return args
    parser.add_argument("--target", required=True)
    parser.add_argument("--session", help="require the exact launch ID from status, even if revision is unchanged")
    parser.add_argument("--timeout", type=int, default=1550)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("status", "sites", "plan", "trial", "apply", "rollback", "receipt", "kv", "kv-format",
                 "limits-reference", "restart-reference", "boot-check"):
        p = subs.add_parser(name, allow_abbrev=False)
        p.add_argument("--json", action="store_true", help="emit compact JSON")
        if name == "sites":
            p.add_argument("--prefix", default="")
            p.add_argument("--after", default="")
        if name in ("trial", "apply", "rollback", "receipt", "limits-reference", "restart-reference"):
            p.add_argument("--request-id", required=name == "receipt")
        if name == "receipt":
            p.add_argument("--archived", action="store_true", default=None,
                           help="read this session's on-disk receipt without contacting any service")
        if name in ("trial", "apply", "rollback", "limits-reference", "restart-reference"):
            p.add_argument("--on-busy", choices=("refuse", "drain"), default="refuse")
        if name == "limits-reference":
            p.add_argument("--prior-max-num-active-reqs", type=int, required=True)
            p.add_argument("--prior-max-num-scheduled-tokens", type=int, required=True)
            p.add_argument("--prior-long-prefill-token-threshold", type=int)
        if name == "trial":
            p.add_argument("--benchmark", type=int, nargs="?", const=5, choices=range(3, 16),
                           help="samples per phase after warmup, one stream per DP replica (default 5)")
        if name == "apply":
            p.add_argument("--require-gain", action="store_true", default=None,
                           help="require a positive benchmark verdict from --trial")
        if name in ("plan", "trial", "apply", "rollback"):
            p.add_argument("--max-level", choices=[f"L{i}" for i in range(7)], default="L4")
            p.add_argument("--expected-revision", type=int)
        if name in ("plan", "trial", "apply"):
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--kind", choices=("python", "triton", "native", "scheduler"))
            group.add_argument("--worktree", type=Path, help="scan changes in the enrolled Git checkout")
            p.add_argument("--restart-equivalent", action="store_true",
                           help="analyze the entire checkout and change original Worker definitions together")
            group.add_argument("--spec", type=Path, help="desired JSON file, or - to read JSON from stdin")
            if name != "plan":
                group.add_argument("--plan", dest="plan_id")
            if name == "apply":
                group.add_argument("--trial", dest="trial_id")
            p.add_argument("--site")
            p.add_argument("--file", action="append",
                           help="plan all changed definitions in a tracked file under --worktree "
                                "(repeat in order, up to 8 definitions total)")
            p.add_argument("--all-matches", action="store_true",
                           help="with --worktree, enroll every matched model forward receiver in one plan")
            p.add_argument("--logprob-ref", type=Path, help="JSON from the reference command, bound to this plan")
            p.add_argument("--variant")
            for field in ("max-num-active-reqs", "max-num-scheduled-tokens",
                          "long-prefill-token-threshold", "kv-allocatable-blocks"):
                p.add_argument("--" + field, type=int)
        if name == "rollback":
            p.add_argument("--to", type=int)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("a positive timeout is required")
    return args


def read_spec(path):
    """Both clients accept a bounded JSON request from a file or stdin."""
    if path == Path("-"):
        content = sys.stdin.buffer.read(16385)
    else:
        with path.open("rb") as f:
            content = f.read(16385)
    if len(content) > 16384:
        raise ValueError("spec exceeds 16 KiB")
    return decode(content)


def message(args):
    from ..live_cli import _spec, _Error
    data = {k: v for k, v in vars(args).items() if k in (
        "max_level", "on_busy", "expected_revision", "to", "plan_id", "trial_id", "request_id",
        "benchmark", "require_gain", "session", "archived"
    ) and v is not None}
    if args.action in ("trial", "apply", "rollback", "limits-reference", "restart-reference"):
        data.setdefault("request_id", uuid.uuid4().hex)
    if args.action == "limits-reference":
        data["prior"] = {k[6:]: v for k, v in vars(args).items() if k.startswith("prior_") and v is not None}
    if args.action == "sites":
        data["selector"] = {"prefix": args.prefix, "after": args.after}
    if hasattr(args, "kind"):
        if args.restart_equivalent:
            if args.worktree is None or args.file is not None or args.site is not None or args.all_matches:
                raise ValueError("--restart-equivalent requires the entire --worktree without a selector")
            data["restart_equivalent"] = True
        if args.file is not None:
            if args.worktree is None:
                raise ValueError("--file requires --worktree")
            if len(args.file) == 1:
                data["file"] = args.file[0]
            else:
                if args.site is not None or len(args.file) > 8 or len(set(args.file)) != len(args.file):
                    raise ValueError("select up to eight distinct files and omit --site for multi-file edits")
                data["files"] = args.file
        if args.logprob_ref is not None:
            from .reference import validate
            if getattr(args, "plan_id", None) is not None or getattr(args, "trial_id", None) is not None:
                raise ValueError("a frozen plan already owns its verification settings")
            with args.logprob_ref.open("rb") as f:
                raw = f.read(32769)
            if len(raw) > 32768:
                raise ValueError("logprob reference file exceeds 32 KiB")
            data["logprob_ref"] = decode(raw)
            validate(data["logprob_ref"])
        if args.all_matches:
            if args.worktree is None or args.site is not None:
                raise ValueError("--all-matches requires --worktree and excludes --site")
            data["all_matches"] = True
        if args.kind:
            try:
                data["spec"] = _spec(args)
            except _Error as exc:
                raise ValueError(str(exc)) from exc
        elif args.spec is not None:
            if any(getattr(args, key) is not None for key in (
                "site", "variant", "max_num_active_reqs", "max_num_scheduled_tokens",
                "long_prefill_token_threshold", "kv_allocatable_blocks",
            )):
                raise ValueError("a declarative spec must not be mixed with flags")
            data["desired"] = read_spec(args.spec)
        elif args.worktree is not None:
            if any(getattr(args, key) is not None for key in (
                "variant", "max_num_active_reqs", "max_num_scheduled_tokens",
                "long_prefill_token_threshold", "kv_allocatable_blocks",
            )):
                raise ValueError("a source edit cannot be combined with variant or limit flags")
            data["worktree"] = str(args.worktree.resolve())
            if args.site:
                data["site"] = args.site
        elif any(getattr(args, key) is not None for key in (
            "site", "variant", "max_num_active_reqs", "max_num_scheduled_tokens",
            "long_prefill_token_threshold", "kv_allocatable_blocks",
        )):
            raise ValueError("a frozen plan cannot be modified")
    return data


def main(argv):
    args = parse(argv)
    fields = {}
    try:
        if args.action == "serve":
            return asyncio.run(launch(args))
        if args.action == "list":
            from .discovery import discover
            result = asyncio.run(discover(after=args.after, timeout=args.timeout, limit=args.limit))
        elif args.action == "init-workspace":
            from .checkout import initialize
            result = initialize(args.dest, args.package)
        elif args.action == "reference":
            from .reference import collect
            result = collect(args)
        elif args.action == "verify-restart":
            from .restart_audit import files
            result = files(args)
        elif args.action == "pair":
            from .kv_format import compare
            from .ipc import MAX_OUT

            def read(path):
                with path.open("rb") as f:
                    raw = f.read(MAX_OUT + 1)
                if len(raw) > MAX_OUT:
                    raise ValueError("kv-format report too large")
                return decode(raw)
            result = compare(read(args.prefill), read(args.decode))
        else:
            fields = message(args)
            result = asyncio.run(request(args.target, args.action, timeout=args.timeout, **fields))
        print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))
        return 0 if result["code"] in SUCCESS and (
            result["code"] != "READ_ONLY" or args.action == "status"
        ) else 1
    except (ValueError, RecursionError, OSError, Rejected, asyncio.TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError) as exc:
        print(json.dumps({"code": getattr(exc, "code", "CLIENT_ERROR"), "reason": str(exc) or type(exc).__name__,
                          "request_id": fields.get("request_id")}), file=sys.stderr)
        return 2

"""The v2 grammar is separate from legacy apply and offline verification."""
import asyncio
import json
from pathlib import Path
import sys
import time

from .client import Client
from .protocol import CHECKS, Invalid, exit_code, require, result
from ..managed.cli import _JsonParser, read_spec
from ..managed.discovery import _candidates
from ..managed.planner import Rejected

ACTIONS = ("diff", "resolve", "apply", "commit", "abort", "status")
VERIFY = set(CHECKS) | {"input", "tx", "baseline", "reuse", "baseline-id", "plan", "object", "descriptor",
                        "recorded", "evidence-id", "request-id", "session", "expected-revision"}
ROLLBACK = {"status", "info", "dry-run", "parent-id"}


def selected(argv):
    flags = {x.split("=", 1)[0][2:] for x in argv if x.startswith("--")}
    if "protocol" in flags:
        return True
    if not argv:
        return False
    return (argv[0] in ACTIONS or argv[0] == "verify" and bool(flags & VERIFY) and "config" not in flags
            or argv[0] == "rollback" and bool(flags & ROLLBACK))


def parse(argv):
    parser = _JsonParser(prog="hr", allow_abbrev=False)
    parser.add_argument("--protocol", choices=["2"])
    subs = parser.add_subparsers(dest="tool", required=True)
    for name in (*ACTIONS, "verify", "rollback"):
        p = subs.add_parser(name, allow_abbrev=False)
        p.add_argument("--protocol", choices=["2"])
        p.add_argument("--target")
        p.add_argument("--session")
        p.add_argument("--request-id", dest="receipt_id" if name == "status" else "request_id")
        p.add_argument("--expected-revision", type=int)
        p.add_argument("--full", dest="detail", action="store_true", help="include detailed evidence")
        p.add_argument("--json", action="store_true")
        if name == "diff":
            p.add_argument("--spec", type=Path)
        if name == "resolve":
            p.add_argument("--diff", dest="diff_id", required=True)
            p.add_argument("--max-level", default="L2", choices=["L0", "L1", "L2"])
        if name == "apply":
            p.add_argument("--plan", dest="plan_id", required=True)
            p.add_argument("--baseline-id")
            p.add_argument("--lease-ms", type=int)
        if name in ("commit", "abort", "verify", "status"):
            p.add_argument("--tx", dest="tx_id", required=name in ("commit", "abort"))
        if name == "verify":
            for check in CHECKS:
                p.add_argument("--" + check, dest="checks", action="append_const", const=check)
            p.add_argument("--input", dest="inputs", type=Path)
            p.add_argument("--baseline-id")
            p.add_argument("--plan", dest="plan_id")
            p.add_argument("--object", dest="objects", action="append")
            p.add_argument("--descriptor", dest="descriptors", action="append")
            p.add_argument("--evidence-id")
            p.add_argument("--reuse", action="store_true", default=None,
                           help="with --baseline, require the current verified parent sample without inference")
            mode = p.add_mutually_exclusive_group()
            for key in ("last", "recorded", "baseline"):
                mode.add_argument("--" + key, dest="mode", action="store_const", const=key)
        if name == "rollback":
            mode = p.add_mutually_exclusive_group()
            for flag, op in (("status", "status"), ("info", "info"), ("dry-run", "preflight")):
                mode.add_argument("--" + flag, dest="mode", action="store_const", const=op)
            mode.add_argument("--parent-id")
    data = {k: v for k, v in vars(parser.parse_args(argv)).items() if v is not None and k not in ("protocol", "json")}
    action = data.pop("tool")
    if action == "rollback":
        action = "rollback." + data.pop("mode", "execute")
    elif action == "verify":
        action = data.pop("mode", "collect")
    for key in ("spec", "inputs"):
        if key in data:
            data[key] = read_spec(data[key])
    return action, data


async def execute(op, args):
    target = args.pop("target", None)
    if target is None:
        names = [item.parent.name for item in _candidates("")]
        if len(names) != 1:
            return result(op, "AMBIGUOUS_TARGET" if names else "NO_TARGET", targets=names)
        target = names[0]
    require(bool(target), "empty target")
    return await Client(target).call(op, **args)


def main(argv):
    if "--protocol=3" in argv or any(v == "--protocol" and n == "3" for v, n in zip(argv, argv[1:])):
        from ..atomic.cli import main as atomic_main
        return atomic_main(argv)
    started = time.monotonic()
    op = "parse"
    try:
        op, options = parse(argv)
        reply = asyncio.run(execute(op, options))
    except (Invalid, Rejected, ValueError, OSError, RecursionError) as exc:
        reply = result(op, getattr(exc, "code", "INVALID_INPUT"), reason=str(exc)[:300])
    reply["seconds"] = round(time.monotonic() - started, 6)
    print(json.dumps(reply, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=sys.stdout)
    return exit_code(reply)

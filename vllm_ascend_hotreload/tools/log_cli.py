"""Local reads of existing V3 receipts and an explicit optimization writer."""
import asyncio
import json
from pathlib import Path
import sys

from ..contracts.messages import Invalid, require
from ..contracts.wire import decode, valid_id
from ..managed.cli import _JsonParser
from .client import Rollback, Verifier
from .optimization import LIMIT, OptimizationLog


def _input(path):
    if path == "-":
        buf = sys.stdin.buffer.read(LIMIT+1)
    else:
        with Path(path).open("rb") as src:
            buf = src.read(LIMIT+1)
    require(len(buf) <= LIMIT, "manifest exceeds 64 KiB")
    data = decode(buf)
    require(type(data) is dict and data.keys() <= {"operation_id", "verify_id", "case", "trial", "baseline",
            "decision", "note", "change", "baseline_source", "trial_source"}
            and {"operation_id", "case", "trial"} <= data.keys(), "invalid optimization manifest")
    return data


def _parse(argv):
    parser = _JsonParser(prog="hr log", allow_abbrev=False)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("verifier", "rollback", "optimization"):
        p = sub.add_parser(kind, allow_abbrev=False)
        p.add_argument("--target", required=True)
        p.add_argument("--session")
        view = p.add_mutually_exclusive_group()
        view.add_argument("--brief", dest="style", action="store_const", const="brief", help="one line in Chinese")
        view.add_argument("--human", dest="style", action="store_const", const="human", help="Chinese evidence summary")
        p.add_argument("--round-id", help="optional display label for --brief or --human, never stored")
        mode = p.add_mutually_exclusive_group(required=True)
        mode.add_argument("--last", action="store_true")
        if kind == "optimization":
            mode.add_argument("--file", help="append one experiment using a JSON manifest, or - for stdin")
            mode.add_argument("--id")
        else:
            mode.add_argument("--request-id", help="V3 operation request ID, not tx_id or receipt_id")
            p.add_argument("--verify-id", help="optional matching collect request ID")
    args = parser.parse_args(argv)
    if args.round_id is not None and (not args.style or not valid_id(args.round_id)):
        parser.error("--round-id requires a valid ID and --brief or --human")
    return args


async def _dispatch(args):
    if args.kind == "optimization":
        log = OptimizationLog(args.target, session=args.session)
        if args.file is not None:
            return await log.record(**_input(args.file))
        return await log.read(args.id)
    cls = Verifier if args.kind == "verifier" else Rollback
    require(not (args.last and args.verify_id), "use --request-id when linking an observation")
    return await cls(args.target, session=args.session, protocol=3).log(args.request_id, verify_id=args.verify_id)


async def execute(argv):
    return await _dispatch(_parse(argv))


def main(argv):
    args = _parse(argv)
    try:
        reply = asyncio.run(_dispatch(args))
    except (ValueError, Invalid, OSError, RecursionError) as exc:
        reply = dict(code=getattr(exc, "code", "INVALID_INPUT"), reason=str(exc)[:240])
    if args.style:
        from . import render_log
        print(render_log(reply, style=args.style, round_id=args.round_id))
    else:
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0 if reply["code"] in ("LOG", "LOG_RECORDED") else 1

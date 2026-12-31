"""Local reads of existing V3 receipts and an explicit optimization writer."""
import asyncio
import json
from pathlib import Path
import sys

from ..contracts.messages import Invalid, require
from ..contracts.wire import decode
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
            "decision", "note", "change", "baseline_source", "trial_source", "bracket"}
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
        view.add_argument("--compact", action="store_true", help="bounded JSON summary with evidence IDs")
        view.add_argument("--detail", action="store_true", help="include retained evidence from local receipts")
        mode = p.add_mutually_exclusive_group(required=True)
        mode.add_argument("--last", action="store_true")
        if kind == "optimization":
            mode.add_argument("--file", help="append one experiment using a JSON manifest, or - for stdin")
            mode.add_argument("--id")
        else:
            mode.add_argument("--request-id", help="V3 operation request ID, not tx_id or receipt_id")
            p.add_argument("--verify-id", action="append" if kind == "rollback" else "store",
                           help="matching collect request ID (repeatable for rollback)")
    return parser.parse_args(argv)


async def _dispatch(args):
    view = dict(compact=args.compact, detail=args.detail)
    if args.kind == "optimization":
        log = OptimizationLog(args.target, session=args.session)
        if args.file is not None:
            return await log.record(**_input(args.file), **view)
        return await log.read(args.id, **view)
    cls = Verifier if args.kind == "verifier" else Rollback
    require(not (args.last and args.verify_id), "use --request-id when linking an observation")
    return await cls(args.target, session=args.session, protocol=3).log(args.request_id, verify_id=args.verify_id, **view)


async def execute(argv):
    return await _dispatch(_parse(argv))


def main(argv):
    args = _parse(argv)
    try:
        reply = asyncio.run(_dispatch(args))
    except (ValueError, Invalid, OSError, RecursionError) as exc:
        reply = dict(code=getattr(exc, "code", "INVALID_INPUT"), reason=str(exc)[:240])
    print(json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0 if reply["code"] in ("LOG", "LOG_RECORDED") else 1

"""Explicit protocol 3 grammar. No policy, retries, or automatic selection of checks."""
import asyncio
import json
import sys
import time
from pathlib import Path

from ..managed.cli import _JsonParser, read_spec
from ..managed.discovery import _candidates
from ..managed.ipc import decode
from ..managed.planner import Rejected
from vllm_ascend_hotreload.tools.client import Client
from .protocol import Invalid, require, result, exit_code, inputs
from . import diagnostics
from ..verifier.v3 import selection


def _flags(p, fields):
    for field in fields.split():
        name, _, typ = field.partition(":")
        options = {"n": {"type": int}, "b": {"action": "store_true", "default": None},
                   "strs": {"action": "append", "dest": name + "s"},
                   "ints": {"action": "append", "type": int},
                   "path": {"type": Path}, "": {}}[typ]
        p.add_argument("--" + name.replace("_", "-"), **options)


def _input(path):
    """Only V3 verification waves accept formatted JSON above the spec limit."""
    limit = 128 * 1024
    if path == Path("-"):
        content = sys.stdin.buffer.read(limit + 1)
    else:
        with path.open("rb") as f:
            content = f.read(limit + 1)
    require(len(content) <= limit, "verification input file exceeds 128 KiB")
    value = decode(content)
    inputs(value)
    return value


def parse(argv):
    args = []
    i = 0
    count = 0
    while i < len(argv):
        a = argv[i]
        if a == "--protocol=3" or a == "--protocol" and argv[i+1:i+2] == ["3"]:
            count += 1
            i += 1 + int(a == "--protocol")
        else:
            args.append(a)
            i += 1
    require(count == 1, "specify --protocol 3 once")
    parser = _JsonParser(prog="hr --protocol 3", allow_abbrev=False)
    subs = parser.add_subparsers(dest="tool", required=True)

    def common(p):
        _flags(p, "target session request_id expected_revision:n full:b json:b")
        return p

    for key, options in {
        "diff": "spec:path", "resolve": "diff max_level hints:b", "apply": "plan lease_ms:n observe_id",
        "commit": "tx dry_run:b", "abort": "tx observe_id", "status": "tx",
        "verify": ("check:strs object:strs descriptor:strs tx plan input:path source baseline_id "
                   "evidence_id reuse:b from_checkpoint reference_id on point_id checkpoint_id "
                   "positions:ints vocab_ids:ints max_bytes:n"),
        "rollback": "observe_id",
    }.items():
        p = common(subs.add_parser(key, allow_abbrev=False))
        _flags(p, options)
        if key == "verify":
            _flags(p, "binding:b parameters graph output performance resources:b recovery from_request compare_to compact:b")
            p.add_argument("--execution", nargs="?", const="entry", choices=selection.EXECUTION)
            p.epilog = ("Use --check or named selectors. Comma lists: --parameters BLOCK_SIZE,grid,artifact "
                        "or arg.NAME or capture.KEY; --graph inventory,binding,capture,replay,route; "
                        "--output tokens,logits; --performance wave. Use --from-request ID with "
                        "--performance reload,pause or --recovery binding,state,graph. "
                        "Use --recorded --evidence-id ID [--compare-to ID [--parameters NAME]] [--compact] for saved reports. "
                        "Use --source base --object NAME for an enrolled original. "
                        "Use --baseline-id ID --reuse with output to compare a restored parent.")
            p.add_argument("--rank", dest="ranks", type=int, action="append")
            mode = p.add_mutually_exclusive_group()
            for option in ("last", "recorded", "arm", "baseline"):
                mode.add_argument("--" + option, dest="mode", action="store_const", const=option)
        elif key == "rollback":
            _flags(p, "parent_id point_id")
            mode = p.add_mutually_exclusive_group()
            for option, op in (("status", "status"), ("info", "info"), ("dry-run", "preflight")):
                mode.add_argument("--" + option, dest="mode", action="store_const", const=op)
    cp = subs.add_parser("checkpoint", allow_abbrev=False).add_subparsers(dest="sub", required=True)
    for key, flags in {"create": "name reference_id", "list": "", "info": "name id",
                       "update": "name if_current keep_old:b reference_id", "startup": "id",
                       "restore": "name id if_current dry_run:b mode observe_id",
                       "release": "name id if_current dry_run:b"}.items():
        _flags(common(cp.add_parser(key, allow_abbrev=False)), flags)
    row = {k: v for k, v in vars(parser.parse_args(args)).items() if v is not None and k != "json"}
    op = row.pop("tool")
    if op == "verify":
        op = row.pop("mode", "collect")
        if "from_checkpoint" in row:
            require(op == "baseline" and "checkpoint_id" not in row, "use --baseline with one --from-checkpoint")
            op = "import_reference"
        elif "checkpoint_id" in row:
            require(op == "arm" and row.get("on") == "restore", "--checkpoint-id requires --arm --on restore")
    elif op == "rollback":
        op = "rollback." + row.pop("mode", "execute")
    elif op == "checkpoint":
        op += "." + row.pop("sub")
    elif op == "status" and "request_id" in row:
        row["receipt_id"] = row.pop("request_id")
    if "spec" in row:
        row["spec"] = read_spec(row["spec"])
    if "input" in row:
        row["input"] = _input(row["input"])
    keys = {"tx": "tx_id", "plan": "plan_id", "diff": "diff_id", "full": "detail", "input": "inputs",
            "id": "checkpoint_id", "from_checkpoint": "checkpoint_id"}
    return selection.pack(op, {keys.get(k, k): v for k, v in row.items()})


async def execute(op, options):
    target = options.pop("target", None)
    if target is None:
        names = [item.parent.name for item in _candidates("")]
        if len(names) != 1:
            return result(op, "AMBIGUOUS_TARGET" if names else "NO_TARGET", targets=names)
        target = names[0]
    return await Client(target, protocol=3).call(op, **options)


def main(argv):
    now = time.monotonic()
    op = "parse"
    try:
        op, options = parse(argv)
        reply = asyncio.run(execute(op, options))
    except (Invalid, Rejected, ValueError, OSError, RecursionError) as exc:
        reply = result(op, getattr(exc, "code", "INVALID_INPUT"), reason=str(exc)[:300], **diagnostics.details(exc))
    reply["seconds"] = round(time.monotonic() - now, 6)
    print(json.dumps(reply, allow_nan=False, ensure_ascii=False, separators=(",", ":")))
    return exit_code(reply)

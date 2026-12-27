"""Local management client for the optional live endpoint. No vLLM or device imports."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import stat
import sys
from urllib.parse import urlencode
import uuid

from .live.native import KINDS
from .triton_variants import catalog


_ID = re.compile(r"[a-zA-Z0-9_.-]{1,72}")
_INSTANCE = re.compile(r"[a-f0-9]{32}")
_SITE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")
_THRESHOLD = "long_prefill_token_threshold"
_LIMITS = ("max_num_active_reqs", "max_num_scheduled_tokens", _THRESHOLD)
_QUOTA = "kv_allocatable_blocks"
_READ = ("status", "sites", "receipt", "kv")
_WRITES = {"apply": "COMMITTED", "trial": "TRIAL_RESTORED", "rollback": "ROLLED_BACK"}
_MAX_RESPONSE = 8 * 1024 * 1024


class _Error(Exception):
    """Only messages safe to display without quoting command arguments or response bytes."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _Error("invalid command arguments, see --help")


def _parse(argv):
    p = _Parser(prog="ascend-hotreload", description=__doc__, allow_abbrev=False,
                epilog="For named deployments run ascend-hotreload serve --help or "
                       "ascend-hotreload --target dev --help. For stock probabilities run "
                       "ascend-hotreload reference --help.")
    p.add_argument("--url", required=True, help="http://127.0.0.1:PORT or http://[::1]:PORT")
    p.add_argument("--token-file", required=True, type=Path, help="private file containing the management token")
    p.add_argument("--timeout", type=int, default=600, help="socket timeout in seconds")
    sub = p.add_subparsers(dest="action", required=True, parser_class=_Parser)
    for action in (*_READ, "reference", "audit", "plan", *_WRITES):
        cmd = sub.add_parser(action, allow_abbrev=False)
        if action == "reference":
            for key in _LIMITS:
                cmd.add_argument("--prior-" + key.replace("_", "-"), type=int, required=key != _THRESHOLD)
        if action == "sites":
            cmd.add_argument("--prefix", default="")
            cmd.add_argument("--after", help="exclusive page cursor from next_after")
        if action in ("plan", "apply", "trial"):
            cmd.add_argument("--kind", choices=("python", "triton", "native", "scheduler"), required=True)
            cmd.add_argument("--site", help="registered call site from sites")
            cmd.add_argument("--variant", help="registered implementation name or approved SHA256")
            for key in (*_LIMITS, _QUOTA):
                cmd.add_argument("--" + key.replace("_", "-"), type=int)
        if action == "receipt" or action in _WRITES:
            cmd.add_argument("--request-id", required=action == "receipt")
        if action in _WRITES:
            cmd.add_argument("--instance", help="expected server instance, defaults to status")
            cmd.add_argument("--expected-epoch", type=int, help="expected revision, defaults to status")
        if action == "rollback":
            cmd.add_argument("--target-request-id", help="latest update to undo, defaults to status")
    return p.parse_args(argv)


def _address(url):
    # Exact literal addresses avoid DNS, userinfo, extra path components and query strings.
    m = re.fullmatch(r"http://(127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})(?:/v1(?:/rsi)?)?/?", url)
    if not m or int(m[2]) > 65535:
        raise _Error("use a numeric loopback HTTP URL with a port")
    return m[1].strip("[]"), int(m[2])


def _token(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise _Error("refusing a symlinked token file")
    with os.fdopen(os.open(path, flags), "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or (
            os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077)
        ):
            raise _Error("require a private token file owned by the calling user")
        raw = f.read(259)
    token = raw.strip()
    if len(raw) > 258 or not 32 <= len(token) <= 256 or not all(33 <= b <= 126 for b in token):
        raise _Error("invalid management token file")
    return token.decode("ascii")


def _spec(args):
    limits = {name: getattr(args, name) for name in (*_LIMITS, _QUOTA) if getattr(args, name, None) is not None}
    if args.kind == "scheduler":
        if (args.site is not None or args.variant is not None or not limits
                or any(v < int(k != _THRESHOLD) for k, v in limits.items())
                or (set(limits) & {_QUOTA, _THRESHOLD} and len(limits) > 1)):
            raise _Error("use positive step/admission limits, a separate prefill threshold or a KV quota")
        return {"kind": "scheduler", "limits": limits}
    site, variant = args.site, args.variant
    if limits or not site or len(site) > 512 or not _SITE.fullmatch(site) or not variant:
        raise _Error("provide a registered site and variant without scheduler limits")
    from .live.host import SITES
    model = site.startswith("model.") and site.endswith(".forward")
    signed = re.fullmatch(r"[0-9a-f]{64}", variant) is not None
    if args.kind == "triton":
        recipe = catalog().get(site)
        valid = recipe is not None and (signed or variant in recipe.variants)
    elif args.kind == "native":
        from .live import hc_native
        valid = ((model and (signed or variant in KINDS)) or
                 (site == hc_native.SITE and (signed or variant in hc_native.KINDS)))
    else:
        valid = (model and (signed or variant in ("observe", "clone"))) or (
            site in ("runner.sample", "runner.sample_tokens", "engine.scheduler.schedule", *SITES) and (signed or variant == "observe")
        )
    if not valid:
        raise _Error("unsupported site or variant, inspect sites and select a registered implementation")
    return {"kind": args.kind, "site": site, "variant": variant}


def _request_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise _Error("invalid or unavailable request ID")
    return value


class _Client:
    def __init__(self, args):
        self.host, self.port = _address(args.url)
        if not 1 <= args.timeout <= 86400:
            raise _Error("invalid timeout")
        self.timeout = args.timeout
        self.secret = _token(args.token_file)
        self.pending = {}

    def call(self, action, payload=None):
        # HTTPConnection connects directly and follows no redirects or environment proxies.
        conn = HTTPConnection(self.host, self.port, timeout=self.timeout)
        headers = {"Authorization": "Bearer " + self.secret}
        path = "/v1/rsi/" + action
        method, body = "GET", None
        if action in _READ:
            if payload:
                path += "?" + urlencode(payload)
        else:
            method = "POST"
            body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read(_MAX_RESPONSE + 1)
            if len(raw) > _MAX_RESPONSE or 300 <= response.status < 400:
                raise _Error(f"unexpected response (HTTP {response.status})")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise _Error("invalid management response")
            return response.status, data
        finally:
            conn.close()

    def submit(self, args):
        action = args.action
        if action in ("status", "audit", "kv"):
            return self.call(action)
        if action == "reference":
            return self.call(action, {"prior": {key: getattr(args, "prior_" + key) for key in _LIMITS
                                                if getattr(args, "prior_" + key) is not None}})
        if action == "receipt":
            return self.call(action, {"request_id": _request_id(args.request_id)})
        if action == "sites":
            prefix = args.prefix
            if prefix and (len(prefix) > 512 or not _SITE.fullmatch(prefix.removesuffix("."))):
                raise _Error("invalid site prefix")
            params = {"prefix": prefix}
            if args.after is not None:
                if len(args.after) > 512 or not _SITE.fullmatch(args.after):
                    raise _Error("invalid site cursor")
                params["after"] = args.after
            return self.call(action, params)
        if action == "plan":
            return self.call(action, _spec(args))

        payload = _spec(args) if action in ("apply", "trial") else {}
        rid = _request_id(args.request_id) if args.request_id is not None else uuid.uuid4().hex
        guards = {"instance": args.instance, "expected_epoch": args.expected_epoch}
        if action == "rollback":
            guards["target_request_id"] = args.target_request_id
        if None in guards.values():
            # Reconstruct the original preconditions, then let the server validate
            # the *whole* request fingerprint. Never treat an ID alone as success.
            prior = None
            if args.request_id is not None:
                status, data = self.call("receipt", {"request_id": rid})
                if status == 200:
                    if data.get("request_id") != rid or data.get("code") != _WRITES[action]:
                        raise _Error("request ID belongs to another operation")
                    prior = data
                elif status != 404 or data.get("code") != "UNKNOWN_REQUEST":
                    return status, data
            if prior is None:
                status, data = self.call("status")
                if status != 200:
                    return status, data
                if data.get("code") != "READY":
                    raise _Error("server is not ready")
                prior = {"instance": data.get("instance"), "expected_epoch": data.get("epoch"),
                         "target_request_id": data.get("rollback_target")}
            guards = {k: prior.get(k) if v is None else v for k, v in guards.items()}
        epoch, instance = guards["expected_epoch"], guards["instance"]
        if type(epoch) is not int or epoch < 0 or not isinstance(instance, str) or not _INSTANCE.fullmatch(instance):
            raise _Error("invalid instance or expected epoch")
        if action == "rollback":
            _request_id(guards["target_request_id"])
        self.pending = {"request_id": rid, **guards}
        status, data = self.call(action, {**payload, **self.pending})
        if status == 200 and (
            data.get("code") != _WRITES[action] or data.get("request_id") != rid
            or data.get("instance") != instance or data.get("epoch") != epoch + int(action != "trial")
        ):
            raise _Error("unexpected receipt, check the request ID before retrying")
        return status, data


def _redact(value, secret):
    if isinstance(value, dict):
        return {_redact(k, secret): _redact(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, secret) for v in value]
    if isinstance(value, str) and (secret in value or "/" in value or "\\" in value):
        return "[redacted]"
    return value


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 1 and argv[0] in ("-h", "--help"):
        print("""Manage a local vLLM-Ascend development service.

  ascend-hotreload init-workspace --dest DIR [--package PACKAGE] --json
  ascend-hotreload serve --name NAME [--workspace DIR] -- vllm serve MODEL [options]
  ascend-hotreload list --json
  ascend-hotreload verify-restart --cold FILE --trial FILE --apply FILE --rollback FILE --json
  ascend-hotreload --target NAME [--session SESSION] ACTION [options] --json

  Inspect    status, sites, kv, kv-format, receipt
  Plan       plan --worktree DIR | --spec FILE | --spec - | --kind KIND
  Whole tree plan --worktree DIR --restart-equivalent
  Cold check restart-reference --request-id ID (after serve --boot-worktree DIR --restart-profile ID)
  Verify     boot-check --json (inspect changed module origins on every cold Worker)
  Test       trial --plan PLAN_ID --request-id ID
  Commit     apply --trial TRIAL_ID --expected-revision N --request-id ID
  Undo       rollback --to N --expected-revision N+1 --request-id ID

Run 'ascend-hotreload --target NAME ACTION --help' for action options.
Use 'reference --help' for cold scores and 'pair --help' for P/D comparison.
Legacy HTTP mode uses --url URL --token-file FILE ACTION. Use --url URL --help for details.""")
        return 0
    if argv and (argv[0] in ("serve", "init-workspace", "list", "pair", "reference", "verify-restart", "--target")
                 or argv[0].startswith("--target=")):
        from .managed.cli import main as managed
        return managed(argv)
    client = None
    try:
        args = _parse(argv)
        client = _Client(args)
        status, result = client.submit(args)
        if status != 200:
            result = {"http_status": status, **{k: result[k] for k in
                      ("code", "reason", "request_id", "epoch", "instance") if k in result}}
        print(json.dumps(_redact(result, client.secret), allow_nan=False))
        return 0 if status == 200 else 1
    except (_Error, HTTPException, OSError, ValueError, RecursionError) as exc:
        message = str(exc) if isinstance(exc, _Error) else "cannot read credentials or complete management request"
        error = {"error": message}
        if client and client.pending:
            error.update(_redact(client.pending, client.secret))
        print(json.dumps(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

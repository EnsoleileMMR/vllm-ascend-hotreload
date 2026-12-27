"""Bounded one-request Unix RPC. Both ends live in the same private user namespace."""

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import re
import socket
import stat
import struct

MANAGED = "ASCEND_HOTRELOAD_SESSION"
CONTROL = "control.sock"
MAX_IN = 24 * 1024
MAX_OUT = 8 * 1024 * 1024


def private(path: Path, *, create=False) -> Path:
    if not path.is_absolute():
        raise ValueError("management path must be absolute")
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise ValueError("private per-user management directory required")
    return path


def home(*, create=False) -> Path:
    base = Path(os.environ.get("ASCEND_HOTRELOAD_HOME", f"/tmp/ascend-hr-{os.geteuid()}"))
    return private(base, create=create)


def directory(name: str, *, create=False) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,31}", name):
        raise ValueError("invalid deployment name")
    return private(home(create=create) / name, create=create)


def encode(obj) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"


def decode(raw):
    """Fail before dispatch if a JSON document has ambiguous or non-finite fields."""
    def mapping(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate JSON key")
        return value

    def number(s):
        value = float(s)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON value")
        return value

    return json.loads(raw, object_pairs_hook=mapping, parse_constant=number, parse_float=number)


def _peer(writer):
    if hasattr(socket, "SO_PEERCRED"):
        cred = writer.get_extra_info("socket").getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        if struct.unpack("3i", cred)[1] != os.geteuid():
            raise PermissionError("different management user")


async def call(path: Path, message, timeout=600):
    async def request():
        data = encode(message)
        if len(data) > MAX_IN:
            raise ValueError("management request too large")
        private(path.parent)
        reader, writer = await asyncio.open_unix_connection(str(path), limit=MAX_OUT)
        try:
            _peer(writer)
            writer.write(data)
            await writer.drain()
            result = decode(await reader.readuntil(b"\n"))
            if type(result) is not dict or not isinstance(result.get("code"), str):
                raise ValueError("invalid controller response")
            return result
        finally:
            writer.close()

    return await asyncio.wait_for(request(), timeout)


class Listener:
    """Clean up only the socket created by this listener, including on Python 3.10–3.12."""

    def __init__(self, server, path, tasks):
        self.server, self.path, self.tasks = server, path, tasks
        self.identity = path.lstat().st_ino

    def close(self):
        self.server.close()
        try:
            current = self.path.lstat()
            if stat.S_ISSOCK(current.st_mode) and current.st_ino == self.identity:
                self.path.unlink()
        except FileNotFoundError:
            pass

    async def wait_closed(self):
        await self.server.wait_closed()
        if self.tasks:
            await asyncio.gather(*(asyncio.shield(t) for t in tuple(self.tasks)), return_exceptions=True)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.close()
        await self.wait_closed()


async def listen(path: Path, handler):
    """Keep the request task alive after a client disconnects, including during commit."""
    private(path.parent)
    tasks = set()

    async def serve(reader, writer):
        job = asyncio.current_task()
        tasks.add(job)
        try:
            try:
                _peer(writer)
                data = await asyncio.wait_for(reader.readuntil(b"\n"), 5)
                msg = decode(data)
                if type(msg) is not dict or not isinstance(msg.get("action"), str):
                    raise ValueError("invalid envelope")
            except (ValueError, RecursionError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                    PermissionError, asyncio.TimeoutError):
                result = {"code": "INVALID_REQUEST"}
            else:
                try:
                    result = await handler(msg)
                except Exception:
                    logging.getLogger(__name__).exception("local management request failed")
                    result = {"code": "MANAGEMENT_ERROR"}
            data = encode(result)
            if len(data) > MAX_OUT:
                data = encode({"code": "RESPONSE_TOO_LARGE"})
            writer.write(data)
            await asyncio.wait_for(writer.drain(), 10)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()
            tasks.discard(job)

    server = await asyncio.start_unix_server(serve, path=str(path), limit=MAX_IN - 1)
    try:
        path.chmod(0o600)
        return Listener(server, path, tasks)
    except BaseException:
        server.close()
        raise

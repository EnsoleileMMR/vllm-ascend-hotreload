"""Opt-in RFC-style admin HTTP on its own private Unix socket. No public inference routes."""

import asyncio
import contextlib
import os
import re
import socket
import stat
import uuid

from fastapi import FastAPI, HTTPException, Request
from starlette.responses import JSONResponse

from ..live import approved
from .ipc import MAX_IN, decode, private

ENGINE = "/v1/admin/engine"


async def _read(request, content_type, limit):
    headers = request.headers
    lengths = headers.getlist("content-length")
    if (len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]) or "transfer-encoding" in headers
            or headers.get("content-type", "").split(";")[0].strip() != content_type):
        raise HTTPException(400, "expected one content length and the documented content type")
    if int(lengths[0]) > limit:
        raise HTTPException(413, "too large")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "too large")
        data.extend(chunk)
    if len(data) != int(lengths[0]):
        raise HTTPException(400, "incomplete body")
    return bytes(data)


def _status(result):
    if result["code"] in ("READY", "GROUP_READY", "API_ONLY", "READ_ONLY", "NOOP", "PLANNED", "COMMITTED"):
        return 200
    if result["code"] in ("RECOVERY_REQUIRED", "STARTING", "UNAVAILABLE", "QUARANTINED"):
        return 503
    return 409


def _describe(result):
    plan = result if "runtime" in result else result.get("plan", {})
    runtime = plan.get("runtime", {})
    evidence = result.get("evidence", {})
    extra = {}
    if runtime:
        extra["level"] = max(runtime["levels"])
        extra["diff"] = plan["spec"]
        extra["revision"] = result.get("revision", plan["base_revision"])
    if evidence:
        extra["timings"] = evidence.get("engine", evidence).get("timings", {})
        extra["verify"] = {"smoke": result["code"] == "COMMITTED"}
        if "logprob" in evidence.get("engine", evidence):
            extra["verify"]["logprob"] = evidence.get("engine", evidence)["logprob"]
    return {**result, **extra}


def create_app(controller, env):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.state.jobs = set()

    @app.get(ENGINE)
    async def read_engine():
        result = await controller.handle({"action": "status"})
        return JSONResponse({**result, "history": list(controller.history)}, status_code=_status(result))

    @app.put(ENGINE)
    async def update_engine(request: Request):
        try:
            data = decode(await _read(request, "application/json", MAX_IN))
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        permitted = {"spec", "max_level", "dry_run", "verify", "expected_revision", "request_id", "on_busy",
                     "session"}
        if (type(data) is not dict or "spec" not in data or set(data) - permitted
                or type(data.get("dry_run", False)) is not bool):
            raise HTTPException(422, "invalid desired state envelope")
        verify = data.get("verify", {})
        if (type(verify) is not dict or set(verify) - {"smoke", "logprob_ref"}
                or verify.get("smoke", True) is not True):
            raise HTTPException(422, "mandatory smoke verification cannot be skipped or replaced")
        dry = data.get("dry_run", False)
        msg = {"action": "plan" if dry else "apply", "desired": data["spec"],
               **{k: data[k] for k in ("session", "expected_revision", "max_level", "on_busy") if k in data and
                  not (dry and k == "on_busy")}}
        if "logprob_ref" in verify:
            msg["logprob_ref"] = verify["logprob_ref"]
        if not dry:
            msg["request_id"] = data.get("request_id", uuid.uuid4().hex)
        task = asyncio.create_task(controller.handle(msg))
        app.state.jobs.add(task)
        task.add_done_callback(app.state.jobs.discard)
        result = await asyncio.shield(task)
        return JSONResponse(_describe(result), status_code=_status(result))

    @app.post(ENGINE + "/packages")
    async def upload(request: Request, kind: str, site: str, sha256: str):
        if kind not in ("python", "triton", "native"):
            raise HTTPException(422, "invalid package kind")
        # A package is a complete signed grant. Never accept a filesystem path,
        # unsigned bytes, or an uploaded public key as an authorization decision.
        data = await _read(request, "application/octet-stream", approved._LIMIT[kind] + 2113)
        try:
            await asyncio.to_thread(approved.import_grant, env, kind, site, sha256, data)
        except (OSError, ValueError):
            raise HTTPException(403, "invalid, revoked or untrusted package") from None
        return {"kind": kind, "site": site, "sha256": sha256}

    return app


@contextlib.asynccontextmanager
async def listener(root, controller, env):
    import uvicorn

    class LocalServer(uvicorn.Server):
        # Process signals belong to the native child supervisor.
        def capture_signals(self):
            return contextlib.nullcontext()

        def install_signal_handlers(self):
            pass

    path = private(root) / "admin.sock"
    if path.is_socket():
        if path.is_symlink() or path.lstat().st_uid != os.geteuid():
            raise ValueError("unexpected admin socket owner")
        path.unlink()
    app = create_app(controller, env)
    config = uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off", proxy_headers=False)
    server = LocalServer(config)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(path))
        path.chmod(0o600)
        identity = path.lstat().st_ino
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    task.result()
                    raise RuntimeError("failed to start local admin server")
                await asyncio.sleep(0.01)
            yield
        finally:
            server.should_exit = True
            await task
            if app.state.jobs:
                await asyncio.gather(*app.state.jobs, return_exceptions=True)
            if path.exists() and stat.S_ISSOCK(path.lstat().st_mode) and path.lstat().st_ino == identity:
                path.unlink()

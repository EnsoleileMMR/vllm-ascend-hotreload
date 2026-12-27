"""Opt-in endpoint plugin for one trusted loopback vLLM API server."""

import asyncio
import hmac
import os
from pathlib import Path
import stat

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

ROOT = "/v1/rsi"
EXTENSION = "vllm_ascend_hotreload.live.worker.LiveExtension"


def read_token():
    path = Path(os.environ["RSI_LIVE_TOKEN_FILE"])
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        meta = os.fstat(f.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
            raise ValueError("require a private token file owned by the API server")
        raw = f.read(258).strip()
    if not 32 <= len(raw) <= 256 or not all(33 <= b <= 126 for b in raw):
        raise ValueError("require a random printable ASCII token")
    return b"Bearer " + raw


class Gate:
    """ASGI call lifetime includes streaming and client disconnect handling."""

    def __init__(self, capacity=0, timeout=90):
        self._open = True
        self._failed = False
        self._resume = asyncio.Event()
        self.capacity, self.timeout = capacity, timeout
        self.waiting = self.held = self.expired = 0
        self.requests = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.rejected = 0

    @property
    def open(self):
        return self._open

    @open.setter
    def open(self, value):
        self._open = value and not self._failed
        if self._open or self._failed:
            self._resume.set()
        else:
            self._resume.clear()

    def quarantine(self):
        self._failed = True
        self.open = False

    def snapshot(self):
        return {"capacity": self.capacity, "timeout_s": self.timeout, "waiting": self.waiting,
                "held": self.held, "expired": self.expired, "rejected": self.rejected,
                "open": self.open, "quarantined": self._failed}

    async def wait_for_admission(self):
        # This path only runs for arrivals during a transition. Do not consume
        # the ASGI receive channel or count a waiter as an in-flight stream.
        if self._failed or self.waiting >= self.capacity:
            return False
        self.held += 1
        self.waiting += 1
        clock = asyncio.get_running_loop().time
        deadline = clock() + self.timeout
        try:
            # A second fence may have started before a woken task ran.
            while not self.open and not self._failed:
                await asyncio.wait_for(self._resume.wait(), deadline - clock())
            return self.open
        except asyncio.TimeoutError:
            self.expired += 1
            return False
        finally:
            self.waiting -= 1


class Admission:
    def __init__(self, app, gate, exempt_management=True):
        self.app, self.gate = app, gate
        self.exempt_management = exempt_management

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or (
            self.exempt_management and scope.get("path", "").startswith(ROOT + "/")
        ):
            return await self.app(scope, receive, send)
        g = self.gate
        if not g.open and (scope["type"] != "http" or not await g.wait_for_admission()):
            g.rejected += 1
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1013})
            return await JSONResponse({"error": "engine unavailable during reload", "code": "engine_paused"}, 503,
                                      headers={"Retry-After": "1"})(scope, receive, send)
        g.requests += 1
        if g.requests == 1:
            g.idle.clear()
        try:
            await self.app(scope, receive, send)
        finally:
            g.requests -= 1
            if not g.requests:
                g.idle.set()


def endpoint_factory():
    from ..managed.ipc import MANAGED
    if os.getenv(MANAGED):
        from ..managed.endpoint import ManagedEndpoint
        return ManagedEndpoint()
    return LivePlugin()


class LivePlugin:
    name = "ascend_hotreload"
    required_tasks = ("generate",)

    def attach_router(self, app):
        self.gate = Gate()
        app.add_middleware(Admission, gate=self.gate)
        self.authorization = read_token()

        async def command(request: Request, action: str):
            values = request.headers.getlist("authorization")
            if len(values) != 1 or not hmac.compare_digest(values[0].encode(), self.authorization):
                raise HTTPException(401, "invalid management token")
            body = {}
            if request.method == "GET":
                if action not in ("status", "sites", "receipt", "kv"):
                    raise HTTPException(404)
                body = dict(request.query_params)
            else:
                if action not in ("plan", "trial", "apply", "rollback", "reference", "audit"):
                    raise HTTPException(404)
                h = request.headers
                n = h.get("content-length", "")
                if ("transfer-encoding" in h or not n.isdecimal() or len(n) > 5
                        or int(n) > 8192 or h.get("content-type") != "application/json"):
                    raise HTTPException(400, "expected small application/json body")
                try:
                    body = await request.json()
                except ValueError:
                    raise HTTPException(400, "invalid JSON") from None
                if type(body) is not dict:
                    raise HTTPException(422)
            # Disconnecting a management client must not cancel an in-progress commit.
            task = asyncio.create_task(self.control.handle(action, body))
            self.jobs.add(task)
            task.add_done_callback(self.jobs.discard)
            status, response = await asyncio.shield(task)
            return JSONResponse(response, status)

        app.add_api_route(ROOT + "/{action}", command, methods=["GET", "POST"],
                          include_in_schema=False)

    async def init_state(self, engine_client, state, args):
        from .control import Controller
        cfg = engine_client.vllm_config
        p = cfg.parallel_config
        if (getattr(args, "host", None) not in ("127.0.0.1", "::1")
                or getattr(args, "api_server_count", None) not in (None, 1)
                or getattr(p, "_api_process_count", 1) > 1 or p.worker_extension_cls != EXTENSION
                or p.data_parallel_size != 1 or p.pipeline_parallel_size != 1
                or getattr(p, "nnodes", 1) != 1 or cfg.speculative_config or cfg.lora_config
                or cfg.cache_config.enable_prefix_caching or cfg.kv_transfer_config
                or os.getenv("VLLM_SERVER_DEV_MODE", "0") not in ("0", "false", "False", "")
                or os.getenv("RSI_LIVE_SCHEDULER") != "1"):
            raise ValueError("unsupported engine profile for live reload")
        self.jobs = set()
        self.control = Controller(engine_client, self.gate)

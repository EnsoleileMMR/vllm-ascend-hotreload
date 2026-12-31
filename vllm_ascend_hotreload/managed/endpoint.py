"""vLLM API adapter. This plugin never installs a public management route."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import uuid

from .ipc import MANAGED, listen, private
from .profile import lifecycle_blocker, profile
from .progress import snapshot as progress_snapshot

LOG = logging.getLogger(__name__)


class ManagedEndpoint:
    name = "ascend_hotreload"
    required_tasks = ("generate",)

    def attach_router(self, app):
        from ..live.plugin import Gate, Admission

        self.app = app
        self.control = None
        self.api_member = None
        self.server = None
        self.instance = uuid.uuid4().hex
        self.info = {"restrictions": ["uninitialized"]}
        self.gate = None
        # The real vLLM launcher can construct the Starlette middleware
        # stack between router attachment and engine initialization.
        # Install once at attachment. The gate stays open until a verified
        # controller owns it. Never mutate an already running ASGI stack.
        try:
            gate = Gate(capacity=int(os.getenv("ASCEND_HOTRELOAD_QUEUE_CAPACITY", "256")),
                        timeout=int(os.getenv("ASCEND_HOTRELOAD_QUEUE_TIMEOUT", "90")))
            if os.getenv("ASCEND_HOTRELOAD_CHECKPOINT_BOOT"):
                gate.open = False
            app.add_middleware(Admission, gate=gate, exempt_management=False)
            self.gate = gate
        except Exception as exc:
            if os.getenv("ASCEND_HOTRELOAD_CHECKPOINT_BOOT"):
                raise
            self.info = {"restrictions": ["admission_install_failed"], "error": type(exc).__name__}
            LOG.exception("Admission unavailable, leaving native serving enabled")

    async def init_state(self, engine_client, state, args):
        self.engine_client = engine_client
        from ..live.control import Controller
        try:
            info = profile(engine_client, args)
            gate = self.gate
            if gate is None:
                info["restrictions"].extend(self.info["restrictions"])
                info["error"] = self.info["error"]
            elif not info["restrictions"]:
                controller = Controller(engine_client, gate)
                self.control = controller
                self.instance = controller.instance
            elif (info["topology"]["nodes"] == 1
                  and (not info["features"]["kv_transfer"] or info["features"].get("paired"))
                  and not info["features"]["dev_mode"]
                  and not getattr(engine_client.vllm_config.parallel_config, "data_parallel_external_lb", False)
                  and callable(getattr(engine_client, "get_num_unfinished_requests", None))
                  and callable(getattr(engine_client, "is_paused", None))):
                from .frontends import ApiMember
                from .collectives import eligible
                from .engine_group import EnginePeer
                peer = EnginePeer(engine_client, info) if eligible(engine_client, info) else None
                participant = ApiMember(engine_client, gate, self.instance, peer=peer)
                self.api_member = participant
            self.info = info
            LOG.info("Local reload management initialized: %s", info)
        except Exception as exc:
            self.info = {"restrictions": ["adapter_initialization_failed"], "error": type(exc).__name__}
            LOG.exception("Hot reload unavailable, leaving native serving enabled")
        if os.getenv("ASCEND_HOTRELOAD_CHECKPOINT_BOOT"):
            # An explicitly selected cold restore must never fall back to serving
            # with an unconfirmed source tree or with no admission controller.
            from ..atomic.startup import confirm
            await confirm(self.control)
        try:
            from vllm.plugins.endpoint_plugins.interface import start_endpoint_plugins  # noqa: F401
        except ImportError:
            # Older endpoint protocols had only attach_router/init_state.
            router = getattr(self.app, "router", None)
            native = getattr(router, "lifespan_context", None)
            if native is None:
                await self.start(state)
                return

            @asynccontextmanager
            async def lifespan(app):
                async with native(app) as context:
                    await self.start(state)
                    try:
                        yield context
                    finally:
                        await self.stop(state)

            router.lifespan_context = lifespan

    async def start(self, state):
        if self.server is not None:
            return
        try:
            folder = private(Path(os.environ[MANAGED]))
            self.server = await listen(folder / f"api-{os.getpid()}.sock", self.handle)
        except (KeyError, OSError, ValueError):
            LOG.exception("Management socket unavailable, leaving native serving enabled")

    async def stop(self, state):
        if self.server is not None:
            server, self.server = self.server, None
            server.close()
            await server.wait_closed()

    async def handle(self, msg):
        action = msg["action"]
        if action == "kv-format":
            if msg.get("instance") != self.instance:
                return {"code": "STALE_INSTANCE"}
            if "topology" not in self.info:
                return {"code": "UNAVAILABLE"}
            from .kv_format import snapshot
            return await snapshot(self.engine_client, self.info, self.instance)
        if getattr(self, "api_member", None) is not None:
            if action == "snapshot":
                return {**self.info, "pid": os.getpid(), **self.api_member.snapshot()}
            if msg.get("instance") != self.instance:
                return {"code": "STALE_INSTANCE"}
            if type(msg.get("body")) is not dict:
                return {"code": "INVALID_REQUEST"}
            return await self.api_member.handle(action, msg["body"])
        c = self.control
        if action == "snapshot":
            from ..live.definition_history import snapshot
            return {**self.info, "instance": self.instance, "pid": os.getpid(),
                    "operation": progress_snapshot(c),
                    "code": ("READ_ONLY" if not c else "RECOVERY_REQUIRED" if c.quarantined
                             else "BUSY" if c.lock.locked() or getattr(c, "_waiting_release", None)
                             or getattr(getattr(c, "_atomic", None), "slot", None) else "READY"),
                    "revision": c.epoch if c else None,
                    "atomic_mode": bool(getattr(c, "_atomic_mode", False)),
                    "requests": c.gate.requests if c else None,
                    "admission": c.gate.snapshot() if c else None,
                    "publications": [{"request_id": rid, "spec": spec} for rid, spec in c.history] if c else [],
                    **snapshot(c)}
        if not c:
            return {"code": "UNSUPPORTED", **self.info}
        if isinstance(action, str) and action.startswith("v3."):
            from ..atomic.service import handle
            if msg.get("instance") != self.instance or type(msg.get("body")) is not dict:
                return {"code": "STALE_INSTANCE"}
            return await handle(c, action[3:], msg["body"])
        if getattr(c, "_atomic_mode", False) and action not in (
                "plan", "sites", "source_targets", "receipt", "verification-weights", "verification-state",
                "boot-check", "kv", "v2.status", "v2.isolate"):
            return {"code": "INCOMPATIBLE_HISTORY", "reason": "this session uses protocol 3 for writes"}
        if isinstance(action, str) and action.startswith("v2."):
            from ..live.tool_service import handle
            if msg.get("instance") != self.instance or type(msg.get("body")) is not dict:
                return {"code": "STALE_INSTANCE"}
            return await handle(c, action[3:], msg["body"])
        if action not in ("sites", "plan", "trial", "apply", "rollback", "receipt", "kv", "source_targets",
                          "limits-reference", "restart-reference", "boot-check", "verification-state", "verification-explore",
                          "verification-weights", "verify-last", "verify-active", "agent_worker"):
            return {"code": "INVALID_ACTION"}
        if msg.get("instance") != self.instance:
            return {"code": "STALE_INSTANCE"}
        if type(msg.get("body")) is not dict:
            return {"code": "INVALID_REQUEST"}
        if action in ("verify-active", "verify-last"):
            from ..verifier.active import verify, last
            body = msg["body"]
            if set(body) - {"detail"} or type(body.get("detail", False)) is not bool:
                return {"code": "INVALID_FIELDS"}
            if action == "verify-last":
                if hasattr(c, "_tool_evidence"):
                    from ..verifier.tools import last
                return last(c, detail=body.get("detail", False))
            return await verify(c, detail=body.get("detail", False))
        if action == "verification-weights":
            if not c.audit or msg["body"]:
                return {"code": "UNSUPPORTED", "reason": "full byte audit disabled or invalid request"}
            _, result = await c.handle("audit", {})
            return result
        if action == "verification-explore":
            from ..verifier.full.explore import run
            return await run(c, msg["body"])
        if action == "verification-state":
            from ..verifier.full.idle import snapshot
            return await snapshot(c)
        if action == "boot-check":
            from .boot import check
            return await check(c)
        if action == "source_targets":
            from ..live.transaction import Refused, Uncertain
            from .source import engine_targets, frontend_targets, joined_targets
            if c.lock.locked() or c.quarantined:
                return {"code": "RECOVERY_REQUIRED" if c.quarantined else "BUSY"}
            async with c.lock:
                blocked = await lifecycle_blocker(c.client)
                if blocked:
                    return {"code": "BUSY", "reason": blocked}
                body = msg["body"]
                api = frontend_targets(c.client, body)
                try:
                    workers = await engine_targets(c, body)
                except (Refused, Uncertain):
                    return {"code": "UNAVAILABLE", "reason": "could not resolve all engine and Worker owners"}
                return joined_targets(api, workers)
        status, data = await c.handle(action, msg["body"])
        return {"code": "OK" if status == 200 else "REJECTED", **data}


def enable_default_loader(plugins):
    """Adding a name to an unset VLLM_PLUGINS would disable other default plugins.

    vLLM gates all endpoint discovery when the allowlist is unset. Extend only
    that startup factory; the original loader still decides every other plugin.
    """
    old = getattr(plugins, "load_endpoint_plugins", None)
    if not old or getattr(old, "_ascend_managed", False):
        return

    def load(supported_tasks=None):
        result = old(supported_tasks)
        if (os.getenv(MANAGED) and (supported_tasks is None or "generate" in supported_tasks)
                and not any(p.name == ManagedEndpoint.name for p in result)):
            return [*result, ManagedEndpoint()]
        return result

    load._ascend_managed = True
    plugins.load_endpoint_plugins = load

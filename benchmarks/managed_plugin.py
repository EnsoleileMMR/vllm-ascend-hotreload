"""Smoke-test the installed vLLM plugin lifecycle with a metadata-only client.

Use an isolated Python process in the serving image. This starts no model,
uses no device and never listens on a TCP port.
"""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch


async def check():
    import httpx
    from fastapi import FastAPI
    from vllm import plugins
    from vllm.plugins.endpoint_plugins import interface
    from vllm_ascend_hotreload import live_scheduler
    from vllm_ascend_hotreload.managed.ipc import call, MANAGED
    from vllm_ascend_hotreload.managed.profile import EXTENSION

    if "VLLM_PLUGINS" in os.environ:
        raise ValueError("run this default-discovery probe with VLLM_PLUGINS unset")
    with TemporaryDirectory() as directory, patch.dict(os.environ, {
        MANAGED: directory, "RSI_LIVE_SCHEDULER": "1",
    }):
        root = Path(directory)
        live_scheduler.register()
        if os.environ["RSI_LIVE_SCHEDULER"] != "1":
            raise RuntimeError("could not register the scheduler utility")
        from vllm.v1.engine.core import EngineCoreProc
        assert callable(EngineCoreProc.rsi_group) and callable(EngineCoreProc.rsi_scheduler)
        assert not any(p.name == "ascend_hotreload" for p in plugins.load_endpoint_plugins(("render",)))
        app = FastAPI()

        @app.get("/health")
        async def health():
            return {"health": "ok"}

        original = [r.path for r in app.routes]
        interface.attach_endpoint_plugins(app, ("generate",))
        assert original == [r.path for r in app.routes]
        assert sum(p.name == "ascend_hotreload" for p in app.state.endpoint_plugins) == 1
        # vLLM may have already served a readiness request by init_state.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as early:
            assert (await early.get("/health")).status_code == 200
        assert app.middleware_stack is not None
        p = NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
               worker_extension_cls=EXTENSION)
        cfg = NS(parallel_config=p, speculative_config=None, lora_config=None,
                 cache_config=NS(enable_prefix_caching=False), kv_transfer_config=None)
        await interface.init_endpoint_plugins_state(NS(vllm_config=cfg), app.state, NS(api_server_count=1))
        assert not list(root.glob("api-*.sock"))
        hooks = hasattr(interface, "start_endpoint_plugins")
        if hooks:
            await interface.start_endpoint_plugins(app.state)
        else:
            lifespan = app.router.lifespan_context(app)
            await lifespan.__aenter__()
        try:
            paths = list(root.glob("api-*.sock"))
            assert len(paths) == 1 and paths[0].stat().st_mode & 0o777 == 0o600
            status = await call(paths[0], {"action": "snapshot"})
            assert status["code"] == "READY" and status["revision"] == 0
            endpoint = next(p for p in app.state.endpoint_plugins if p.name == "ascend_hotreload")
            assert endpoint.control.gate is endpoint.gate
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
                assert (await client.get("/health")).json() == {"health": "ok"}
                for path in ("/v1/admin/engine", "/v1/rsi/status"):
                    assert (await client.get(path)).status_code == 404
            assert (await call(paths[0], {"action": "snapshot"}))["requests"] == 0
        finally:
            if hooks:
                await interface.stop_endpoint_plugins(app.state)
            else:
                await lifespan.__aexit__(None, None, None)
        assert not list(root.glob("api-*.sock"))
    return {"code": "PASSED", "client": "metadata_only", "lifecycle": "native_hooks" if hooks else "asgi",
            "engine_utilities": ["rsi_scheduler", "rsi_group"], "new_public_routes": 0,
            "remaining_sockets": 0}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check()), sort_keys=True))

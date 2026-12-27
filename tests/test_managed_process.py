"""Run the real supervisor and CLI across processes using a CPU-only vLLM test double."""

import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


async def cpu_backend():
    """No live NPU. Reuse the same 2-rank simulated model as the phase-machine tests."""
    import httpx
    import torch
    from fastapi import FastAPI
    from tests.test_live_transaction import Client, resources
    from vllm_ascend_hotreload.live import plugin, worker
    from vllm_ascend_hotreload.managed.profile import EXTENSION

    if sys.argv[1:] != ["serve", "fixture", "--worker-extension-cls", EXTENSION]:
        raise ValueError("native child received unexpected arguments")
    event = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, event.set)
    api = FastAPI()
    endpoint = plugin.endpoint_factory()
    endpoint.attach_router(api)
    # Reproduce a serving stack that was constructed before engine init.
    api.middleware_stack = api.build_middleware_stack()
    npu = NS(synchronize=lambda: None, is_current_stream_capturing=lambda: True)
    with (patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
          patch.object(torch, "npu", npu, create=True),
          patch.object(worker, "_memory", lambda: {}),
          patch.object(worker, "_resources", resources)):
        cli = Client(None, (1, 2))
        await endpoint.init_state(cli, api.state, NS(api_server_count=1))
        await endpoint.start(api.state)
        cli.gate = endpoint.control.gate
        transport = httpx.ASGITransport(app=api)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            if (await c.get("/v1/rsi/status")).status_code != 404:
                raise RuntimeError("managed API must not publish control routes")
        await event.wait()
        await endpoint.stop(api.state)


@unittest.skipUnless(os.name == "posix", "requires Unix process supervision")
class Supervisor(unittest.TestCase):
    def test_controller_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim = root / "vllm"
            shim.write_text(f"#!{sys.executable}\nimport asyncio\n"
                            "from tests.test_managed_process import cpu_backend\n"
                            "asyncio.run(cpu_backend())\n", encoding="utf-8")
            shim.chmod(0o700)
            env = {**os.environ, "ASCEND_HOTRELOAD_HOME": str(root), "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                   "TASK_QUEUE_ENABLE": "0",  # This fixture simulates a recapture-capable synchronous runner.
                   "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                                  os.environ.get("PYTHONPATH", "")])}
            for name in ("ASCEND_HOTRELOAD_SESSION", "RSI_LIVE_TESTING", "RSI_LIVE_PROFILE",
                         "RSI_LIVE_PUBKEY_HEX", "RSI_LIVE_STORE", "RSI_LIVE_JOURNAL_DIR"):
                env.pop(name, None)
            cmd = [sys.executable, "-B", "-m", "vllm_ascend_hotreload.live_cli"]
            log = root / "fixture.log"
            with log.open("w") as f:
                proc = subprocess.Popen([*cmd, "serve", "--name", "dev", "--enable-reconfigure",
                                         "--", str(shim), "serve", "fixture"],
                                        env=env, stdout=f, stderr=f)

            def invoke(*args, check=True):
                result = subprocess.run([*cmd, "--target", "dev", *args, "--json"], env=env,
                                        text=True, capture_output=True, timeout=20)
                if check:
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout[:400])
                return json.loads(result.stdout or result.stderr)

            try:
                deadline = time.monotonic() + 45
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        self.fail("no ready frontend: " + log.read_text()[-1200:])
                    status = invoke("status", check=False)
                    if status.get("code") == "READY":
                        break
                    time.sleep(.08)
                self.assertEqual(status["revision"], 0)
                launch = status["session"]
                stale = invoke("--session", "s-replaced", "trial", "--request-id", "t1", "--kind", "python",
                               "--site", "model.forward", "--variant", "observe", check=False)
                self.assertEqual(stale["code"], "STALE_SESSION")
                self.assertEqual(invoke("status")["transactions_started"], 0)
                import httpx
                from tests.test_reference import reference
                frozen = root / "stock.json"
                frozen.write_text(json.dumps(reference()), encoding="utf-8")
                admin_socket = root / "dev" / "admin.sock"
                self.assertEqual(admin_socket.stat().st_mode & 0o777, 0o600)
                with httpx.Client(transport=httpx.HTTPTransport(uds=str(admin_socket)),
                                  base_url="http://localhost") as http:
                    endpoint = "/v1/admin/engine"
                    self.assertEqual(http.get(endpoint).json()["revision"], 0)
                    spec = {"code": [{"target": "model.forward", "kind": "forward", "source": "observe"}]}
                    preview = http.put(endpoint, json={"spec": spec, "dry_run": True})
                    self.assertEqual(preview.json()["level"], "L2", preview.text[:300])
                    self.assertEqual(http.get(endpoint).json()["revision"], 0)
                plan = invoke("plan", "--kind", "python", "--site", "model.forward", "--variant", "observe",
                              "--logprob-ref", str(frozen))
                self.assertEqual(plan["runtime"]["levels"], ["L2"])
                self.assertEqual(plan["logprob_ref"], reference())
                frozen.write_text("{}", encoding="utf-8")
                trial = invoke("--session", launch, "trial", "--plan", plan["plan_id"], "--request-id", "t1")
                self.assertEqual(trial["code"], "TRIAL_RESTORED")
                self.assertTrue(trial["evidence"]["logprob"]["restored"]["passed"])
                self.assertEqual(invoke("receipt", "--request-id", "t1"), trial)
                receipt = invoke("apply", "--trial", "t1", "--request-id", "pub")
                self.assertEqual(receipt["revision"], 1)
                self.assertTrue(invoke("apply", "--trial", "t1", "--request-id", "pub")["replayed"])
                self.assertEqual(invoke("status")["frontends"][0]["rollback_target"], "pub")
                self.assertEqual(invoke("rollback", "--to", "0")["revision"], 2)
                with httpx.Client(transport=httpx.HTTPTransport(uds=str(admin_socket)),
                                  base_url="http://localhost") as http:
                    value = {"spec": spec, "expected_revision": 2, "request_id": "http-pub",
                             "verify": {"smoke": True, "logprob_ref": reference()}}
                    applied = http.put(endpoint, json=value).json()
                    self.assertEqual(applied["revision"], 3, applied)
                    self.assertTrue(applied["verify"]["logprob"]["candidate"]["passed"])
                    self.assertTrue(http.put(endpoint, json=value).json()["replayed"])
                    self.assertEqual(http.put(endpoint, json={"spec": spec}).json()["code"], "NOOP")
                    self.assertEqual(len(http.get(endpoint).json()["history"]), 3)
                    self.assertEqual(invoke("rollback", "--to", "2")["revision"], 4)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=20)
            self.assertEqual(proc.returncode, 0, log.read_text()[-1200:])
            self.assertFalse((root / "dev" / "control.sock").exists())
            self.assertFalse(list((root / "dev").glob("s-*/api-*.sock")))
            old = invoke("--session", launch, "receipt", "--request-id", "pub", "--archived")
            self.assertEqual(old["code"], "ARCHIVED_RECEIPT")
            self.assertEqual(old["receipt"], receipt)

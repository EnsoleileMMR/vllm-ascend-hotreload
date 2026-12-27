"""Private management HTTP, signature scope and declarative guardrails."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock
import os

import httpx

from vllm_ascend_hotreload.live import approved
from vllm_ascend_hotreload.managed.admin import create_app, ENGINE
from vllm_ascend_hotreload.managed.controller import Controller


@unittest.skipUnless(os.name == "posix", "controller uses Unix sockets")
class Admin(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.c = Controller(self.root)
        self.env = {}
        app = create_app(self.c, self.env)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")
        self.addAsyncCleanup(self.http.aclose)

    async def test_status_and_detached_control_plane(self):
        self.assertEqual((await self.http.get("/v1/completions")).status_code, 404)
        self.assertEqual((await self.http.get("/openapi.json")).status_code, 404)
        res = await self.http.get(ENGINE)
        self.assertEqual((res.status_code, res.json()["code"]), (503, "STARTING"))

    async def test_optional_launch_precondition_rejects_before_discovery(self):
        self.c.discover = AsyncMock(return_value=[])
        for dry in (False, True):
            res = await self.http.put(ENGINE, json={"session": "s-expired", "spec": {}, "dry_run": dry})
            self.assertEqual((res.status_code, res.json()["code"]), (409, "STALE_SESSION"))
        self.c.discover.assert_not_awaited()
        current = await self.http.put(ENGINE, json={"session": self.root.name, "spec": {}, "dry_run": True})
        self.assertEqual(current.json()["code"], "STARTING")

    async def test_dry_run_no_write_and_mandatory_checks(self):
        spec = {"settings": {"max_num_seqs": 8}}
        self.c.handle = AsyncMock(return_value={"code": "PLANNED", "base_revision": 2,
                                               "runtime": {"levels": ["L1", "L2"]}, "spec": spec})
        res = await self.http.put(ENGINE, json={"spec": spec, "max_level": "L4", "dry_run": True})
        self.assertEqual((res.status_code, res.json()["level"], res.json()["revision"]), (200, "L2", 2))
        self.c.handle.assert_awaited_once_with({"action": "plan", "desired": spec, "max_level": "L4"})
        for invalid in [{"spec": spec, "dry_run": "true"}, {"spec": spec, "verify": {"smoke": False}},
                        {"spec": spec, "verify": {"unknown": 1}}, {"spec": spec, "extra": 1}]:
            self.assertEqual((await self.http.put(ENGINE, json=invalid)).status_code, 422)
        self.assertEqual((await self.http.put(ENGINE, json={"spec": "x"*25000})).status_code, 413)
        self.c.handle.assert_awaited_once()

    async def test_only_signed_bounded_grants_for_exact_target(self):
        key = self.root / "key"
        public = approved.keygen(key)
        remote = self.root / "remote"
        remote.mkdir(mode=0o700)
        self.env.update(RSI_LIVE_PROFILE="test", RSI_LIVE_PUBKEY_HEX=public, RSI_LIVE_STORE=str(remote))
        source = self.root / "entry.py"
        source.write_text("def replace(original, *args, **kwargs):\n    return original(*args, **kwargs)\n")
        store = self.root / "offline"
        sha = approved.publish(store=store, key=key, profile="test", kind="python",
                               site="runner.sample", file=source)
        signed = next(store.glob("*.grant")).read_bytes()
        fields = {"site": "runner.sample", "kind": "python", "sha256": sha}
        headers = {"Content-Type": "application/octet-stream"}

        async def upload(payload, params=fields):
            return await self.http.post(ENGINE + "/packages", content=payload, params=params, headers=headers)

        self.assertEqual((await upload(b"untrusted")).status_code, 403)
        self.assertEqual((await upload(signed, {**fields, "site": "model.forward"})).status_code, 403)
        self.assertEqual(list(remote.iterdir()), [])
        self.assertEqual((await upload(signed)).json()["sha256"], sha)
        self.assertEqual((await upload(signed)).status_code, 200)
        self.assertEqual(next(remote.glob("*.grant")).read_bytes(), signed)
        approved.revoke(store=remote, key=key, profile="test", kind="python", site="runner.sample", variant=sha)
        self.assertEqual((await upload(signed)).status_code, 403)

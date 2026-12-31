"""Old request IDs must not be interpreted against another launch."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.managed.cli import message, parse, request
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.receipts import Records, archived


class SessionFlags(unittest.IsolatedAsyncioTestCase):
    def test_live_and_offline_queries(self):
        args = ["--target", "dev", "--session", "s-123", "receipt", "--request-id", "op-4"]
        self.assertEqual(message(parse(args)), {"request_id": "op-4", "session": "s-123"})
        self.assertTrue(message(parse([*args, "--archived"]))["archived"])
        self.assertEqual(message(parse(["--target", "dev", "status"])), {})

    async def test_offline_never_forwards_writes(self):
        with patch("vllm_ascend_hotreload.managed.cli.call", new_callable=AsyncMock) as live:
            with self.assertRaises(ValueError):
                await request("dev", "apply", session="s-old", request_id="a", archived=True)
            with self.assertRaises(ValueError):
                await request("dev", "receipt", request_id="a", archived=True)
            for label in ("../other", "s-.", "s-foo/transactions", "s-", "", None):
                with self.assertRaises(ValueError):
                    await request("dev", "receipt", archived=True, session=label, request_id="a")
            live.assert_not_awaited()


@unittest.skipUnless(os.name == "posix", "private Unix directories")
class ReceiptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.home = Path(t.name).resolve()
        env = patch.dict(os.environ, ASCEND_HOTRELOAD_HOME=str(self.home))
        env.start()
        self.addCleanup(env.stop)
        self.root = self.home / "dev"
        self.root.mkdir(mode=0o700)
        self.path = self.root / "s-old"
        self.path.mkdir(mode=0o700)
        self.records = Records(self.path)

    def test_interrupted_evaluation_reports_both_inner_receipts(self):
        self.records.save("eval", "f", dict(code="IN_PROGRESS", request_id="eval",
                          evaluation=dict(publication="apply", planned_rollback="undo")))
        self.records.save("apply", "a", dict(code="COMMITTED", request_id="apply", revision=3))
        result = archived("dev", "s-old", "eval")
        self.assertEqual(result["related_receipts"]["publication"]["revision"], 3)
        self.assertEqual(result["related_receipts"]["rollback"]["code"], "UNKNOWN_REQUEST")
        self.records.save("undo", "b", dict(code="ROLLED_BACK", request_id="undo",
                                            revision=4, restored_revision=2))
        result = archived("dev", "s-old", "eval")
        self.assertEqual(result["related_receipts"]["rollback"]["restored_revision"], 2)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertFalse(result["live_revision_verified"])

    def test_archive_does_not_upgrade_incomplete_decisions(self):
        self.records.save("write", "f", {"code": "IN_PROGRESS", "decision": "commit", "request_id": "write"})
        result = archived("dev", "s-old", "write")
        self.assertEqual((result["code"], result["last_confirmed"]), ("RECOVERY_REQUIRED", "IN_PROGRESS"))
        self.assertEqual(result["receipt"]["decision"], "commit")
        self.assertEqual(archived("dev", "s-other", "write")["code"], "UNKNOWN_REQUEST")
        self.assertFalse((self.root / "s-other").exists())
        self.assertEqual(archived("dev", "s-old", "missing")["code"], "UNKNOWN_REQUEST")

    def test_mismatched_files_and_symlinks(self):
        self.records.save("a", "f", {"request_id": "b", "code": "COMMITTED"})
        with self.assertRaises(ValueError):
            archived("dev", "s-old", "a")
        (self.root / "s-link").symlink_to(self.path)
        with self.assertRaises(ValueError):
            archived("dev", "s-link", "a")
        self.records._path("b").symlink_to(self.records._path("a"))
        with self.assertRaises(OSError):
            archived("dev", "s-old", "b")

    async def test_launch_check_precedes_replay_and_discovery(self):
        c = Controller(self.path)
        c.discover = AsyncMock(return_value=[])
        self.records.save("job", "f", {"request_id": "job", "code": "COMMITTED"})
        self.assertEqual((await c.handle({"action": "receipt", "session": "s-old", "request_id": "job"}))["code"],
                         "COMMITTED")
        for op in ("status", "plan", "trial", "apply", "rollback", "receipt"):
            result = await c.handle({"action": op, "session": "s-new", "request_id": "job"})
            self.assertEqual(result["code"], "STALE_SESSION")
        self.assertEqual(c.transactions_started, 0)
        c.discover.assert_not_awaited()

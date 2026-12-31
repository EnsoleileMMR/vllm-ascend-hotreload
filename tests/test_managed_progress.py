"""Phase observation never substitutes for a commit or recovery acknowledgment."""
import asyncio
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.live import transaction
from vllm_ascend_hotreload.managed import progress, reference
from vllm_ascend_hotreload.managed.controller import Controller
from tests.test_reference import reference as example


class EngineActivity(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_scoring_keeps_context_when_secondary_drain_fails(self):
        c = NS(managed=True, gate=NS(open=False), group=None)
        progress.begin(c, "task1", "apply")
        seen = []

        async def stall(*args, **kwargs):
            seen.append(progress.snapshot(c))
            raise asyncio.TimeoutError("no output")

        with patch.object(transaction, "resume", AsyncMock()), patch.object(transaction, "_batch", stall), \
                patch.object(transaction, "pause", AsyncMock(side_effect=asyncio.TimeoutError)):
            with self.assertRaises(asyncio.TimeoutError):
                await reference.probe(c, example(), {}, "candidate")
        error = {"code": "QUARANTINED"}
        progress.finish(c, error)
        first = error["failure_at"]["first_error"]
        self.assertEqual(error["failure_at"]["phase"], "reference.candidate")
        self.assertEqual(error["failure_at"]["step"], "confirm_drain")
        self.assertEqual(first["error_type"], type(asyncio.TimeoutError()).__name__)
        self.assertEqual(first["request_id"], "task1")
        self.assertEqual(first["step"], "score_prompt")
        self.assertEqual(first["sequence"], 1)
        self.assertEqual(first["total"], len(example()["tokens"]))
        self.assertEqual(seen[0]["phase"], first["phase"])
        self.assertIsNone(progress.snapshot(c))

    async def test_status_only_reports_the_current_operation(self):
        owner = Controller.__new__(Controller)
        c = NS(managed=True)
        progress.begin(c, "a", "trial")
        progress.mark(c, "rebuild", phase="candidate")
        owner.companion = None
        owner.transactions_started = 1
        owner.fixtures_only = False
        owner.folder = NS(name="session")
        owner.lock = asyncio.Lock()
        owner.uncertain = "a"
        owner.discover = AsyncMock(return_value=[(None, {"code": "BUSY", "operation": progress.snapshot(c)})])
        async with owner.lock:
            status = await owner.handle({"action": "status"})
            self.assertEqual(status["operation"]["step"], "rebuild")
            self.assertEqual(status["code"], "BUSY")
            self.assertEqual(status["pending_recovery"], "a")
            owner.uncertain = "other"
            self.assertIsNone((await owner.handle({"action": "status"}))["operation"])

    def test_no_activity_or_timing_overhead_on_idle_requests(self):
        c = NS(managed=False)
        with patch.object(progress.time, "monotonic", side_effect=AssertionError):
            progress.begin(c, "a", "trial")
            progress.mark(c, "rebuild")
            self.assertIsNone(progress.snapshot(c))
            progress.finish(c, {})
        c.managed = True
        progress.begin(c, "op", "rollback")
        result = {"code": "ROLLED_BACK"}
        progress.finish(c, result)
        self.assertIsNone(progress.snapshot(c))
        self.assertEqual(result, {"code": "ROLLED_BACK"})

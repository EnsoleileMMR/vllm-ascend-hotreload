"""The admission queue exists only on a managed frontend during a change."""
import asyncio
import unittest

from vllm_ascend_hotreload.live.plugin import Admission, Gate
from vllm_ascend_hotreload.managed.cli import parse


class OpenGateMeasurement(unittest.IsolatedAsyncioTestCase):
    async def test_callbacks_are_not_wrapped_per_chunk(self):
        from benchmarks.managed_admission import measure
        for chunks in (1, 64):
            result = await measure(iterations=3, rounds=3, chunks=chunks)
            self.assertEqual(result["chunks"], chunks)
            self.assertEqual(len(result["samples"]), 3)
            self.assertIn("extra_ns", result["median_ns_per_request"])
        with self.assertRaises(ValueError):
            await measure(iterations=0)


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.gate = Gate(capacity=2, timeout=1)
        self.gate.open = False
        self.arrivals = []
        self.sent = []

        async def inference(scope, receive, send):
            self.assertTrue(self.gate.open)
            self.assertFalse(self.gate.idle.is_set())
            self.arrivals.append(scope["id"])

        self.app = Admission(inference, self.gate, exempt_management=False)

    async def send(self, event):
        self.sent.append(event)

    async def arrive(self, n, type_="http"):
        return await self.app({"type": type_, "path": "/v1/completions", "id": n}, None, self.send)

    async def waiting(self, n):
        for _ in range(100):
            if self.gate.waiting == n:
                return
            await asyncio.sleep(0)
        self.fail(f"expected {n} waiters, got {self.gate.snapshot()}")

    async def test_consecutive_fences_do_not_leak_a_request(self):
        first = asyncio.create_task(self.arrive(1))
        second = asyncio.create_task(self.arrive(2))
        await self.waiting(2)
        self.assertTrue(self.gate.idle.is_set())
        self.assertEqual(self.gate.requests, 0)
        self.gate.open = True
        self.gate.open = False
        for _ in range(4):
            await asyncio.sleep(0)
        self.assertFalse(first.done() or second.done())
        self.gate.open = True
        await asyncio.gather(first, second)
        self.assertCountEqual(self.arrivals, [1, 2])
        self.assertEqual(self.sent, [])
        self.assertTrue(self.gate.idle.is_set())
        self.assertEqual(self.gate.waiting, 0)
        self.assertEqual(self.gate.held, 2)

    async def test_cancelled_waiter_releases_its_slot(self):
        self.gate.capacity = 1
        first = asyncio.create_task(self.arrive(1))
        await self.waiting(1)
        await self.arrive(2)
        self.assertEqual(self.sent[0]["status"], 503)
        self.assertIn((b"retry-after", b"1"), self.sent[0]["headers"])
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(self.gate.waiting, 0)
        third = asyncio.create_task(self.arrive(3))
        await self.waiting(1)
        self.gate.open = True
        await third
        self.assertEqual(self.arrivals, [3])
        self.assertEqual(self.gate.rejected, 1)

    async def test_timeout_and_websocket_refusal(self):
        self.gate.timeout = .01
        await self.arrive(1)
        self.assertEqual(self.gate.expired, 1)
        self.assertEqual(self.sent[0]["status"], 503)
        await self.arrive(2, "websocket")
        self.assertEqual(self.sent[-1], {"type": "websocket.close", "code": 1013})
        self.assertEqual(self.gate.waiting, 0)
        self.assertEqual(self.gate.held, 1)
        self.assertFalse(self.arrivals)

    async def test_quarantine_unblocks_waiters_without_running_the_model(self):
        first = asyncio.create_task(self.arrive(1))
        await self.waiting(1)
        self.gate.quarantine()
        self.gate.open = True
        await asyncio.wait_for(first, .5)
        await self.arrive(2)
        self.assertFalse(self.gate.open)
        self.assertEqual(self.gate.rejected, 2)
        self.assertFalse(self.arrivals)
        self.assertEqual(self.gate.waiting, 0)

    async def test_native_options_follow_separator(self):
        args = parse(["serve", "--name", "dev", "--queue-capacity", "0", "--queue-timeout", "8",
                      "--", "vllm", "serve", "model", "--max-num-seqs", "10"])
        self.assertEqual((args.queue_capacity, args.queue_timeout), (0, 8))
        self.assertEqual(args.native, ["vllm", "serve", "model", "--max-num-seqs", "10"])

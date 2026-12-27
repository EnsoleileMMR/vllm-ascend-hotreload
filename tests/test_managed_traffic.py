"""Admission evidence must cover requests, all frontend lifetimes and the transaction."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import managed_traffic as traffic


def state():
    return {"code": "GROUP_READY", "session": "s-ready", "revision": 2, "transactions_started": 3,
            "frontends": [{"instance": str(i), "pid": 80 + i, "topology": {"api": 2}, "serving_port": 8000,
                           "publications": [], "requests": 0,
                           "admission": {"capacity": 8, "open": True, "quarantined": False, "expired": 0,
                                         "held": 3, "waiting": 0, "rejected": 0}} for i in range(2)]}


TRIAL = {"code": "TRIAL_RESTORED", "revision": 2, "request_id": "tr", "baseline_restored": True}


class Traffic(unittest.IsolatedAsyncioTestCase):
    def test_success_code_cannot_hide_dropped_or_undrained_requests(self):
        before = state()
        after = state()
        after["transactions_started"] += 1
        for f in after["frontends"]:
            f["admission"]["held"] += 2
        self.assertEqual(traffic.assess(before, after, TRIAL, 4, 8000), [2, 2])
        for change in ({"waiting": 1}, {"held": 4}, {"quarantined": True}, {"expired": 1},
                       {"open": False}, {"rejected": 1}):
            broken = deepcopy(after)
            broken["frontends"][1]["admission"].update(change)
            with self.assertRaises(ValueError):
                traffic.assess(before, broken, TRIAL, 4, 8000)
        for changed in (dict(after, revision=3), dict(after, transactions_started=6),
                        dict(after, session="s-restarted"), dict(after, frontends=after["frontends"][:1])):
            with self.assertRaises(ValueError):
                traffic.assess(before, changed, TRIAL, 4, 8000)
        for reply in (dict(TRIAL, replayed=True), dict(TRIAL, baseline_restored=False)):
            with self.assertRaises(ValueError):
                traffic.assess(before, after, reply, 4, 8000)

    async def exercise(self, *, different=False, unstable=False):
        live = state()
        held = asyncio.Event()
        done = asyncio.Event()
        calls = 0

        async def control(target, action, **fields):
            if action == "status":
                return deepcopy(live)
            self.assertEqual((target, fields["session"]), ("dev", "s-ready"))
            if action == "receipt":
                return TRIAL if done.is_set() else {"code": "UNKNOWN_REQUEST"}
            self.assertEqual((action, fields["on_busy"], fields["expected_revision"]), ("trial", "drain", 2))
            for row in live["frontends"]:
                row["admission"]["open"] = False
            live["transactions_started"] += 1
            await asyncio.wait_for(held.wait(), 3)
            for row in live["frontends"]:
                row["admission"].update(open=True, waiting=0)
            done.set()
            return TRIAL

        async def wave(*args):
            nonlocal calls
            calls += 1
            n = calls
            row = live["frontends"][n % 2]
            if n == 6:
                row["requests"] = 1
                await asyncio.wait_for(held.wait(), 3)
                row["requests"] = 0
            elif 7 <= n <= 10:
                self.assertFalse(row["admission"]["open"])
                row["admission"]["held"] += 1
                row["admission"]["waiting"] += 1
                if n == 10:
                    held.set()
                await asyncio.wait_for(done.wait(), 3)
            answer = "serial" if n in (1, 6, 15) else "burst"
            if (different and n == 8) or (unstable and n == 13):
                answer = "drift"
            return [(answer, 22.0, 1.1)]

        params = SimpleNamespace(target="dev", timeout=5, plan="test", request_id="tr", tokens=16, model="q", queued=4)
        with patch.object(traffic, "request", control), patch.object(traffic, "_wave", wave):
            return await traffic.probe(None, params, 8000)

    async def test_two_frontends_with_waiting_streams(self):
        result = await self.exercise()
        self.assertEqual(result["code"], "VERIFIED")
        self.assertEqual(result["held_per_frontend"], [2, 2])
        self.assertEqual(result["answer_match"], [True] * 6)
        self.assertEqual(result["queued_match_serial"], [False] * 4)

    async def test_burst_variability_never_looks_like_a_pass(self):
        result = await self.exercise(unstable=True)
        self.assertEqual(result["code"], "INCONCLUSIVE")
        self.assertEqual(result["burst_controls_match"].count(False), 1)

    async def test_changed_token_hash_is_not_availability_success(self):
        result = await self.exercise(different=True)
        self.assertEqual(result["code"], "OUTPUT_MISMATCH")
        self.assertEqual(result["answer_match"].count(False), 1)

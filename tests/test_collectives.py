"""Group transport uses the complete membership, including independent DP engines."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.test_live_scheduler import Core
from vllm_ascend_hotreload.live.transaction import Refused, Uncertain, ranks
from vllm_ascend_hotreload.live_scheduler import _install
from vllm_ascend_hotreload.managed.collectives import AllCores, eligible
from vllm_ascend_hotreload.managed.planner import Plan

TOPOLOGY = {"dp": 2, "tp": 4, "pcp": 1, "api": 2, "nodes": 1, "pp": 1}


class Transport:
    def __init__(self):
        class Engine(Core):
            def collective_rpc(self, method, timeout, args, kwargs):
                action, data, ack = args
                assert method == "live_reload_action"
                if self.adapter:
                    return self.adapter(action, data, ack)
                return [{"rank": i, "ok": True, "rsi_ack": ack} for i in reversed(range(4))]

        _install(Engine)
        self.cores = [Engine(), Engine()]
        for i, e in enumerate(self.cores):
            e.engine_index = i
            e.adapter = None
            e.vllm_config.parallel_config.tensor_parallel_size = 4
        self.members = [0, 1]
        self.calls = []
        self.inject = lambda p, r: None

    def get_engine_ranks(self):
        return list(self.members)

    async def call_utility_async(self, *args):
        raise AssertionError("first-engine-only API must never be used")

    async def call_utility_all_async(self, name, payload):
        assert name == "rsi_group"
        self.calls.append(payload)
        result = [e.rsi_group(payload) for e in self.cores]
        self.inject(payload, result)
        return result[::-1]


class GroupTransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        key = "ASCEND_HOTRELOAD_SESSION"
        if key in os.environ:
            self.addCleanup(os.environ.__setitem__, key, os.environ[key])
        else:
            self.addCleanup(os.environ.pop, key, None)
        os.environ[key] = "/isolated"
        self.transport = Transport()
        self.client = NS(engine_core=self.transport, vllm_config=self.transport.cores[0].vllm_config)
        self.group = AllCores(self.client, TOPOLOGY)
        self.c = NS(group=self.group)

    async def test_entire_dp2_tp4_group_and_frozen_plan(self):
        rows = await ranks(self.c, "status")
        self.assertEqual([row["rank"] for row in rows], list(range(8)))
        self.assertEqual(self.group.identity()[1]["workers"], [4, 5, 6, 7])
        runtime = {"site": "model.forward", "levels": ["L0"], "scope": "engine_group",
                   "cores": self.group.identity()}
        state = {"instance": "id", "revision": 0, "topology": TOPOLOGY, "features": {}}
        plan = Plan.create(state, {}, runtime, "L4").as_dict()
        self.assertEqual(plan["modify"], [f"worker:{d}:{t}" for d in range(2) for t in range(4)])
        self.assertEqual(plan["fence"][:4], ["api:0", "api:1", "engine:0", "engine:1"])
        self.assertEqual(len(plan["verify"]), 12)

    async def test_membership_changes_during_or_before_request(self):
        for bad in ([1], [0, 0], [1, 0], [False, 1]):
            self.transport.members = bad
            with self.assertRaises(Uncertain):
                await ranks(self.c, "status")
        self.assertFalse(self.transport.calls)
        self.transport.members = [0, 1]
        self.transport.inject = lambda p, r: self.transport.members.pop()
        with self.assertRaises(Uncertain):
            await ranks(self.c, "status")

    async def test_missing_duplicate_and_late_acknowledgments(self):
        for corrupt in (lambda p, r: r.pop(),
                        lambda p, r: r[1].update(dp=0),
                        lambda p, r: r[1].update(core=r[0]["core"]),
                        lambda p, r: r[1].update(call="late"),
                        lambda p, r: r[0]["result"].pop(),
                        lambda p, r: r[1]["result"][1].update(rank=3),
                        lambda p, r: r[1]["result"][2].update(rsi_ack=r[0]["result"][2]["rsi_ack"]),
                        lambda p, r: r[0]["result"][2].update(rsi_ack={"call": "late"})):
            with self.subTest(corrupt=corrupt):
                self.transport.inject = corrupt
                with self.assertRaises(Uncertain):
                    await ranks(self.c, "status")

    async def test_refusal_on_one_rank_and_ownership_change(self):
        await ranks(self.c, "status")
        self.transport.inject = lambda p, r: r[1]["result"][0].update(ok=False, error="not registered")
        with self.assertRaisesRegex(Refused, "rank 7"):
            await ranks(self.c, "plan")
        self.transport.inject = lambda p, r: None
        self.transport.cores[1]._rsi_identity = "replacement"
        with self.assertRaises(Uncertain):
            await ranks(self.c, "status")

    async def test_every_scheduler_must_acknowledge_draining(self):
        await ranks(self.c, "status")
        with self.assertRaises(Uncertain):
            await ranks(self.c, "install")
        self.transport.cores[0].pause_generation("wait")
        with self.assertRaises(Uncertain):
            await self.group.scheduler("status", {})
        self.transport.cores[1].pause_generation("wait")
        state = await self.group.scheduler("status", {})
        self.assertTrue(state["drained"])
        self.assertEqual(len(state["per_core_metrics"]), 2)
        self.assertEqual(len(await ranks(self.c, "install")), 8)

    async def test_partial_scheduler_install_compensates_all_cores_before_release(self):
        for e in self.transport.cores:
            e.pause_generation("wait")
        await self.group.scheduler("status", {})
        second = self.transport.cores[1]._rsi_live_limits
        original = second._write

        def decline(target):
            if target[0] == 4:
                raise ValueError("one core refused")
            original(target)

        with patch.object(second, "_write", side_effect=decline):
            with self.assertRaises(Refused):
                await self.group.scheduler("apply", {"expected_epoch": 0, "max_num_active_reqs": 4})
        for engine in self.transport.cores:
            self.assertIsNone(engine._rsi_limits_pending)
            self.assertEqual(engine._rsi_live_limits.epoch, 0)
            self.assertEqual(engine.scheduler.max_num_active_reqs, 8)
        state = await self.group.scheduler("apply", {"expected_epoch": 0, "max_num_active_reqs": 4})
        self.assertEqual((state["epoch"], state["max_num_active_reqs"]), (1, 4))
        state = await self.group.scheduler("rollback", {"expected_epoch": 1})
        self.assertEqual((state["epoch"], state["max_num_active_reqs"]), (2, 8))

    async def test_stale_limits_transaction_is_rejected_before_any_install(self):
        for e in self.transport.cores:
            e.pause_generation("wait")
        await self.group.scheduler("status", {})
        with self.assertRaises(Uncertain):
            await self.group.scheduler("apply", {"expected_epoch": 1, "max_num_active_reqs": 4})
        self.assertNotIn("install", [payload["action"] for payload in self.transport.calls])

    def test_eligibility_is_metadata_only(self):
        info = {"topology": TOPOLOGY, "restrictions": ["needs_group_coordinator"]}
        self.assertFalse(eligible(self.client, info))
        for name in ("add_request", "resume_generation", "pause_generation",
                     "is_paused", "get_num_unfinished_requests"):
            setattr(self.client, name, lambda: None)
        self.assertTrue(eligible(self.client, info))
        info["restrictions"].append("unverified_kv_transfer")
        self.assertFalse(eligible(self.client, info))
        self.assertFalse(self.transport.calls)

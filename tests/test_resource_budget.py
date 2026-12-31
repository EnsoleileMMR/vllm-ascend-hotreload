"""CPU coverage of the actual admission, Worker and restore paths."""
import os
import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests import test_engine_group as group
from tests import test_live_transaction as sim
from tests.test_device_programs import Driver, package
from vllm_ascend_hotreload.live import programs, transaction, worker
from vllm_ascend_hotreload.live.resource_budget import MIB, inspect_budget
from vllm_ascend_hotreload.managed.quick import compact


class Budget(unittest.IsolatedAsyncioTestCase):
    create = sim.Transactions.create
    body = sim.Transactions.body
    apply = sim.Transactions.apply
    undo = sim.Transactions.undo
    assert_clean = sim.Transactions.assert_clean

    def setUp(self):
        sim.Transactions.setUp(self)
        self.env = self.enterContext(patch.dict(os.environ, RSI_LIVE_MAX_PENDING_PROGRAMS="2",
                                                RSI_LIVE_MIN_FREE_MIB="128"))
        torch.npu.mem_get_info = Mock(return_value=(512 * MIB, 1024 * MIB))

    def attach_program(self, participant, driver, held=None):
        participant.programs = programs.Registry(driver)
        build = participant._candidate
        hold_next = iter((True, True))

        def candidate(*args, **kwargs):
            result = build(*args, **kwargs)
            if held is None:
                programs.preparing().bind(None, package()[0], b"program")
            else:
                class Compiled:
                    kernel = b"experiment"

                obj = Compiled()
                obj.module = driver.load(obj.kernel)
                programs.preparing().take_jit(obj, weakref.ref(obj), driver.context())
                if next(hold_next, False):
                    held.append(obj)
            return result

        self.enterContext(patch.object(participant, "_candidate", side_effect=candidate))

    async def trial(self, rid):
        return await self.control.handle("trial", self.body(rid))

    async def test_one_rank_vetoes_before_any_install_or_private_load(self):
        driver = Driver()
        self.attach_program(self.client.workers[0].participant, driver)
        torch.npu.mem_get_info.side_effect = [(512 * MIB, 1024 * MIB), (127 * MIB, 1024 * MIB)]
        code, result = await self.trial("pressure")
        self.assertEqual((code, result["outcome"]), (409, "RESOURCE_BUDGET"))
        self.assertFalse(driver.events)
        self.assertEqual(self.client.calls["prepare"], 0)
        self.assertEqual(self.client.calls["install"], 0)
        self.assertEqual(self.client.calls["abort"], 0)
        self.assert_clean()
        view = compact({"code": "REJECTED", "evidence": result})
        blocked = view["resource_budget"]["blocked"]
        self.assertEqual([(r["rank"], r["blocked"]) for r in blocked], [(1, ["free_hbm"])])
        self.assertNotIn("baseline_restored", view)

    async def test_last_worker_of_second_dp_replica_blocks_then_recovers(self):
        self.env["ASCEND_HOTRELOAD_SESSION"] = "simulated"
        # The two outer API gates are already fenced by the group coordinator.
        engines = group.Engines([NS(open=False), NS(open=False)])
        peer = group.EnginePeer(engines, group.INFO)
        self.assertEqual((await peer.read("plan", sim.CODE))["code"], "OK")
        torch.npu.mem_get_info.side_effect = [(512 * MIB, 1024 * MIB)] * 3 + [(1, 1024 * MIB)]
        result = await peer.write("trial", {**sim.CODE, "request_id": "one-low"})
        self.assertEqual(result["code"], "REJECTED", result)
        self.assertEqual([w["rank"] for w in result["resource_budget"]["blocked"]], [3])
        self.assertNotIn("prepare", [call["action"] for call in engines.engine_core.calls])
        self.assertFalse(engines.paused)
        self.assertTrue(peer.control.gate.open)
        torch.npu.mem_get_info.side_effect = None
        trial = await peer.write("trial", {**sim.CODE, "request_id": "all-clear"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", trial)
        self.assertEqual(trial["resource_budget"]["workers"], 4)
        self.assertEqual(len(trial["restoration"]["workers"]), 4)
        self.assertTrue(all(w.participant.active is None for dp in engines.workers for w in dp))

    async def test_release_and_restoration_are_distinct_and_retried_only_when_safe(self):
        self.create(())
        held = []
        self.attach_program(self.client.workers[0].participant, Driver())
        self.attach_program(self.client.workers[1].participant, Driver(), held)
        for i in (1, 2):
            code, result = await self.trial("candidate-" + str(i))
            self.assertEqual(code, 200, result)
            self.assertTrue(result["baseline_restored"])
            self.assert_clean()
            summary = compact({"code": result["code"], "evidence": result})["device_programs"]
            self.assertEqual(summary["pending"], {"triton_reference": i})
            retired = summary["retired"]
            self.assertEqual(retired["private_status"], "pending")
            self.assertEqual(retired["closed"], {"native": 1})
            self.assertEqual(retired["pending"], {"triton_reference": 1})
            self.assertEqual(retired["pending_code_bytes"], 8192)
            self.assertEqual(result["resource_budget"]["pending"], i - 1)
        count = self.client.calls["prepare"]
        code, refused = await self.trial("full")
        self.assertEqual((code, refused["outcome"]), (409, "RESOURCE_BUDGET"))
        self.assertEqual(self.client.calls["prepare"], count)
        self.assert_clean()
        held.clear()
        # Read-only status must not change lifetimes. A new candidate may
        # reclaim both earlier programs before it decides whether to proceed.
        await self.control.handle("status", {})
        self.assertEqual(len(self.client.workers[1].participant.programs.pending), 2)
        code, result = await self.trial("after-drain")
        self.assertEqual(code, 200, result)
        self.assertEqual(result["resource_budget"]["pending"], 0)
        summary = compact({"code": result["code"], "evidence": result})["device_programs"]
        self.assertEqual(summary["closed"], {"native": 3, "triton": 3})
        self.assertEqual(summary["retired"]["private_status"], "released")
        self.assertEqual(summary["retired"]["closed"], {"native": 1, "triton": 1})
        self.assert_clean()

    async def test_incomplete_device_drain_is_not_a_deferred_reference(self):
        self.create(())
        driver = Driver()
        self.attach_program(self.client.workers[1].participant, driver)
        with patch.object(driver, "synchronize", side_effect=RuntimeError):
            code, result = await self.trial("no-fence")
            self.assertEqual(code, 200, result)
            count = self.client.calls["prepare"]
            code, refused = await self.trial("still-no-fence")
            self.assertEqual(code, 409)
            self.assertEqual(refused["resource_budget"]["blocked"][0]["blocked"], ["queue_not_drained"])
            self.assertEqual(self.client.calls["prepare"], count)
        self.assertEqual((await self.trial("now-drained"))[0], 200)

    async def test_rollback_does_not_need_budget_for_a_new_version(self):
        code, _ = await self.apply()
        self.assertEqual(code, 200)
        torch.npu.mem_get_info.side_effect = AssertionError("rollback inspected a candidate budget")
        for rank in self.client.workers:
            rank.participant.rss_limit_kb = 1
        with patch.object(worker, "_memory", return_value={"rss_kb": 1000}):
            code, result = await self.undo()
        self.assertEqual((code, result["code"]), (200, "ROLLED_BACK"))
        self.assert_clean()

    async def test_rollback_receipt_matches_only_the_outgoing_workers_and_revision(self):
        self.create(())
        for rank in self.client.workers:
            self.attach_program(rank.participant, Driver())
        code, applied = await self.apply()
        self.assertEqual(code, 200, applied)
        code, result = await self.undo()
        self.assertEqual(code, 200, result)
        tx = applied["activation_tx"]
        self.assertEqual(result["retiring"], [{"rank": 0, "tx": tx}, {"rank": 1, "tx": tx}])

        def state():
            view = compact({"code": "ROLLED_BACK", "evidence": result})
            return view["device_programs"].get("retired", {}).get("private_status")

        self.assertEqual(state(), "released")
        receipt = result["workers"][1]["programs"].pop("retired")
        self.assertEqual(state(), "unconfirmed")
        result["workers"][1]["programs"]["retired"] = receipt
        receipt["tx"] = "older-experiment"
        self.assertEqual(state(), "unconfirmed")
        # A scheduler-only rollback can see prior retirements in status.
        del result["retiring"]
        self.assertIsNone(state())
        self.assert_clean()

    async def test_retry_receipts_do_not_share_the_successful_attempts_release(self):
        self.create(())
        self.attach_program(self.client.workers[0].participant, Driver())
        _, failed = await self.apply("failed", reject_rank=1)
        self.assertIn("aborted", failed)
        code, trial = await self.trial("next-attempt")
        self.assertEqual(code, 200, trial)
        first = {**failed, "attempt": 1, "outcome": "NOT_HIT", "missing": ["launch"], "probe_rows": [2],
                 "seconds": 0.1}
        trial["retries"] = [first]

        def receipts():
            view = compact({"code": "TRIAL_RESTORED", "evidence": trial})
            return tuple(row["device_programs"]["retired"]["private_status"]
                         for row in (view["retries"][0], view))

        self.assertEqual(receipts(), ("released", "released"))
        first["activation_tx"] = trial["activation_tx"]
        self.assertEqual(receipts(), ("unconfirmed", "released"))
        self.assert_clean()

    async def test_missing_telemetry_rejects_an_explicit_reserve_without_mutation(self):
        torch.npu.mem_get_info.side_effect = RuntimeError("unavailable")
        code, rejected = await self.trial("unknown")
        self.assertEqual(code, 409)
        self.assertEqual(rejected["resource_budget"]["blocked"][0]["blocked"], ["hbm_unknown"])
        self.assertFalse(self.client.calls["prepare"])
        self.assert_clean()
        self.env["RSI_LIVE_MIN_FREE_MIB"] = "0"
        self.assertEqual((await self.trial("no-floor"))[0], 200)

    def test_slot_exhaustion_does_not_prevent_reusing_an_existing_host(self):
        state = {"pending": {}, "pending_code_bytes": 0, "pending_unknown": 0}
        memory = {"extension_slots_free": 0, "rss_kb": 15}
        self.assertFalse(inspect_budget(state, memory, 16, torch.npu)["blocked"])
        self.assertEqual(inspect_budget(state, memory, 15, torch.npu)["blocked"], ["host_rss"])
        self.env["RSI_LIVE_MAX_PENDING_PROGRAMS"] = "-1"
        self.assertEqual(inspect_budget(state, memory, 0, torch.npu)["blocked"], ["invalid_budget"])

    def test_default_headroom_check_is_only_needed_for_pending_loads(self):
        del self.env["RSI_LIVE_MIN_FREE_MIB"]
        state = {"pending": {}, "pending_code_bytes": 0, "pending_unknown": 0}
        memory = {"extension_slots_free": 8}
        self.assertFalse(inspect_budget(state, memory, 0, torch.npu)["blocked"])
        torch.npu.mem_get_info.assert_not_called()
        state.update(pending={"triton_reference": 1}, pending_unknown=1)
        self.assertFalse(inspect_budget(state, memory, 0, torch.npu)["blocked"])
        torch.npu.mem_get_info.return_value = (255 * MIB, 1024 * MIB)
        self.assertEqual(inspect_budget(state, memory, 0, torch.npu)["blocked"], ["free_hbm"])
        torch.npu.mem_get_info.side_effect = RuntimeError()
        self.assertEqual(inspect_budget(state, memory, 0, torch.npu)["blocked"], ["hbm_unknown"])


class FullEvidence(unittest.TestCase):
    def test_sixtieth_program_is_checked_even_with_only_32_bindings_in_rpc(self):
        registry = programs.Registry(Driver())
        rev = programs.Revision(registry, "B")
        current = NS(_programs=rev)
        joint = {"native": {}}
        for i in range(60):
            code = f"kernel-{i}".encode()
            row = package(code)[0]
            entry = rev.bind(None, row, code)
            joint["native"][str(i)] = row["sha256"]
            entry.program.verified(False)
        rpc = registry.report(current, [], None)
        self.assertEqual(len(rpc["bindings"]), 32)
        with self.assertRaisesRegex(transaction.Refused, "incomplete"):
            transaction._check_program_evidence(rpc, joint)
        rpc["evidence"] = programs.verify_bindings(programs.active_bindings(current), joint)
        transaction._check_program_evidence(rpc, joint)
        view = compact({"code": "COMMITTED", "evidence": {"workers": [{"programs": rpc}]}})
        self.assertEqual(view["device_programs"]["observed"]["used"], 60)
        del joint["native"]["59"]
        with self.assertRaisesRegex(ValueError, "unverified native"):
            programs.verify_bindings(programs.active_bindings(current), joint)
        rpc["evidence"] = {"error": "unverified native program"}
        with self.assertRaisesRegex(transaction.Refused, "unverified native"):
            transaction._check_program_evidence(rpc, joint)

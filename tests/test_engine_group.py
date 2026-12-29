"""Two API sockets, two engine cores and four real CPU Worker phase machines."""
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from tests.test_collectives import Transport, TOPOLOGY
from tests.test_live_transaction import CODE, LIMITS, Rank, resources
from vllm_ascend_hotreload.live import transaction, worker
from vllm_ascend_hotreload.live.plugin import Gate
# Keep the modules under test loaded across patch.dict(sys.modules) cleanups.
from vllm_ascend_hotreload.managed import evaluator, restart_reference as ref
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.engine_group import EnginePeer
from vllm_ascend_hotreload.managed.frontends import ApiMember
from vllm_ascend_hotreload.managed.ipc import listen

INFO = {"topology": {**TOPOLOGY, "tp": 2}, "features": {"prefix_cache": True}}


class Queue:
    def __init__(self, rid, n):
        self.request_id = rid
        self.n, self.released = n, False

    async def get(self):
        assert self.released
        tokens = [3] * self.n
        scores = [{3: NS(logprob=-.3, rank=1)}] * self.n
        return NS(finished=True, outputs=[NS(token_ids=tokens, logprobs=scores)])

    def close(self):
        pass


class Engines:
    def __init__(self, gates):
        self.gates = gates
        self.engine_core = Transport()
        self.workers = []
        self.queues = []
        self.waves = []
        self.cleared = 0
        for dp, core in enumerate(self.engine_core.cores):
            cfg = core.vllm_config
            cfg.parallel_config.data_parallel_size = 2
            cfg.parallel_config.tensor_parallel_size = 2
            cfg.model_config.max_model_len = 4096
            cfg.cache_config = NS(enable_prefix_caching=True)
            self.workers.append([Rank(i, (1, 2)) for i in range(2)])
            core.adapter = self.adapter(dp)
        self.vllm_config = self.engine_core.cores[0].vllm_config
        self.paused = False
        self.reject = None

    def adapter(self, dp):
        def call(action, body, ack):
            if action not in ("status", "plan", "sites", "source_targets", "boot_status"):
                assert self.paused and not any(g.open for g in self.gates)
            rows = []
            for w in self.workers[dp]:
                w._live_participant = w.participant
                if (dp, w.rank, action) == self.reject:
                    rows.append({"rank": w.rank, "ok": False, "error": "injected", "rsi_ack": ack})
                else:
                    rows.append(worker.LiveExtension.live_reload_action(w, action, body, ack))
            return rows[::-1]
        return call

    async def is_paused(self):
        return self.paused

    def get_num_unfinished_requests(self):
        return 0

    async def pause_generation(self, mode, clear_cache):
        assert not any(g.open for g in self.gates)
        for core in self.engine_core.cores:
            core.pause_generation(mode, clear_cache)
        self.paused = True

    async def reset_prefix_cache(self, reset_running_requests, reset_connector):
        assert self.paused and not reset_running_requests and not reset_connector
        self.cleared += 1
        return True

    async def add_request(self, rid, prompt, params, *, data_parallel_rank):
        assert self.paused and not any(g.open for g in self.gates)
        result = Queue(rid, params.max_tokens)
        self.queues.append((data_parallel_rank, prompt["prompt_token_ids"], result))
        return result

    async def resume_generation(self):
        for e in self.engine_core.cores:
            e.resume_scheduler()
        self.paused = False
        if self.queues:
            self.waves.append([d for d, _, _ in self.queues])
        for dp, e in enumerate(self.engine_core.cores):
            s = e.scheduler
            items = [(prompt, q) for i, prompt, q in self.queues if i == dp]
            for offset in range(0, len(items), s.max_num_active_reqs):
                chunk = items[offset:offset + s.max_num_active_reqs]
                remaining = sum(len(prompt) for prompt, q in chunk)
                while remaining:
                    remaining -= s.schedule(len(chunk), remaining).total_num_scheduled_tokens
                for _ in range(chunk[0][1].n - 1):
                    s.schedule(len(chunk), len(chunk))
                s.running.clear()
        for dp, prompt, queue in self.queues:
            if queue.n == 3:
                for rank in self.workers[dp]:
                    rank.step(prompt[-1] - 195)
            queue.released = True
        self.queues = []


@unittest.skipUnless(os.name == "posix", "Unix socket integration")
class GroupPublication(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full"))
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION=tmp.name,
                                     RSI_LIVE_SCHEDULER="1", TASK_QUEUE_ENABLE="0"))
        self.enterContext(patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}))
        self.enterContext(patch.object(torch, "npu", NS(synchronize=lambda: None,
                                      is_current_stream_capturing=lambda: True), create=True))
        self.enterContext(patch.object(worker, "_resources", resources))
        self.enterContext(patch.object(worker, "_memory", lambda: {}))
        self.enterContext(patch.object(logging.getLogger(transaction.__name__), "exception"))
        self.control = Controller(self.root)
        self.gates = [Gate(), Gate()]
        self.engines = Engines(self.gates)
        self.members = []

        def handler(member):
            async def handle(msg):
                if msg["action"] == "snapshot":
                    return {**INFO, **member.snapshot()}
                self.assertEqual(msg["instance"], member.instance)
                return await member.handle(msg["action"], msg["body"])
            return handle

        for i, gate in enumerate(self.gates):
            peer = EnginePeer(self.engines, INFO)
            member = ApiMember(self.engines, gate, f"id-{1-i}", peer=peer)
            self.members.append(member)
            server = await listen(self.root / f"api-{i}.sock", handler(member))
            self.addAsyncCleanup(server.wait_closed)
            self.addCleanup(server.close)

    async def req(self, action, **body):
        return await self.control.handle({"action": action, **body})

    def stable(self, revision, active):
        self.assertFalse(self.engines.paused)
        self.assertTrue(all(g.open for g in self.gates))
        self.assertTrue(all(m.epoch == revision and m.phase == "ready" for m in self.members))
        for group in self.engines.workers:
            for w in group:
                self.assertEqual(w.participant.stage, "clean")
                self.assertEqual(w.participant.active is not None, active)

    def cold_engine(self):
        from vllm_ascend_hotreload.managed.ipc import encode
        snapshot = "c"*64
        self.control.restart = {"mode": "cold_boot", "calibratable": True, "profile": "dp2",
                                "launch": "b"*64, "snapshot": snapshot}
        os.environ.update({ref._BOOT: encode({"snapshot": snapshot}).decode(), ref._PROFILE: "dp2",
                           ref._LAUNCH: "b"*64})
        return self.enterContext(patch.object(ref, "boot_targets", return_value={
            "snapshot": snapshot, "targets": ["model.forward"]}))

    async def test_cold_reference_fences_every_ingress_and_repeats_on_all_dp_ranks(self):
        loader = self.cold_engine()
        answer = await self.req("restart-reference", request_id="sample")
        self.assertEqual(answer["code"], "REFERENCE", str(answer)[:430])
        self.assertEqual(loader.call_count, 4)
        proof = answer["evidence"]
        self.assertEqual(proof["first"], proof["repeat"])
        self.assertEqual(len(proof["first"]["logits"]), 4)
        self.assertEqual(proof["evidence"]["dp"], 2)
        self.assertEqual(proof["evidence"]["width"], 2)
        self.assertEqual(len(proof["cores"]), 2)
        self.assertEqual(self.engines.waves, [[0, 1], [0, 0, 1, 1]] * 2)
        self.assertTrue((await self.req("restart-reference", request_id="sample"))["replayed"])
        self.assertEqual(loader.call_count, 4)
        self.stable(0, False)

    async def test_missing_cold_rank_never_issues_an_approval(self):
        self.cold_engine()
        self.engines.reject = (1, 1, "boot_targets")
        result = await self.req("restart-reference", request_id="refuse")
        self.assertEqual(result["code"], "REJECTED", str(result)[:400])
        self.assertNotIn("pin", result)
        self.stable(0, False)

    async def test_boot_check_is_read_only_on_every_core(self):
        snap = "b" * 64
        self.control.restart = {"mode": "cold_boot", "snapshot": snap, "_files": [{"module": "test"}]}
        with patch("vllm_ascend_hotreload.managed.boot.inspect_worker",
                   return_value={"snapshot": snap, "modules": {"test": "loaded"}}) as probe:
            reply = await self.req("boot-check")
        self.assertEqual(reply["code"], "OK", reply)
        self.assertEqual(probe.call_count, 4)
        self.assertEqual([w["rank"] for w in reply["workers"]], [0, 1, 2, 3])
        self.assertEqual(self.engines.waves, [])
        self.stable(0, False)

    async def test_trial_publish_and_rollback_across_every_core(self):
        self.assertEqual((await self.req("status"))["code"], "GROUP_READY")
        plan = await self.req("plan", spec=CODE)
        self.assertEqual(plan["code"], "PLANNED", plan)
        self.assertEqual(len(plan["modify"]), 4)
        self.assertEqual(plan["runtime"]["scope"], "engine_group")
        trial = await self.req("trial", plan_id=plan["plan_id"], request_id="t")
        self.assertEqual(trial["code"], "TRIAL_RESTORED", trial)
        self.stable(0, False)
        self.assertGreater(self.engines.cleared, 2)
        self.assertTrue(self.engines.waves)
        self.assertTrue(all(w in ([0, 1], [0, 0, 1, 1]) for w in self.engines.waves))
        apply = await self.req("apply", trial_id="t", request_id="a")
        self.assertEqual(apply["code"], "COMMITTED", apply)
        self.assertEqual(len(apply["evidence"]["engine"]["workers"]), 4)
        self.assertEqual(apply["decision"]["phase"], "commit")
        self.stable(1, True)
        self.assertEqual(len(self.members[1].peer.control.history), 1)
        self.assertFalse(self.members[0].peer.control.history)
        undo = await self.req("rollback", to=0, request_id="u")
        self.assertEqual(undo["code"], "ROLLED_BACK", undo)
        self.stable(2, False)

    async def test_two_prompts_per_replica_are_frozen_for_trial_publication_and_rollback(self):
        from copy import deepcopy
        from vllm_ascend_hotreload.managed import workload
        self.engines.vllm_config.model_config.get_vocab_size = lambda: 1000
        custom = {"prompts": [[101, 123], [111, 112, 124]], "max_tokens": 4, "logprob_token_ids": [3]}
        trial = await self.req("trial", spec=CODE, benchmark=3, workload=custom, request_id="custom")
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:700])
        result = trial["evidence"]["engine"]
        report = result["benchmark"]
        self.assertEqual(report["candidate"]["concurrency"], 4)
        self.assertEqual(report["candidate"]["prompt_tokens"], 5)
        self.assertEqual(report["candidate"]["tokens"], 4)
        self.assertTrue(workload.confirmed(custom, result, "trial", 2, repeats=3))
        self.assertGreaterEqual(self.engines.waves.count([0, 0, 1, 1]), 12)
        self.assertFalse(workload.confirmed(custom, result, "trial", 1, repeats=3))
        bad = deepcopy(result)
        bad["workload"]["candidate"]["replicas"][1] = "1"*64
        self.assertFalse(workload.confirmed(custom, bad, "trial", 2, repeats=3))
        bad = deepcopy(result)
        bad["workload"]["candidate"]["first_replica"]["token_ids"][0][0] = 42
        self.assertFalse(workload.confirmed(custom, bad, "trial", 2, repeats=3))
        bad = deepcopy(result)
        bad["benchmark"]["before"]["samples"][0]["elapsed_ms"] *= 2
        self.assertFalse(workload.confirmed(custom, bad, "trial", 2, repeats=3))
        custom["max_tokens"] = 9
        self.assertFalse(workload.confirmed(custom, result, "trial", 2, repeats=3))
        override = await self.req("apply", trial_id="custom", request_id="changed", workload=custom)
        self.assertEqual(override["code"], "INVALID_FIELDS")
        published = await self.req("apply", trial_id="custom", request_id="commit-custom")
        self.assertEqual(published["code"], "COMMITTED", str(published)[:700])
        self.assertEqual(published["plan"]["workload"]["max_tokens"], 4)
        restored = await self.req("rollback", request_id="undo-custom")
        self.assertEqual(restored["code"], "ROLLED_BACK", str(restored)[:700])
        self.assertTrue(restored["evidence"]["engine"]["workload"]["restored"]["matched"])
        self.stable(2, False)

    async def test_workload_mismatch_restores_and_rechecks_each_core_before_reopening(self):
        custom = {"prompts": [[42]], "max_tokens": 4}
        self.engines.vllm_config.model_config.get_vocab_size = lambda: 1000
        stream = evaluator._group_stream
        calls = []

        async def changed(c, tokens, workload):
            items, metrics = await stream(c, tokens, workload)
            calls.append(items)
            if len(calls) == 2:
                items[1][0][0] = 90
            return items, metrics

        with patch.object(evaluator, "_group_stream", changed):
            result = await self.req("apply", spec=CODE, request_id="mismatch", workload=custom)
        self.assertEqual(result["code"], "REJECTED", str(result)[:750])
        details = result["evidence"]["engine"]
        self.assertEqual(details["outcome"], "ACCURACY_FAILED")
        self.assertTrue(details["baseline_restored"])
        self.assertFalse(details["workload"]["candidate"]["matched"])
        self.assertTrue(details["workload"]["restored"]["matched"])
        self.assertEqual(len(calls), 3)
        self.stable(0, False)

    async def test_penalty_workloads_reject_invalid_sampling_before_install(self):
        request = dict(prompts=[[1, 1, 2]], max_tokens=3, repetition_penalty=1.1,
                       frequency_penalty=-2, presence_penalty=2, logprobs=3)
        result = await self.req("plan", spec=CODE, workload=request)
        self.assertEqual(result["code"], "PLANNED")
        for field, value in (("presence_penalty", True), ("frequency_penalty", 2.01),
                             ("presence_penalty", -3), ("repetition_penalty", 0),
                             ("repetition_penalty", -1.0), ("repetition_penalty", "1")):
            with self.subTest(field=field, value=value):
                result = await self.req("plan", spec=CODE, workload={**request, field: value})
                self.assertEqual(result["code"], "INVALID_WORKLOAD")
        self.assertFalse(self.engines.waves)

    async def test_malformed_workload_and_unavailable_vocab_fail_before_install(self):
        self.engines.vllm_config.model_config.get_vocab_size = lambda: 1000
        request = dict(prompts=[[3, 1000]], max_tokens=1)
        planned = await self.req("plan", spec=CODE, workload=request)
        self.assertEqual(planned["code"], "PLANNED")
        result = await self.req("trial", plan_id=planned["plan_id"], request_id="outside")
        self.assertEqual(result["code"], "REJECTED", str(result)[:450])
        self.assertFalse(self.engines.waves)
        self.stable(0, False)
        result = await self.req("trial", spec=CODE, request_id="invalid", workload=dict(request, max_tokens=True))
        self.assertEqual(result["code"], "INVALID_WORKLOAD")

    async def test_benchmark_routes_one_request_per_replica_and_checks_receipts(self):
        from copy import deepcopy
        from vllm_ascend_hotreload.managed.evaluator import confirmed_group
        result = await self.req("trial", spec=CODE, benchmark=3, request_id="time")
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:900])
        self.assertEqual(result["performance"]["metric"], "dp_wave_tokens_s")
        report = result["evidence"]["engine"]["benchmark"]
        self.assertTrue(confirmed_group(report, 3, 2))
        self.assertFalse(confirmed_group(report, 3, 1))
        self.assertFalse(confirmed_group(report, 5, 2))
        for phase in ("before", "candidate", "restored"):
            self.assertEqual(report[phase]["concurrency"], 2)
            self.assertIsNone(report[phase]["summary"]["ttft_ms"])
            self.assertEqual(len(report[phase]["replica_output_digests"]), 2)
        altered = deepcopy(report)
        altered["candidate"]["replica_output_digests"][1] = "b"*64
        self.assertFalse(confirmed_group(altered, 3, 2))
        altered = deepcopy(report)
        altered["candidate"]["summary"]["tokens_s"]["median"] *= 100
        self.assertFalse(confirmed_group(altered, 3, 2))
        self.assertGreaterEqual(self.engines.waves.count([0, 1]), 12)
        self.stable(0, False)

    async def test_benchmark_rejects_one_changed_replica_and_restores_all(self):
        actual = evaluator._group_stream

        async def perturb(c, tokens):
            rows, stats = await actual(c, tokens)
            if self.engines.workers[1][0].participant.active:
                rows[1][0] += 1
            return rows, stats

        with patch.object(evaluator, "_group_stream", perturb):
            result = await self.req("trial", spec=CODE, benchmark=3, request_id="unstable")
        self.assertEqual(result["code"], "REJECTED", str(result)[:900])
        self.assertEqual(result["performance"]["verdict"], "OUTPUT_MISMATCH")
        self.assertTrue(result["evidence"]["engine"]["baseline_restored"])
        self.stable(0, False)

    async def test_lost_second_ingress_confirmation_does_not_finalize(self):
        from vllm_ascend_hotreload.managed.frontends import FrontendGroup
        self.assertEqual((await self.req("apply", request_id="model", spec=CODE))["code"], "COMMITTED")
        phase = FrontendGroup.phase
        owner = self.members[1].peer.control
        self.assertEqual(owner.history[0][0], "model")

        async def tamper(group, step, **fields):
            result = await phase(group, step, **fields)
            if step == "engine_confirm":
                self.assertIsNotNone(owner.pending_publication)
                self.assertTrue(self.engines.paused)
                self.assertTrue(all(not gate.open for gate in self.gates))
                result[1]["instance"] = result[0]["instance"]
            return result

        with patch.object(FrontendGroup, "phase", tamper):
            result = await self.req("apply", request_id="limits", spec=LIMITS)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:500])
        self.assertEqual([rid for rid, _ in owner.history], ["model"])
        self.assertIsNotNone(owner.pending_publication)
        self.assertTrue(self.engines.paused)
        self.assertTrue(all(not gate.open for gate in self.gates))
        self.assertFalse(owner.gate.open)
        self.assertEqual((await self.req("status"))["code"], "RECOVERY_REQUIRED")

    async def test_only_one_rollback_across_all_ingresses(self):
        self.assertEqual((await self.req("apply", request_id="model", spec=CODE))["code"], "COMMITTED")
        self.assertEqual((await self.req("apply", request_id="limits", spec=LIMITS))["code"], "COMMITTED")
        self.assertEqual((await self.req("rollback", request_id="once", to=1))["code"], "ROLLED_BACK")
        state = await self.req("status")
        for item in state["frontends"]:
            self.assertIsNone(item["rollback_target"])
            self.assertEqual(item["rollback_depth"], 0)
            self.assertEqual(item["publications"][-1]["request_id"], "model")
        self.assertEqual((await self.req("rollback", request_id="twice", to=0))["code"], "NO_HISTORY")
        self.stable(3, True)

    async def test_extend_and_revert_in_reverse_order_on_every_member(self):
        for member in self.members:
            member.history_policy = member.peer.control.history_policy = "multi"
        self.assertEqual((await self.req("apply", request_id="model", spec=CODE))["code"], "COMMITTED")
        first = await self.req("status")
        self.assertEqual(first["revision"], 1)
        self.assertEqual((await self.req("plan", spec=CODE))["code"], "REJECTED")
        trial = await self.req("trial", spec=LIMITS, request_id="try-second")
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:500])
        self.stable(1, True)
        applied = await self.req("apply", trial_id="try-second", request_id="limits")
        self.assertEqual(applied["code"], "COMMITTED", str(applied)[:500])
        self.stable(2, True)
        second = await self.req("status")
        self.assertEqual(second["spec"]["code"], first["spec"]["code"])
        self.assertEqual(second["spec"]["settings"]["max_num_active_reqs"], 2)
        for row in second["frontends"]:
            self.assertEqual([r["request_id"] for r in row["publications"]], ["model", "limits"])
        self.assertEqual((await self.req("rollback", request_id="skip", to=0))["code"], "UNSUPPORTED_REVISION")
        self.assertEqual((await self.req("rollback", request_id="undo-limits", to=1))["code"], "ROLLED_BACK")
        self.stable(3, True)
        self.assertEqual((await self.req("status"))["spec"], first["spec"])
        self.assertTrue(all(m.record["request_id"] == "model" for m in self.members))
        self.assertEqual((await self.req("rollback", request_id="undo-model", to=0))["code"], "ROLLED_BACK")
        self.stable(4, False)
        self.assertTrue(all(not m.publications for m in self.members))

    async def test_engine_leader_must_hold_previous_publication(self):
        self.assertEqual((await self.req("apply", request_id="initial", spec=CODE))["code"], "COMMITTED")
        prev = self.members[1].peer.control.history.pop()
        try:
            blocked = await self.req("plan", spec=LIMITS)
            self.assertIn("leader", blocked["reason"])
            self.assertEqual(self.control.transactions_started, 1)
            self.stable(1, True)
        finally:
            self.members[1].peer.control.history.append(prev)

    async def test_mixed_worker_and_limits_group_is_one_revision(self):
        spec = {"kind": "batch", "changes": [CODE, LIMITS]}
        plan = await self.req("plan", spec=spec)
        self.assertEqual(plan["code"], "PLANNED", plan)
        self.assertEqual(plan["modify"], ["engine:0", "engine:1", "worker:0:0", "worker:0:1",
                                           "worker:1:0", "worker:1:1"])
        tried = await self.req("trial", request_id="try-both", plan_id=plan["plan_id"])
        self.assertEqual(tried["code"], "TRIAL_RESTORED", str(tried)[:900])
        self.stable(0, False)
        result = await self.req("apply", request_id="both", trial_id="try-both")
        self.assertEqual(result["code"], "COMMITTED", str(result)[:900])
        self.stable(1, True)
        self.assertTrue(all(m.record["spec"] == spec for m in self.members))
        self.assertTrue(all(core.scheduler.max_num_active_reqs == 2 for core in self.engines.engine_core.cores))
        self.assertEqual((await self.req("status"))["spec"]["settings"]["max_num_active_reqs"], 2)
        undo = await self.req("rollback", request_id="undo-both", to=0)
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:900])
        self.stable(2, False)
        self.assertTrue(all(core.scheduler.max_num_active_reqs == 8 for core in self.engines.engine_core.cores))

    async def test_engine_batch_cannot_install_on_only_the_leader(self):
        for other in (dict(CODE, site="api.input_processor.assign_request_id"),
                      dict(CODE, site="engine.scheduler.schedule"),
                      {"kind": "scheduler", "limits": {"kv_allocatable_blocks": 10}},
                      {"kind": "batch", "changes": [CODE, LIMITS]}):
            reply = await self.req("plan", spec={"kind": "batch", "changes": [CODE, other]})
            self.assertEqual(reply["code"], "UNSUPPORTED")
        self.assertEqual(self.control.transactions_started, 0)
        self.stable(0, False)

    async def test_group_compensates_limits_if_worker_rejects_second_step(self):
        self.engines.reject = (1, 1, "install")
        spec = {"kind": "batch", "changes": [LIMITS, CODE]}
        failed = await self.req("apply", request_id="fail-both", spec=spec)
        self.assertEqual(failed["code"], "REJECTED", str(failed)[:900])
        self.assertEqual(len(failed["evidence"]["engine"]["compensation"]), 1)
        self.assertTrue(all(core.scheduler.max_num_active_reqs == 8 for core in self.engines.engine_core.cores))
        self.stable(0, False)

    async def test_failure_on_second_core_restores_first(self):
        self.engines.reject = (1, 1, "install")
        result = await self.req("apply", spec=CODE, request_id="fail")
        self.assertEqual(result["code"], "REJECTED", result)
        self.assertIn("rank 3", result["evidence"]["reason"])
        self.stable(0, False)

    async def test_each_core_must_actually_exercise_both_scheduler_boundaries(self):
        plan = await self.req("plan", spec=LIMITS)
        self.assertEqual(plan["code"], "PLANNED", plan)
        self.assertEqual(plan["modify"], ["engine:0", "engine:1"])
        result = await self.req("apply", plan_id=plan["plan_id"], request_id="limits")
        self.assertEqual(result["code"], "COMMITTED", result)
        samples = result["evidence"]["engine"]["after"]["per_core_metrics"]
        self.assertEqual([(m["peak_active_reqs"], m["peak_scheduled_tokens"]) for m in samples],
                         [(2, 512), (2, 512)])
        for e in self.engines.engine_core.cores:
            self.assertEqual(e.scheduler.max_num_active_reqs, 2)
            self.assertNotIn("schedule", vars(e.scheduler))
        self.stable(1, False)
        undo = await self.req("rollback", request_id="restore", to=0)
        self.assertEqual(undo["code"], "ROLLED_BACK", undo)
        self.assertTrue(all(e.scheduler.max_num_active_reqs == 8 for e in self.engines.engine_core.cores))
        self.stable(2, False)

    async def test_second_core_bad_metrics_cannot_hide_behind_core_zero(self):
        def false_peak(payload, rows):
            if payload["kind"] == "scheduler" and payload["action"] == "status":
                state = rows[1]["result"]
                if state["max_num_active_reqs"] == 2 and state["metrics"]["steps"]:
                    state["metrics"]["peak_active_reqs"] = 1
        self.engines.engine_core.inject = false_peak
        result = await self.req("apply", spec=LIMITS, request_id="bad-observation")
        self.assertEqual(result["code"], "REJECTED", result)
        self.assertTrue(all(e.scheduler.max_num_active_reqs == 8 for e in self.engines.engine_core.cores))
        self.stable(0, False)

    async def test_wrong_engine_never_receives_a_partial_update(self):
        self.engines.engine_core.members = [0]
        result = await self.req("apply", spec=CODE, request_id="partial")
        self.assertEqual(result["code"], "UNSUPPORTED", result)
        self.assertFalse(self.engines.engine_core.calls)
        self.stable(0, False)

    async def test_lost_commit_response_is_never_publicly_released(self):
        def lose(payload, rows):
            if payload["action"] == "commit":
                rows[1]["result"][0]["rsi_ack"] = {"call": "old"}
        self.engines.engine_core.inject = lose
        result = await self.req("apply", spec=CODE, request_id="lost")
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", result)
        self.assertTrue(all(not g.open for g in self.gates))
        self.assertEqual((await self.req("status"))["code"], "RECOVERY_REQUIRED")
        self.assertEqual((await self.req("rollback", request_id="x"))["code"], "RECOVERY_REQUIRED")

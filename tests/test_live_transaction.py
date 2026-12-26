"""Fault injection across the controller, EngineCore utility and two CPU participants.

The HTTP admission gate, transactions, binding and worker phase machine are real.
Only the engine transport, device memory, tensor input and graph recording are
simulated. A captured value stays fixed until recapture, even if Python changed.
"""

import asyncio
from collections import Counter, namedtuple
from contextlib import ExitStack
import hashlib
import json
import logging
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
import torch

from tests.test_live_scheduler import Core
from vllm_ascend_hotreload import live_scheduler
from vllm_ascend_hotreload.live import plugin, transaction, worker
from vllm_ascend_hotreload.live.control import Controller


CODE = {"kind": "python", "site": "model.forward", "variant": "observe"}
LIMITS = {"kind": "scheduler", "limits": {"max_num_active_reqs": 2, "max_num_scheduled_tokens": 512}}
Batch = namedtuple("Batch", "num_tokens")


def reference(value):
    key = hashlib.sha256(value.encode()).hexdigest()
    return {"output": key, "logits": [key, key]}


class Model(torch.nn.Module):
    def forward(self):
        return torch.tensor([1.0, 2.0, 3.0])

    def compute_logits(self, values):
        return values


class Rank:
    def __init__(self, index, shapes):
        self.rank = index
        model = Model()
        manager = NS(
            graphs={Batch(n): model.forward() for n in shapes},
            _graphs_captured=bool(shapes),
            _capture_stream=lambda desc: None,
            needs_capture=lambda: bool(shapes),
        )
        manager.run_fullgraph = lambda desc: manager.graphs[desc]
        self.model_runner = NS(
            model=model,
            get_model=lambda: model,
            rank=index,
            vllm_config=NS(compilation_config=NS(mode=NS(value=0))),
            cudagraph_manager=manager,
        )
        self.participant = worker.Participant(self)
        self.participant.graphs.recapture = self.recapture
        self.fail_capture = False

    def recapture(self):
        manager = self.model_runner.cudagraph_manager
        manager.graphs.clear()
        if self.fail_capture:
            self.fail_capture = False
            raise RuntimeError("failed after old graph retirement")
        for shape in self.participant.graphs.plan:
            manager._capture_stream(shape)
            manager.graphs[shape] = self.model_runner.model.forward()
        self.participant.graphs.rebuilds += 1

    def step(self, index):
        model = self.model_runner.model
        manager = self.model_runner.cudagraph_manager
        values = manager.run_fullgraph(Batch(index + 1)) if manager.graphs else model.forward()
        model.compute_logits(values)


class Engine(Core):
    """The real scheduler utility on the CPU scheduler fixture."""

    async def call_utility_async(self, name, payload):
        assert name == "rsi_scheduler"
        result = self.rsi_scheduler(payload)
        self.inject(payload["action"], result)
        return result

    def inject(self, action, result):
        pass


live_scheduler._install(Engine)


def resources(runner):
    i = runner.rank
    return dict(pid=100 + i, device=i, group=10 + i, world=2,
                weights=dict(count=1, hash=f"w{i}"), kv=dict(count=1, hash=f"k{i}"))


class Client:
    def __init__(self, gate, shapes):
        self.engine_core = Engine()
        self.vllm_config = cfg = self.engine_core.vllm_config
        cfg.model_config.max_model_len = self.engine_core.scheduler.max_model_len
        cfg.parallel_config.tensor_parallel_size = 2
        cfg.parallel_config.worker_extension_cls = plugin.EXTENSION
        cfg.cache_config = NS(enable_prefix_caching=False)
        cfg.kv_transfer_config = cfg.lora_config = None
        self.workers = [Rank(i, shapes) for i in range(2)]
        self.gate = gate
        self.calls = Counter()
        self.paused = False
        self.bad_output = False

    async def is_paused(self):
        return self.paused

    async def pause_generation(self, mode, clear_cache):
        assert mode == "wait" and not clear_cache and not self.gate.open
        self.calls["pause"] += 1
        self.engine_core.pause_generation(mode, clear_cache)
        self.paused = True

    async def resume_generation(self):
        assert not self.gate.open
        self.calls["resume"] += 1
        self.engine_core.resume_scheduler()
        self.paused = False

    async def generate(self, prompt, params, request_id):
        assert not self.paused and not self.gate.open
        self.calls["generate"] += 1
        if hasattr(self, "input_processor"):
            self.input_processor.assign_request_id(request_id)
        index = prompt["prompt_token_ids"][-1] - 195
        for rank in self.workers:
            rank.step(index)
        # Fixed token IDs and probabilities hide score changes. Full logits
        # must independently catch a silently incorrect replacement.
        output = NS(token_ids=[1, 2, 3], logprobs=[{4: NS(logprob=-0.2, rank=1)}] * 3)
        yield NS(outputs=[output], finished=not self.bad_output)

    async def collective_rpc(self, method, *, timeout, args):
        assert method == "live_reload_action"
        action, data = args
        if action not in ("plan", "sites", "status"):
            assert self.paused and not self.gate.open
        self.calls[action] += 1
        replies = []
        for rank in self.workers:
            try:
                fields = rank.participant.run(action, data)
                replies.append(dict(ok=True, rank=rank.rank, ms=rank.rank, **fields))
            except (RuntimeError, ValueError) as exc:
                replies.append(dict(ok=False, rank=rank.rank, error=str(exc)))
        self.inject(action, replies)
        return replies[::-1]  # Arrival order must not define rank identity.

    def inject(self, action, replies):
        pass


class Transactions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, RSI_LIVE_TESTING="1", RSI_LIVE_SCHEDULER="1", TASK_QUEUE_ENABLE="0"))
        stack.enter_context(patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}))
        stack.enter_context(patch.object(torch, "npu", NS(synchronize=lambda: None, is_current_stream_capturing=lambda: True), create=True))
        stack.enter_context(patch.object(worker, "_resources", resources))
        stack.enter_context(patch.object(worker, "_memory", lambda: {}))
        stack.enter_context(patch.object(logging.getLogger(transaction.__name__), "exception"))
        self.verify_limits = transaction._verify_limits
        self.limits_probe = stack.enter_context(
            patch.object(transaction, "_verify_limits", AsyncMock(return_value=reference("A")))
        )
        self.create()

    def create(self, shapes=(1, 2)):
        self.gate = plugin.Gate()
        self.client = Client(self.gate, shapes)
        self.control = Controller(self.client, self.gate)

    def body(self, rid="trial", spec=None, **extra):
        return dict({"instance": self.control.instance, "request_id": rid, "expected_epoch": self.control.epoch},
                    **(CODE if spec is None else spec)) | extra

    async def apply(self, *args, **kwargs):
        return await self.control.handle("apply", self.body(*args, **kwargs))

    async def undo(self, rid="undo", target="trial"):
        return await self.control.handle("rollback", self.body(rid, {"target_request_id": target}))

    def assert_clean(self, active=False):
        self.assertTrue(self.gate.open)
        self.assertFalse(self.client.paused)
        self.assertIsNone(self.control.quarantined)
        for rank in self.client.workers:
            p = rank.participant
            self.assertEqual((p.epoch, p.stage), (self.control.code_epoch, "clean"))
            self.assertIsNone(p.tx)
            self.assertIsNone(p.pending)
            self.assertIsNone(p.observer)
            self.assertEqual(p.active is not None, active)
            self.assertEqual("forward" in vars(rank.model_runner.model), active)

    async def assert_closed(self, result):
        status, body = result
        self.assertEqual((status, body["code"]), (503, "QUARANTINED"), str(body)[:250])
        self.assertFalse(self.gate.open)
        for action in ("apply", "rollback", "status"):
            self.assertEqual((await self.control.handle(action, {}))[0], 503)

    async def test_graph_round_trip_idempotence_and_ownership(self):
        status, preview = await self.control.handle("plan", CODE)
        self.assertEqual(status, 200)
        self.assertTrue(preview["plan"]["recapture"])
        body = self.body()
        status, result = await self.control.handle("apply", body)
        self.assertEqual((status, result["code"], result["epoch"]), (200, "COMMITTED", 1))
        self.assertEqual([w["rank"] for w in result["workers"]], [0, 1])
        self.assertTrue(all(w["capture_hits"] > 0 for w in result["workers"]))
        self.assert_clean(active=True)
        duplicate = await self.control.handle("apply", body)
        self.assertTrue(duplicate[1]["replayed"])
        self.assertEqual((await self.apply(variant="clone"))[0], 409)
        self.assertEqual((await self.apply("second"))[0], 409)
        self.assertEqual((await self.undo("wrong", "another"))[0], 409)
        self.assertEqual(self.client.calls["install"], 1)
        status, result = await self.undo()
        self.assertEqual((status, result["code"], result["epoch"]), (200, "ROLLED_BACK", 2))
        self.assertEqual([w["graph"]["rebuilds"] for w in result["workers"]], [2, 2])
        self.assert_clean()
        self.assertEqual((await self.control.handle("apply", body))[1]["epoch"], 1)
        self.assertEqual(self.control.epoch, 2)

    async def test_api_instance_only_and_drift(self):
        owner = self.client.input_processor = NS(assign_request_id=lambda rid: rid)
        previous = owner.assign_request_id
        spec = dict(CODE, site="api.input_processor.assign_request_id")
        self.assertEqual((await self.apply("invalid", spec, reject_rank=1))[0], 409)
        status, result = await self.apply(spec=spec)
        self.assertEqual(status, 200)
        self.assertGreater(result["host"]["stats"]["calls"], 0)
        self.assertEqual((self.control.code_epoch, self.control.epoch), (0, 1))
        self.assertEqual([w["graph"]["rebuilds"] for w in result["workers"]], [0, 0])
        self.assertFalse(self.client.calls["install"])
        self.assertEqual((await self.undo())[0], 200)
        self.assertIs(owner.assign_request_id, previous)
        self.assert_clean()
        self.assertEqual((await self.apply("again", spec))[0], 200)
        self.client.input_processor = NS(assign_request_id=previous)
        await self.assert_closed(await self.control.handle("status", {}))

    async def test_api_unreached_method_cannot_commit(self):
        fn = lambda: None
        owner = self.client.output_processor = NS(add_request=fn)
        status, result = await self.apply(site="api.output_processor.add_request")
        self.assertEqual(status, 409)
        self.assertIs(owner.add_request, fn)
        self.assertEqual(result["before"], result["restored"])
        self.assert_clean()

    async def test_engine_owner_changes_only_schedule_generation(self):
        original = self.client.generate

        async def generate(*args, **kwargs):
            self.client.engine_core.scheduler.schedule(0, 1)
            async for answer in original(*args, **kwargs):
                yield answer

        self.client.generate = generate
        spec = dict(kind="python", site="engine.scheduler.schedule", variant="observe")
        status, preview = await self.control.handle("plan", spec)
        self.assertEqual(status, 200, preview)
        self.assertFalse(preview["plan"]["recapture"])
        status, result = await self.apply(spec=spec)
        self.assertEqual(status, 200, result)
        self.assertEqual(result["scheduler"]["schedule_generation"], 1)
        self.assertGreater(result["scheduler"]["schedule_patch"]["stats"]["calls"], 0)
        self.assertFalse(self.client.calls["install"])
        status, result = await self.undo()
        self.assertEqual(status, 200, result)
        self.assertIsNone(result["scheduler"]["schedule_patch"])
        self.assertEqual(result["scheduler"]["schedule_generation"], 2)
        self.assertEqual((self.control.code_epoch, result["scheduler"]["epoch"]), (0, 0))
        self.assert_clean()

    async def test_unreachable_engine_dispatch_is_undone(self):
        status, result = await self.apply(site="engine.scheduler.schedule", variant="observe")
        self.assertEqual(status, 409)
        self.assertEqual(result["before"], result["restored"])
        self.assertEqual(self.control.schedule_generation, 2)
        self.assert_clean()

    async def test_capture_proof_unavailable_fails_before_graph_release(self):
        del torch.npu.is_current_stream_capturing
        self.assertEqual((await self.apply())[0], 409)
        torch.npu.is_current_stream_capturing = lambda: True
        del self.client.workers[1].model_runner.cudagraph_manager._capture_stream
        self.assertEqual((await self.apply("second"))[0], 409)
        self.assertFalse(self.client.calls["install"])
        self.assert_clean()

    async def test_active_receipt_survives_rejected_writes(self):
        self.assertEqual((await self.apply())[0], 200)
        for i in range(260):
            self.assertEqual((await self.apply(f"not-{i}"))[0], 409)
        self.assertEqual(len(self.control.receipts), 256)
        status, receipt = await self.control.handle("receipt", {"request_id": "trial"})
        self.assertEqual((status, receipt["code"]), (200, "COMMITTED"))
        self.assertEqual((await self.undo("trial"))[0], 409)
        self.assertEqual((await self.undo())[0], 200)
        self.assert_clean()

    async def test_resuming_without_an_actual_state_change_is_fatal(self):
        old = self.client.resume_generation

        async def resume():
            if not self.client.calls["commit"]:
                await old()

        self.client.resume_generation = resume
        await self.assert_closed(await self.apply())

    async def test_failed_rollback_reference_closes_admission(self):
        self.assertEqual((await self.apply())[0], 200)

        def inject(action, replies):
            if action == "scores":
                replies[0]["scores"] = ["nonfinite"]

        self.client.inject = inject
        await self.assert_closed(await self.undo())

    async def test_cached_candidate_after_undo_delegates_to_original(self):
        self.create(())
        self.assertEqual((await self.apply(variant="clone"))[0], 200)
        active = self.client.workers[0].participant.active
        saved = active.fn
        self.assertEqual((await self.undo())[0], 200)
        calls = active.calls
        self.assertTrue(torch.equal(saved(), active.old()))
        self.assertEqual(active.calls, calls)

    async def test_warmup_alone_is_not_recording(self):
        torch.npu.is_current_stream_capturing = lambda: False
        status, result = await self.apply()
        self.assertEqual(status, 409)
        self.assertIn("recording", result["reason"])
        self.assertEqual(result["before"], result["restored"])
        self.assert_clean()

    async def test_revocation_never_blocks_undo_or_resurrects_code(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from vllm_ascend_hotreload.live import approved
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            file = path / "impl.py"
            file.write_bytes(b"def replace(original, *args, **kwargs):\n    return original(*args, **kwargs) + 0\n")
            scope = dict(key=path / "key", store=path / "signed", profile="test",
                         kind="python", site=CODE["site"])
            pub = approved.keygen(scope["key"])
            digest = approved.publish(file=file, **scope)
            with patch.dict(os.environ, RSI_LIVE_PROFILE="test", RSI_LIVE_PUBKEY_HEX=pub,
                            RSI_LIVE_STORE=str(scope["store"])):
                self.assertEqual((await self.apply(variant=digest))[0], 200)
                self.assert_clean(active=True)
                approved.revoke(variant=digest, **scope)
                self.assertEqual((await self.undo())[0], 200)
                self.assert_clean()
                state, reply = await self.apply("second", variant=digest)
                self.assertEqual(state, 409)
                self.assertIn("revoked", reply["reason"])
                self.assert_clean()

    async def test_eager_requires_real_calls(self):
        self.create(shapes=())
        status, result = await self.apply()
        self.assertEqual(status, 200)
        for w in result["workers"]:
            self.assertEqual(w["graph"]["rebuilds"], 0)
            self.assertGreater(w["active"]["stats"]["calls"], 0)
        self.assertEqual((await self.undo())[0], 200)
        self.assert_clean()

    async def test_stale_wrong_instance_unknown_fields_and_test_only_injection(self):
        self.control.testing = False
        for i, fields in enumerate(({"expected_epoch": False}, {"expected_epoch": 2}, {"instance": "other"},
                                    {"unsafe_option": True}, {"reject_rank": 0})):
            self.assertEqual((await self.apply(str(i), **fields))[0], 409)
        self.assertFalse(self.client.calls["pause"])
        self.assert_clean()

    async def test_partial_install_aborts_every_rank_before_rebuild(self):
        status, result = await self.apply(reject_rank=1)
        self.assertEqual((status, result["code"]), (409, "REJECTED"))
        self.assertEqual(result["before"], result["restored"])
        self.assertEqual(self.client.calls["abort"], 1)
        self.assertFalse(self.client.calls["rebuild"])
        self.assertEqual(self.control.epoch, 0)
        self.assert_clean()

    async def test_prepare_digest_disagreement_aborts_both(self):
        def inject(action, replies):
            if action == "prepare":
                replies[1]["digest"] = "different"

        self.client.inject = inject
        self.assertEqual((await self.apply())[0], 409)
        self.assertEqual(self.client.calls["abort"], 1)
        self.assertFalse(self.client.calls["install"])
        self.assert_clean()

    async def test_rebuild_failure_preserves_preceding_change_during_undo(self):
        self.assertEqual((await self.apply())[0], 200)
        self.client.workers[1].fail_capture = True
        status, result = await self.undo()
        self.assertEqual(status, 409)
        self.assertEqual(result["before"], result["restored"])
        self.assertEqual(self.control.epoch, 1)
        self.assert_clean(active=True)
        self.assertEqual((await self.undo("retry"))[0], 200)
        self.assert_clean()

    async def test_wrong_full_logits_rejected_even_if_tokens_match(self):
        status, result = await self.apply(variant="zero_test")
        self.assertEqual(status, 409)
        self.assertEqual(result["before"]["output"], result["after"]["output"])
        self.assertNotEqual(result["before"]["logits"], result["after"]["logits"])
        self.assertEqual(result["before"], result["restored"])
        self.assertEqual([r.participant.graphs.rebuilds for r in self.client.workers], [2, 2])
        self.assertFalse(self.client.calls["commit"])
        self.assert_clean()

    async def test_missing_candidate_replay_aborts_and_revalidates(self):
        def inject(action, replies):
            if action == "scores" and self.client.calls["scores"] == 2:
                replies[1]["graph"]["replays"].pop("2")

        self.client.inject = inject
        status, result = await self.apply()
        self.assertEqual(status, 409)
        self.assertEqual(result["before"], result["restored"])
        self.assert_clean()

    async def test_nonfinite_or_missing_replay_during_restoration_is_fatal(self):
        for missing in (True, False):
            self.create()

            def inject(action, replies):
                if action == "scores" and self.client.calls["abort"]:
                    if missing:
                        replies[0]["graph"]["replays"].clear()
                    else:
                        replies[0]["scores"] = ["nonfinite"]

            self.client.inject = inject
            with self.subTest(missing=missing):
                await self.assert_closed(await self.apply(reject_rank=1))

    async def test_missing_duplicate_or_noninteger_rank_is_fatal(self):
        for value in (None, 0, True, 1.0):
            self.create()

            def inject(action, replies):
                if action == "install":
                    if value is None:
                        replies.pop()
                    else:
                        replies[1]["rank"] = value

            self.client.inject = inject
            with self.subTest(value=value):
                await self.assert_closed(await self.apply())

    async def test_unknown_outcome_never_reopens_traffic(self):
        for stage in ("install", "commit", "abort"):
            self.create()

            def inject(action, replies):
                if action == stage:
                    raise asyncio.TimeoutError("reply lost")

            self.client.inject = inject
            with self.subTest(stage=stage):
                result = await self.apply(**({"reject_rank": 1} if stage == "abort" else {}))
                await self.assert_closed(result)
                receipt = await self.control.handle("receipt", {"request_id": "trial"})
                self.assertEqual(receipt, result)
                self.assertEqual(self.control.epoch, 0)
                if stage == "commit":
                    self.assertTrue(all(r.participant.epoch == 1 for r in self.client.workers))

    async def test_interrupted_engine_rpc_is_different_from_client_disconnect(self):
        def inject(action, replies):
            if action == "commit":
                raise asyncio.CancelledError("transport stopped before acknowledgment")

        self.client.inject = inject
        try:
            await self.assert_closed(await self.apply())
        except asyncio.CancelledError:
            self.assertTrue(self.control.quarantined)
        self.assertFalse(self.gate.open)
        self.assertTrue(all(r.participant.epoch == 1 for r in self.client.workers))
        self.assertEqual((await self.control.handle("status", {}))[0], 503)

    async def test_resource_drift_during_commit_is_fatal(self):
        def inject(action, replies):
            if action == "commit":
                replies[1]["resources"]["kv"]["hash"] = "changed"

        self.client.inject = inject
        await self.assert_closed(await self.apply())

    async def test_status_cannot_claim_ready_with_one_wrong_epoch(self):
        self.assertEqual((await self.control.handle("status", {}))[0], 200)
        self.client.workers[1].participant.epoch += 1
        await self.assert_closed(await self.control.handle("status", {}))

    async def test_shape_mismatch_cannot_skip_replay_on_other_ranks(self):
        def inject(action, replies):
            if action == "status":
                replies[1]["graph"]["shapes"].append(4)

        self.client.inject = inject
        await self.assert_closed(await self.apply())
        self.assertFalse(self.client.calls["install"])

    async def test_incomplete_probe_never_releases_gate(self):
        self.client.bad_output = True
        await self.assert_closed(await self.apply())
        self.assertFalse(self.client.calls["install"])

    async def test_pause_without_confirmed_scheduler_state_is_fatal(self):
        def inject(action, result):
            if action == "status" and self.client.paused:
                result.update(ok=False, code="UNAVAILABLE")

        self.client.engine_core.inject = inject
        await self.assert_closed(await self.apply())
        self.assertFalse(self.client.calls["install"])

    async def test_other_pause_owner_and_admission_timeout_do_not_mutate(self):
        self.client.paused = True
        self.assertEqual((await self.apply())[0], 409)
        self.assertTrue(self.client.paused)
        self.client.paused = False
        with patch.object(self.gate.idle, "wait", side_effect=asyncio.TimeoutError):
            self.assertEqual((await self.apply("again"))[0], 409)
        self.assertFalse(self.client.calls["pause"])
        self.assert_clean()

    async def test_quota_round_trip_verifies_boundaries_and_inference(self):
        from tests.test_live_kv_quota import Engine as WithQuota
        core = self.client.engine_core = WithQuota()
        core.call_utility_async = Engine.call_utility_async.__get__(core)
        core.inject = lambda *args: None
        async def probe(c, shapes, *, long_prefill):
            self.assertTrue(long_prefill)
            core.pool.free_blocks(core.pool.get_new_blocks(4))
            return reference("A")
        spec = {"kind": "scheduler", "limits": {"kv_allocatable_blocks": 80}}
        with patch.object(transaction, "verify", side_effect=probe):
            status, result = await self.apply(spec=spec)
            self.assertEqual(status, 200, str(result)[:200])
            self.assertEqual(result["before"]["quota"]["held_blocks"], 0)
            self.assertEqual(result["after"]["quota"]["held_blocks"], 20)
            self.assertTrue(result["after"]["capacity"]["overflow_rejected"])
            status, result = await self.undo()
            self.assertEqual(status, 200)
            self.assertEqual(result["after"]["quota"]["free_blocks"], 100)
            self.assertNotIn("get_new_blocks", vars(core.pool))
        self.assert_clean()

    async def test_drift_before_a_subsequent_trial_is_not_a_new_reference(self):
        self.assertEqual((await self.apply())[0], 200)
        self.assertEqual((await self.undo())[0], 200)
        self.control.golden = reference("unexpected")
        await self.assert_closed(await self.apply("different"))

    async def test_segmented_graphs_are_not_admitted_by_default(self):
        def inject(action, replies):
            if action == "status":
                for worker in replies:
                    worker["graph"]["kind"] = "segmented"
        self.client.inject = inject
        self.assertEqual((await self.apply())[0], 409)
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_limits_round_trip_preserves_code_epoch_and_graphs(self):
        status, result = await self.apply(spec=LIMITS)
        self.assertEqual((status, result["code"]), (200, "COMMITTED"))
        self.assertEqual(result["scheduler"]["max_num_active_reqs"], 2)
        self.assertEqual(result["scheduler"]["max_num_scheduled_tokens"], 512)
        self.assertEqual(result["scheduler"]["epoch"], 1)
        self.assertEqual((self.control.epoch, self.control.code_epoch), (1, 0))
        self.assert_clean()
        status, result = await self.undo()
        self.assertEqual((status, result["code"]), (200, "ROLLED_BACK"))
        self.assertEqual(result["scheduler"]["max_num_active_reqs"], 8)
        self.assertEqual(result["scheduler"]["max_num_scheduled_tokens"], 2048)
        self.assertEqual((self.control.epoch, self.control.code_epoch), (2, 0))
        self.assertFalse(self.client.calls["install"])
        self.assertEqual([r.participant.graphs.rebuilds for r in self.client.workers], [0, 0])
        self.assert_clean()

    async def test_unsupported_limits_never_reach_scheduler_write(self):
        for index, limits in enumerate((
            {"max_num_active_reqs": True},
            {"max_num_active_reqs": 9},
            {"max_num_scheduled_tokens": 2049},
            {"max_num_scheduled_tokens": 4},
            {"max_num_batched_tokens": 64},
            {"max_num_active_reqs": 1, "other": 1},
        )):
            result = await self.apply(str(index), spec={"kind": "scheduler", "limits": limits})
            self.assertEqual(result[0], 409)
        self.assertEqual((await self.apply("unsupported", spec=LIMITS, reject_rank=0))[0], 409)
        self.assertEqual(self.client.calls["pause"], 0)
        self.assertEqual(self.control.epoch, 0)
        self.assert_clean()

    async def test_limits_precision_mismatch_requires_restoration(self):
        self.limits_probe.side_effect = [reference("A"), reference("wrong-B"), reference("A")]
        status, result = await self.apply(spec=LIMITS)
        self.assertEqual((status, result["code"]), (409, "REJECTED"))
        self.assertEqual(self.control.epoch, 0)
        current = self.client.engine_core.rsi_scheduler({"action": "status"})
        self.assertEqual((current["max_num_active_reqs"], current["max_num_scheduled_tokens"]), (8, 2048))
        self.assertEqual(current["depth"], 0)
        self.assert_clean()
        # The scheduler has applied and undone a change. Its local epoch can
        # advance even though the user-facing revision did not commit.
        self.limits_probe.side_effect = None
        self.assertEqual((await self.apply("retry", spec=LIMITS))[0], 200)
        self.assertEqual(self.control.epoch, 1)

    async def test_target_reference_needs_a_cold_service_and_an_exact_pin(self):
        self.control.profile = "deployment-a"
        self.limits_probe.return_value = reference("changed")
        core = self.client.engine_core
        # Recreate a cold service whose original and effective values are B.
        for k, value in (("max_num_active_seqs", 2), ("max_num_scheduled_tokens", 512)):
            setattr(core.scheduler.scheduler_config, k, value)
        for k, value in LIMITS["limits"].items():
            setattr(core.scheduler, k, value)
        prior = dict(max_num_active_reqs=8, max_num_scheduled_tokens=2048)
        status, result = await self.control.handle("reference", {"prior": prior})
        self.assertEqual(status, 200, str(result)[:200])
        self.assertEqual(result["first"], result["repeat"])
        self.assert_clean()
        for profile, answer, success in (("deployment-b", "changed", False),
                                         ("deployment-a", "wrong", False),
                                         ("deployment-a", "changed", True)):
            self.create()
            self.control.profile = profile
            self.control.limit_pins = {result["pin"]}
            self.limits_probe.side_effect = [reference("A"), reference(answer),
                                            reference("A"), reference("A")]
            status, receipt = await self.apply(spec=LIMITS)
            self.assertEqual(status, 200 if success else 409)
            if success:
                self.assertEqual(receipt["policy"], "approved-cold-target")
                self.assertFalse(receipt["matches_reference"])
                self.assertEqual((await self.control.handle("reference", {"prior": prior}))[0], 409)
                self.assertEqual((await self.undo())[0], 200)
            self.assert_clean()

    async def test_foreign_scheduler_rollback_during_verification_is_fatal(self):
        def inject(action, result):
            if action == "apply":
                core.rsi_scheduler({"action": "rollback", "expected_epoch": result["epoch"]})
        core = self.client.engine_core
        core.inject = inject
        self.limits_probe.side_effect = self.verify_limits
        with patch.object(transaction, "_batch", side_effect=self.run_wave):
            await self.assert_closed(await self.apply(spec=LIMITS))

    async def test_abort_must_confirm_ranks_after_probe(self):
        def inject(action, replies):
            if action == "scores" and self.client.calls["abort"]:
                self.client.workers[1].participant.epoch += 1
        self.client.inject = inject
        await self.assert_closed(await self.apply(reject_rank=1))

    async def test_replacing_manager_breaks_distribution(self):
        def inject(action, replies):
            if action == "scores" and self.client.calls["install"]:
                self.client.workers[0].model_runner.cudagraph_manager = None
        self.client.inject = inject
        await self.assert_closed(await self.apply())

    async def test_graph_budget_allows_undo_and_leaves_eager_sites_available(self):
        for r in self.client.workers:
            r.participant.graph_limit = 2
        self.assertEqual((await self.apply())[0], 200)
        for r in self.client.workers:
            # Even a budget exhausted by an intervening failure must permit undo.
            r.participant.graph_limit = 1
        self.assertEqual((await self.undo())[0], 200)
        code, response = await self.apply("over")
        self.assertEqual(code, 409)
        self.assertIn("graph budget", response["reason"])
        self.client.input_processor = NS(assign_request_id=lambda id: id)
        self.assertEqual((await self.apply("api", site="api.input_processor.assign_request_id"))[0], 200)
        self.assertEqual((await self.undo("undo2", "api"))[0], 200)
        self.assert_clean()

    async def test_other_owner_pauses_during_drain(self):
        self.gate.idle.clear()
        job = asyncio.create_task(self.apply())
        while self.gate.open and not job.done():
            await asyncio.sleep(0)
        self.client.paused = True
        self.gate.idle.set()
        self.assertEqual((await job)[0], 409)
        self.assertTrue(self.client.paused and self.gate.open)
        self.assertFalse(self.client.calls["pause"])

    @unittest.skipUnless(os.name == "posix", "private journal permissions")
    async def test_journal_precedes_rank_decisions_and_survives_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d, patch.dict(os.environ, RSI_LIVE_JOURNAL_DIR=d):
            self.create()
            path = Path(d) / (self.control.instance + ".jsonl")

            def phases():
                return [json.loads(line)["phase"] for line in path.read_text().splitlines()]

            def inject(action, replies):
                if action in ("commit", "abort"):
                    self.assertEqual(phases()[-1], action)
            self.client.inject = inject
            self.assertEqual((await self.apply("bad", reject_rank=1))[0], 409)
            self.assertEqual((await self.apply())[0], 200)
            self.assertEqual(phases(), ["begin", "prepared", "abort", "rejected",
                                        "begin", "prepared", "commit", "verified", "resumed"])
            path.unlink()
            await self.assert_closed(await self.undo())

    async def test_full_weight_audit_detects_content_even_when_metadata_matches(self):
        from vllm_ascend_hotreload.live.audit import weights
        model = torch.nn.Module()
        model.register_parameter("weight", torch.nn.Parameter(torch.arange(240.).reshape(12, -1).t()))
        model.register_parameter("single", torch.nn.Parameter(torch.tensor(1.)))
        model.register_parameter("empty", torch.nn.Parameter(torch.empty(0)))
        self.assertEqual(weights(model), weights(model, 16))
        for w in self.client.workers:
            w.model_runner.get_model = lambda: model
        self.assertEqual((await self.control.handle("audit", {}))[0], 409)
        self.control.audit = True
        code, first = await self.control.handle("audit", {})
        self.assertEqual(code, 200)
        with torch.no_grad():
            model.weight[0, 0] += 1
        code, second = await self.control.handle("audit", {})
        self.assertEqual(code, 200)
        self.assertNotEqual(first["weights"][0]["content"]["sha256"], second["weights"][0]["content"]["sha256"])
        self.assert_clean()

    async def test_limits_failed_restoration_blocks_further_traffic(self):
        self.limits_probe.side_effect = [reference("A"), reference("wrong-B"), reference("wrong-A")]
        await self.assert_closed(await self.apply(spec=LIMITS))
        self.assertEqual(self.control.epoch, 0)

    async def test_limiting_ack_must_match_requested_values(self):
        def inject(action, result):
            if action == "apply":
                result["max_num_scheduled_tokens"] = 513

        self.client.engine_core.inject = inject
        await self.assert_closed(await self.apply(spec=LIMITS))
        self.assertEqual(self.control.epoch, 0)

    async def test_limits_must_not_ignore_a_dirty_binding(self):
        self.client.workers[1].participant.stage = "installed"
        await self.assert_closed(await self.apply(spec=LIMITS))
        self.assertEqual(self.client.engine_core.scheduler.max_num_active_reqs, 8)

    async def run_wave(self, controller, prompts, count):
        # Only generation is mocked here. Feed actual step counters through
        # the live scheduler observer, including the split of a long prompt.
        self.assertFalse(controller.gate.open)
        self.assertFalse(controller.client.paused)
        s = controller.client.engine_core.scheduler
        for i in range(0, len(prompts), s.max_num_active_reqs):
            group = prompts[i:i + s.max_num_active_reqs]
            pending = sum(map(len, group))
            while pending:
                pending -= s.schedule(len(group), pending).total_num_scheduled_tokens
            for _ in range(count - 1):
                s.schedule(len(group), len(group))
            s.running.clear()
        return [[[prompt[0]] * count, [[(42, -0.125, 1)]] * count] for prompt in prompts]

    async def test_limits_real_probe_exercises_both_boundaries_with_identical_waves(self):
        self.limits_probe.side_effect = self.verify_limits
        with patch.object(transaction, "_batch", side_effect=self.run_wave) as batch:
            status, result = await self.apply(spec=LIMITS)
            self.assertEqual(status, 200)
            self.assertEqual((await self.undo())[0], 200)
        waves = [call.args[1:] for call in batch.await_args_list]
        self.assertEqual(len(waves), 8)
        self.assertEqual(waves, waves[:2] * 4)
        self.assertEqual([(len(p), len(p[0]), count) for p, count in waves[:2]], [(8, 61, 6), (1, 1377, 6)])
        self.assertEqual(result["before"]["output"], result["after"]["output"])
        before, after = (result[phase]["metrics"] for phase in ("before", "after"))
        self.assertEqual((before["peak_active_reqs"], before["peak_scheduled_tokens"]), (8, 1377))
        self.assertEqual((after["peak_active_reqs"], after["peak_scheduled_tokens"]), (2, 512))
        self.assertEqual(before["total_scheduled_tokens"], after["total_scheduled_tokens"])
        self.assertGreater(after["steps"], before["steps"])
        self.assert_clean()

    async def test_limits_real_probe_does_not_accept_an_invalid_observation(self):
        self.limits_probe.side_effect = self.verify_limits

        def inject(action, result):
            if action == "status" and result["metrics"]["steps"] > 0:
                result["metrics"]["observation_errors"] = 1

        self.client.engine_core.inject = inject
        with patch.object(transaction, "_batch", side_effect=self.run_wave):
            await self.assert_closed(await self.apply(spec=LIMITS))

    async def test_limits_real_probe_rejects_unreachable_chunk_boundary(self):
        self.limits_probe.side_effect = self.verify_limits
        self.client.vllm_config.model_config.max_model_len = 512
        with patch.object(transaction, "_batch", side_effect=self.run_wave) as batch:
            status, result = await self.apply(spec=LIMITS)
        self.assertEqual((status, result["code"]), (409, "REJECTED"))
        batch.assert_not_called()
        self.assert_clean()

    async def test_asgi_drains_existing_requests_and_rejects_new_ones(self):
        entered, finish = asyncio.Event(), asyncio.Event()
        sent = []

        async def inference(scope, receive, send):
            entered.set()
            await finish.wait()

        async def send(event):
            sent.append(event)

        app = plugin.Admission(inference, self.gate)
        scope = {"type": "http", "path": "/v1/completions"}
        running = asyncio.create_task(app(scope, None, send))
        await asyncio.wait_for(entered.wait(), 1)
        update = asyncio.create_task(self.apply())
        try:
            for _ in range(50):
                if not self.gate.open:
                    break
                await asyncio.sleep(0)
            self.assertFalse(self.gate.open)
            self.assertEqual(self.gate.requests, 1)
            self.assertFalse(self.client.calls["pause"])
            self.assertEqual((await self.apply("overlap"))[1]["code"], "BUSY")
            await app(scope, None, send)
            self.assertEqual(sent[0]["status"], 503)
        finally:
            finish.set()
            await running
            result = await update
        self.assertEqual(result[0], 200)
        self.assert_clean(active=True)

    async def test_disconnected_stream_releases_admission_count(self):
        async def stream(scope, receive, send):
            self.assertFalse(self.gate.idle.is_set())
            raise asyncio.CancelledError

        app = plugin.Admission(stream, self.gate)
        with self.assertRaises(asyncio.CancelledError):
            await app({"type": "http", "path": "/v1/chat/completions"}, None, None)
        self.assertEqual(self.gate.requests, 0)
        self.assertTrue(self.gate.idle.is_set())
        self.assertEqual((await self.apply())[0], 200)

    async def http(self):
        app = FastAPI()
        endpoint = plugin.LivePlugin()
        with patch.object(plugin, "read_token", return_value=b"Bearer test"):
            endpoint.attach_router(app)
        self.gate = self.client.gate = endpoint.gate
        await endpoint.init_state(self.client, NS(), NS(host="127.0.0.1"))
        self.control = endpoint.control
        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(api.aclose)
        self.assertEqual((await api.get("/v1/rsi/status")).status_code, 401)
        api.headers["authorization"] = "Bearer test"
        return endpoint, api

    async def test_nonfinite_json_is_client_error_without_quarantine(self):
        _, api = await self.http()
        for index, value in enumerate(("NaN", "Infinity", "1e500")):
            request = self.body(str(index), spec=LIMITS)
            data = json.dumps(request).replace('"max_num_scheduled_tokens": 512', '"max_num_scheduled_tokens": ' + value)
            response = await api.post("/v1/rsi/apply", content=data, headers={"Content-Type": "application/json"})
            self.assertGreaterEqual(response.status_code, 400)
            self.assertLess(response.status_code, 500)
        self.assertFalse(self.client.calls["pause"])
        self.assert_clean()

    async def test_cancelled_management_http_call_does_not_cancel_commit(self):
        endpoint, api = await self.http()
        original = self.client.collective_rpc
        entered, proceed = asyncio.Event(), asyncio.Event()

        async def block(method, *, timeout, args):
            if args[0] == "install":
                entered.set()
                await proceed.wait()
            return await original(method, timeout=timeout, args=args)

        self.client.collective_rpc = block
        body = self.body()
        request = asyncio.create_task(api.post("/v1/rsi/apply", json=body))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            request.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request
            self.assertFalse(self.gate.open)
            self.assertTrue(endpoint.jobs)
        finally:
            proceed.set()
            await asyncio.gather(*endpoint.jobs)
        receipt = await api.get("/v1/rsi/receipt", params={"request_id": "trial"})
        self.assertEqual(receipt.json()["code"], "COMMITTED")
        self.assertTrue((await api.post("/v1/rsi/apply", json=body)).json()["replayed"])
        self.assertEqual(self.client.calls["commit"], 1)
        self.assert_clean(active=True)

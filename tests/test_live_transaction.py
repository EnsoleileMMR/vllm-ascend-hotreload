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


class Block(torch.nn.Module):
    def forward(self, x):
        return x + self.offset


class StackedModel(Model):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(3))
        for index, block in enumerate(self.blocks):
            block.offset = index
        self.skip_zero = False

    def forward(self):
        values = super().forward()
        for i, block in enumerate(self.blocks):
            if i or not self.skip_zero:
                values = block(values)
        return values


class Program:
    def __init__(self, output):
        self.output = output

    def replay(self):
        return self.output


class Rank:
    def __init__(self, index, shapes):
        self.rank = index
        self.capture_shapes = tuple(shapes)
        model = Model()
        manager = NS(
            graphs={Batch(n): Program(model.forward()) for n in self.capture_shapes},
            _graphs_captured=bool(shapes),
            _capture_stream=lambda desc: None,
            needs_capture=lambda: bool(shapes),
        )
        manager.run_fullgraph = lambda desc: manager.graphs[desc].replay()
        self.model_runner = NS(
            model=model,
            get_model=lambda: model,
            rank=index,
            vllm_config=NS(compilation_config=NS(mode=NS(value=0))),
            cudagraph_manager=manager,
        )
        self.participant = worker.Participant(self)
        # This fixture replaces the NPU release/capture lifecycle, but uses
        # the same descriptor probes and validates them before installation.
        self.participant.graphs.prepare_recapture = self.participant.graphs.validate_hooks
        self.participant.graphs.recapture = self.recapture
        self.fail_capture = False

    def recapture(self):
        manager = self.model_runner.cudagraph_manager
        manager.graphs.clear()
        if self.fail_capture:
            self.fail_capture = False
            raise RuntimeError("failed after old graph retirement")
        for n in self.capture_shapes:
            shape = Batch(n)
            manager._capture_stream(shape)
            manager.graphs[shape] = Program(self.model_runner.model.forward())
        self.participant.graphs._finish_capture()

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
        if getattr(params, "prompt_logprobs", None):
            self.calls["teacher"] += 1
            ids = prompt["prompt_token_ids"]
            for rank in self.workers:
                rank.step(0)
            stage = self.workers[0].participant
            drift = getattr(self, "teacher_drift", {}).get(stage.epoch, 0.0)
            if drift is None:
                raise ValueError("no prompt score data")
            rows = [None] + [{t: NS(logprob=-i - 2.0 + drift)} for i, t in enumerate(ids[1:])]
            yield NS(prompt_token_ids=ids, prompt_logprobs=rows, finished=True)
            return
        if hasattr(self, "input_processor"):
            self.input_processor.assign_request_id(request_id)
        index = prompt["prompt_token_ids"][-1] - 195
        for rank in self.workers:
            rank.step(index)
        # Fixed token IDs and probabilities hide score changes. Full logits
        # must independently catch a silently incorrect replacement.
        output = NS(token_ids=[1, 2, 3][:params.max_tokens], logprobs=[{4: NS(logprob=-0.2, rank=1)}] * 3)
        yield NS(outputs=[output], finished=not self.bad_output)

    async def collective_rpc(self, method, *, timeout, args):
        assert method == "live_reload_action"
        action, data = args[:2]
        if action not in ("plan", "sites", "status", "source_targets", "boot_status"):
            assert self.paused and not self.gate.open
        self.calls[action] += 1
        replies = []
        for rank in self.workers:
            try:
                fields = rank.participant.run(action, data)
                replies.append(dict(ok=True, rank=rank.rank, ms=rank.rank, **fields))
            except (RuntimeError, ValueError) as exc:
                replies.append(dict(ok=False, rank=rank.rank, error=str(exc)))
            if len(args) == 3:
                replies[-1]["rsi_ack"] = dict(args[2])
        self.inject(action, replies)
        return replies[::-1]  # Arrival order must not define rank identity.

    def inject(self, action, replies):
        pass


class Transactions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full"))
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

    async def test_trial_keeps_one_gate_and_a_stable_revision(self):
        seen = []
        self.client.inject = lambda action, _: seen.append((action, self.gate.open))
        status, result = await self.control.handle("trial", self.body())
        self.assertEqual((status, result["code"], result["epoch"]), (200, "TRIAL_RESTORED", 0))
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(self.control.code_epoch, 2)
        self.assertEqual(self.control.history, [])
        self.assertEqual(self.client.calls["install"], 2)
        self.assertFalse(any(opened for a, opened in seen if a in ("install", "commit", "probe", "scores")))
        self.assertTrue((await self.control.handle("trial", self.body()))[1]["replayed"])
        self.assertEqual(self.client.calls["install"], 2)
        self.assert_clean()
        self.assertEqual((await self.apply("publish"))[0], 200)

    async def test_managed_trial_removes_instrumentation(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create()
            scheduler = self.client.engine_core.scheduler
            original = scheduler.schedule
            previous = "schedule" in vars(scheduler)
            generate = self.client.generate

            async def scheduled(*args, **kwargs):
                scheduler.schedule(0, 1)
                async for answer in generate(*args, **kwargs):
                    yield answer

            self.client.generate = scheduled
            self.assertEqual((await self.control.handle("status", {}))[0], 200)
            self.assertEqual(scheduler.schedule, original)
            for rid, spec in (("graph", CODE), ("limits", LIMITS),
                              ("scheduler", dict(CODE, site="engine.scheduler.schedule"))):
                status, result = await self.control.handle("trial", self.body(rid, spec))
                self.assertEqual((status, result["code"]), (200, "TRIAL_RESTORED"), str(result)[:350])
                self.assertEqual(scheduler.schedule, original)
                self.assertEqual("schedule" in vars(scheduler), previous)
                self.assertTrue(all(not hasattr(w.participant, "service_probe") for w in self.client.workers))
                self.assert_clean()

    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_managed_independent_publications_are_lifo(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create()
            self.client.input_processor = NS(assign_request_id=lambda rid: rid)
            api = dict(CODE, site="api.input_processor.assign_request_id")
            self.assertEqual((await self.apply("one"))[0], 200)
            self.assertEqual((await self.apply("same"))[0], 409)
            self.assertEqual((await self.apply("two", api))[0], 200)
            self.assertEqual((await self.control.handle("trial", self.body("tmp", LIMITS)))[0], 200)
            self.assertEqual(self.control.epoch, 2)
            self.assertEqual((await self.apply("three", LIMITS))[0], 200)
            self.assertEqual((await self.undo("too-early", "one"))[0], 409)
            for version in ("three", "two", "one"):
                self.assertEqual((await self.undo("undo-" + version, version))[0], 200)
            self.assertEqual(self.control.epoch, 6)
            self.assert_clean()

    async def test_unsupported_discovery_keeps_native_serving_available(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create()
            with patch.object(self.client, "collective_rpc", side_effect=ValueError("unknown graph manager")):
                status, result = await self.control.handle("plan", CODE)
            self.assertEqual((status, result["code"]), (409, "UNSUPPORTED"))
            self.assertTrue(self.gate.open)
            self.assertIsNone(self.control.quarantined)
            self.assertFalse(self.client.paused)
            self.assertEqual((await self.control.handle("plan", CODE))[0], 200)

    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_worker_publications_preserve_parent_on_child_failure(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create(shapes=())
            for rank in self.client.workers:
                runner = rank.model_runner
                runner.sample = lambda x: x
                rank.participant = worker.Participant(rank)
                step = rank.step

                def sample_step(index, step=step, runner=runner):
                    step(runner.sample(index))

                rank.step = sample_step
            first = dict(CODE, site="runner.sample")
            self.assertEqual((await self.apply("parent", first))[0], 200)
            parent = self.control.active_digest
            self.assertEqual((await self.apply("rejected-child", reject_rank=1))[0], 409)
            self.assertEqual(self.control.active_digest, parent)
            self.assertEqual((await self.control.handle("trial", self.body("preview")))[0], 200)
            self.assertEqual(self.control.code_stack, [parent])
            self.assertEqual((await self.apply("child"))[0], 200)
            self.assertEqual(len(self.control.code_stack), 2)
            self.assertEqual((await self.undo("undo-child", "child"))[0], 200)
            self.assertEqual(self.control.code_stack, [parent])
            self.assertEqual((await self.undo("undo-parent", "parent"))[0], 200)
            self.assertEqual(self.control.code_stack, [])
            self.assert_clean()

    async def test_batch_is_one_revision_and_rolls_back_in_reverse(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create()
            self.client.input_processor = NS(assign_request_id=lambda rid: rid)
            api = dict(CODE, site="api.input_processor.assign_request_id")
            batch = {"kind": "batch", "changes": [CODE, api, LIMITS]}
            status, preview = await self.control.handle("plan", batch)
            self.assertEqual(status, 200, preview)
            self.assertEqual(preview["plan"]["levels"], ["L0", "L2", "L4"])
            self.assertEqual((await self.apply("limit", batch, max_level="L2"))[0], 409)
            self.assertEqual(self.client.calls["pause"], 0)
            status, receipt = await self.control.handle("trial", self.body("trial-all", batch))
            self.assertEqual(status, 200, str(receipt)[:350])
            self.assertEqual([step["kind"] for step in receipt["restoration"]["steps"]],
                             ["scheduler", "python", "python"])
            self.assertEqual(self.control.epoch, 0)
            self.assert_clean()
            self.assertEqual((await self.apply("publish-all", batch))[0], 200)
            self.assertEqual(self.control.epoch, 1)
            self.assertEqual(len(self.control.history), 1)
            self.assertEqual((await self.undo("undo-all", "publish-all"))[0], 200)
            self.assertEqual(self.control.epoch, 2)
            self.assert_clean()

    async def test_batch_second_failure_compensates_first(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/tmp/test-session"):
            self.create(shapes=())
            processor = NS(assign_request_id=lambda rid: rid)
            self.client.input_processor = processor
            original = processor.assign_request_id
            api = dict(CODE, site="api.input_processor.assign_request_id")
            wrong = dict(CODE, variant="zero_test")
            batch = {"kind": "batch", "changes": [api, wrong]}
            status, receipt = await self.apply("joint", batch)
            self.assertEqual(status, 409, str(receipt)[:350])
            self.assertEqual(len(receipt["compensation"]), 1)
            self.assertIs(processor.assign_request_id, original)
            self.assertEqual(self.control.epoch, 0)
            self.assert_clean()

    async def test_trial_refuses_before_pause_or_install(self):
        self.gate.requests = 1
        self.assertEqual((await self.control.handle("trial", self.body()))[0], 409)
        self.gate.requests = 0
        self.assertEqual((await self.control.handle("trial", self.body("low", max_level="L0")))[0], 409)
        self.assertEqual(self.client.calls["pause"], 0)
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_prefix_cache_is_reset_only_inside_the_fence(self):
        self.client.vllm_config.cache_config.enable_prefix_caching = True
        marks = []

        async def reset_prefix_cache(reset_running_requests, reset_connector):
            self.assertFalse(reset_running_requests or reset_connector)
            self.assertTrue(self.client.paused)
            self.assertFalse(self.gate.open)
            marks.append(self.client.calls["install"])
            return True

        self.client.reset_prefix_cache = reset_prefix_cache
        await self.control.handle("status", {})
        await self.control.handle("plan", CODE)
        self.assertFalse(marks)
        status, answer = await self.control.handle("trial", self.body())
        self.assertEqual(status, 200, str(answer)[:400])
        self.assertTrue(answer["prefix_cache_invalidated"])
        self.assertTrue({0, 1, 2}.issubset(marks))
        self.assert_clean()
        self.client.reset_prefix_cache = AsyncMock(return_value=False)
        status, _ = await self.control.handle("trial", self.body("blocked"))
        self.assertEqual(status, 409)
        self.assert_clean()
        self.client.reset_prefix_cache = AsyncMock(side_effect=[True, False])
        await self.assert_closed(await self.control.handle("trial", self.body("inconsistent")))

    async def test_worktree_plan_is_frozen_and_executes_on_both_ranks(self):
        from tests.test_worktree import new_checkout
        from vllm_ascend_hotreload.managed.controller import Controller as Deployment
        from vllm_ascend_hotreload.managed.source import Workspace
        from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint
        root, repo, path, original = new_checkout(self, Model)
        env = {"ASCEND_HOTRELOAD_SESSION": str(root)}
        source = Workspace(repo, root, env)
        with patch.dict(os.environ, env):
            self.create()
            endpoint = ManagedEndpoint()
            endpoint.control = self.control
            endpoint.info = {"topology": {"tp": 2}, "features": {}, "restrictions": []}
            endpoint.instance = self.control.instance
            deployment = Deployment(root, source)

            async def discover():
                return [(None, await endpoint.handle({"action": "snapshot"}))]

            async def request(path, state, action, body):
                return await endpoint.handle({"action": action, "instance": state["instance"], "body": body})

            deployment.discover, deployment.request = discover, request
            msg = {"action": "plan", "worktree": str(repo)}
            self.assertEqual((await deployment.handle(msg))["code"], "NOOP")
            path.write_text(original.replace("3.0])", "3.0]).clone()"), encoding="utf8")
            result = await deployment.handle(msg)
            self.assertEqual(result["code"], "PLANNED", result)
            self.assertEqual(result["spec"]["site"], "model.forward")
            self.assertEqual(result["source"]["qualname"], "Model.forward")
            path.write_text(original.replace("3.0])", "99.0])"), encoding="utf8")
            trial = await deployment.handle({"action": "trial", "plan_id": result["plan_id"], "request_id": "x"})
            self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:500])
            self.assertEqual(trial["revision"], 0)
            self.assertEqual(len(trial["evidence"]["workers"]), 2)
            self.assert_clean()
            bad = await deployment.handle({**msg, "action": "trial", "request_id": "wrong"})
            self.assertEqual(bad["code"], "REJECTED", str(bad)[:500])
            self.assertIn("restored", bad["evidence"])
            self.assert_clean()
            kept = await deployment.handle({"action": "apply", "trial_id": "x", "request_id": "keep"})
            self.assertEqual((kept["code"], kept["revision"]), ("COMMITTED", 1))
            self.assert_clean(active=True)
            undo = await deployment.handle({"action": "rollback", "request_id": "undo", "to": 0})
            self.assertEqual((undo["code"], undo["revision"]), ("ROLLED_BACK", 2))
            self.assert_clean()

    async def _group_plan(self, shapes, *, ref=None):
        from tests.test_worktree import new_checkout
        from vllm_ascend_hotreload.managed.controller import Controller as Deployment
        from vllm_ascend_hotreload.managed.source import Workspace
        from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint
        root, repo, path, original = new_checkout(self, Block)
        env = {"ASCEND_HOTRELOAD_SESSION": str(root)}
        source = Workspace(repo, root, env)
        running = patch.dict(os.environ, env)
        running.start()
        self.addCleanup(running.stop)
        with patch(__name__ + ".Model", StackedModel):
            self.create(shapes)
        endpoint = ManagedEndpoint()
        endpoint.control = self.control
        endpoint.info = {"topology": {"tp": 2}, "features": {}, "restrictions": []}
        endpoint.instance = self.control.instance
        deployment = Deployment(root, source)

        async def discover():
            return [(None, await endpoint.handle({"action": "snapshot"}))]

        async def request(path, state, action, body):
            return await endpoint.handle({"action": action, "instance": state["instance"], "body": body})

        deployment.discover, deployment.request = discover, request
        msg = {"action": "plan", "worktree": str(repo)}
        path.write_text(original.replace("x + self.offset", "x.clone() + self.offset"), encoding="utf8")
        ambiguous = await deployment.handle(msg)
        self.assertEqual(ambiguous["code"], "AMBIGUOUS_OWNER", ambiguous)
        gate = {"logprob_ref": ref} if ref is not None else {}
        result = await deployment.handle({**msg, "all_matches": True, **gate})
        self.assertEqual(result["code"], "PLANNED", str(result)[:500])
        self.assertEqual(result["spec"]["targets"], [f"model.blocks.{i}.forward" for i in range(3)])
        self.assertEqual(ambiguous["matches"], result["spec"]["targets"])
        self.assertEqual(result["runtime"]["targets"], result["spec"]["targets"])
        return deployment, result

    async def test_group_uses_each_original_receiver_and_one_graph_capture(self):
        deployment, plan = await self._group_plan((1, 2))
        trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:500])
        self.assert_clean()
        kept = await deployment.handle({"action": "apply", "trial_id": "probe", "request_id": "commit"})
        self.assertEqual(kept["code"], "COMMITTED", str(kept)[:500])
        for rank in self.client.workers:
            self.assertEqual(rank.participant.graphs.rebuilds, 3)
            self.assertEqual(rank.participant.active.stats()["member_captures"], [2, 2, 2])
            self.assertEqual(rank.participant.recordings, {"1": 3, "2": 3})
            self.assertTrue(all("forward" in vars(block) for block in rank.model_runner.model.blocks))
        status, data = await self.control.handle("plan", dict(kind="python", site="model.blocks.1.forward",
                                                              variant="observe"))
        self.assertNotEqual(status, 200)
        self.assertIn("already published", data["reason"])
        undo = await deployment.handle({"action": "rollback", "to": 0, "request_id": "undo"})
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:500])
        for rank in self.client.workers:
            self.assertEqual(rank.participant.graphs.rebuilds, 4)
            self.assertFalse(any("forward" in vars(block) for block in rank.model_runner.model.blocks))
        self.assert_clean()

    async def test_managed_larger_capture_plan_verifies_every_shape(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="managed"):
            self.create(tuple(range(1, 19)))
            s = self.client.engine_core.scheduler
            s.scheduler_config.max_num_seqs = s.max_num_active_reqs = 24
            status, result = await self.control.handle("trial", self.body())
            self.assertEqual((status, result["code"]), (200, "TRIAL_RESTORED"), str(result)[:500])
            for replay in result["after"]["replay"]:
                self.assertTrue(all(replay[str(i)] > 0 for i in range(1, 19)))
            self.assert_clean()

    def test_prompt_wave_uses_the_real_step_budget(self):
        c = self.control
        c.managed = True
        c.scheduler_state = {"max_num_active_reqs": 512, "max_num_scheduled_tokens": 1024}
        transaction._check_shapes(c, [1, 256, 512], c.scheduler_state)
        prompts = transaction._prompts(c, 512)
        self.assertEqual(sum(map(len, prompts)), 1024)
        self.assertEqual(len({row[-1] for row in prompts}), 512)
        c.scheduler_state["max_num_scheduled_tokens"] = 256
        with self.assertRaisesRegex(transaction.Refused, "256-sequence"):
            transaction._check_shapes(c, [1, 512], c.scheduler_state)
        c.managed = False
        with self.assertRaisesRegex(transaction.Refused, "16-sequence"):
            transaction._check_shapes(c, [1, 32], c.scheduler_state)

    async def test_group_rejects_one_skipped_layer_even_when_eager_output_matches(self):
        deployment, plan = await self._group_plan(())
        self.client.workers[1].model_runner.model.skip_zero = True
        trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:500])
        self.assertIn("member not reached", trial["evidence"]["reason"])
        self.assertIn("first=model.blocks.0.forward", trial["evidence"]["reason"])
        self.assertEqual(trial["evidence"]["failure_at"]["first_error"]["step"], "verify_candidate")
        self.assert_clean()
        self.client.workers[1].model_runner.model.skip_zero = False
        again = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "again"})
        self.assertEqual(again["code"], "TRIAL_RESTORED", str(again)[:500])
        self.assert_clean()

    async def test_group_checks_each_capture_bucket_and_restores_after_failure(self):
        deployment, plan = await self._group_plan((1, 2))
        rank = self.client.workers[1]
        manager = rank.model_runner.cudagraph_manager
        manager._capture_stream = lambda desc: setattr(rank.model_runner.model, "skip_zero", desc.num_tokens == 2)
        trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:500])
        self.assertIn("recording evidence", trial["evidence"]["reason"])
        self.assertIn("shape=2, missed=1, first=model.blocks.0.forward", trial["evidence"]["reason"])
        self.assertEqual(trial["evidence"]["failure_at"]["first_error"]["step"], "rebuild")
        self.assert_clean()
        for rank in self.client.workers:
            self.assertFalse(any("forward" in vars(block) for block in rank.model_runner.model.blocks))

    async def test_group_frozen_plan_refuses_an_added_receiver_on_one_rank(self):
        deployment, plan = await self._group_plan(())
        group = self.client.workers[0].model_runner.model.blocks
        extra = Block()
        extra.offset = 0
        group.append(extra)
        trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:500])
        self.assertIn("receivers changed", trial["evidence"]["reason"])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_group_partial_install_restores_already_bound_members_on_all_ranks(self):
        deployment, plan = await self._group_plan(())
        bad = self.client.workers[1].model_runner.model.blocks[1]
        original = worker.Binding.install

        def fail_at_second_member(binding):
            if binding.target.owner is bad and binding.target.name == "forward":
                raise ValueError("cannot install second layer")
            original(binding)

        with patch.object(worker.Binding, "install", fail_at_second_member):
            trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:500])
        self.assertIn("second layer", trial["evidence"]["reason"])
        self.assert_clean()
        for rank in self.client.workers:
            self.assertFalse(any("forward" in vars(block) for block in rank.model_runner.model.blocks))

    async def test_group_lost_scope_on_every_rank_cannot_count_as_success(self):
        deployment, plan = await self._group_plan(())

        def forget_targets(action, replies):
            if action == "prepare":
                for rank in replies:
                    rank["plan"].pop("targets")

        self.client.inject = forget_targets
        trial = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "probe"})
        self.assertEqual(trial["code"], "REJECTED", str(trial)[:500])
        self.assertIn("different change scope", trial["evidence"]["reason"])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_teacher_reference_is_frozen_through_trial_publish_and_rollback(self):
        from tests.test_reference import reference
        ref = reference()
        deployment, plan = await self._group_plan((1, 2), ref=ref)
        self.assertEqual(self.client.calls["teacher"], 0)
        self.assertEqual(plan["logprob_ref"], ref)
        ref["logprobs"][0] = -99.0
        request = {"action": "trial", "request_id": "probe", "plan_id": plan["plan_id"]}
        self.assertEqual((await deployment.handle({**request, "logprob_ref": ref}))["code"], "INVALID_FIELDS")
        trial = await deployment.handle(request)
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:500])
        self.assertEqual(set(trial["evidence"]["logprob"]), {"before", "candidate", "restored"})
        kept = await deployment.handle({"action": "apply", "trial_id": "probe", "request_id": "publish"})
        self.assertEqual(kept["code"], "COMMITTED", str(kept)[:500])
        self.assertEqual(set(kept["evidence"]["logprob"]), {"before", "candidate"})
        restored = await deployment.handle({"action": "rollback", "request_id": "undo", "to": 0})
        self.assertEqual(restored["code"], "ROLLED_BACK", str(restored)[:500])
        self.assertEqual(set(restored["evidence"]["logprob"]), {"restored"})
        self.assertEqual(self.client.calls["teacher"], 12)
        self.assert_clean()

    async def test_teacher_gate_reverts_a_published_candidate_before_admission(self):
        from tests.test_reference import reference
        deployment, plan = await self._group_plan((), ref=reference())
        self.client.teacher_drift = {1: 0.0625}
        result = await deployment.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": "publish"})
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        proof = result["evidence"]
        self.assertIn("candidate probabilities", proof["reason"])
        self.assertFalse(proof["logprob"]["candidate"]["passed"])
        self.assertTrue(proof["logprob"]["restored"]["passed"])
        self.assertTrue(proof["baseline_restored"])
        self.assertEqual((self.control.history, self.control.epoch, self.control.code_epoch), ([], 0, 2))
        self.assert_clean()

    async def test_teacher_baseline_failure_does_not_install(self):
        from tests.test_reference import reference
        deployment, plan = await self._group_plan((), ref=reference())
        self.client.teacher_drift = {0: 1.0}
        result = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "trial"})
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        self.assertIn("baseline probabilities", result["evidence"]["reason"])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_teacher_missing_candidate_probabilities_restore_if_drained(self):
        from tests.test_reference import reference
        deployment, plan = await self._group_plan((), ref=reference())
        self.client.teacher_drift = {1: None}
        result = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "trial"})
        self.assertEqual(result["code"], "REJECTED", str(result)[:500])
        self.assertIn("candidate probabilities", result["evidence"]["reason"])
        self.assertTrue(result["evidence"]["baseline_restored"])
        self.assert_clean()

    async def test_teacher_restoration_drift_never_reopens_admission(self):
        from tests.test_reference import reference
        deployment, plan = await self._group_plan((), ref=reference())
        self.client.teacher_drift = {2: -0.5}
        result = await deployment.handle({"action": "trial", "plan_id": plan["plan_id"], "request_id": "trial"})
        self.assertEqual(result["code"], "RECOVERY_REQUIRED", str(result)[:500])
        self.assertFalse(self.gate.open)
        self.assertIn("restored probabilities", self.control.quarantined)
        self.assertEqual((await deployment.handle({"action": "status"}))["code"], "RECOVERY_REQUIRED")

    async def test_failed_trial_restoration_never_serves_candidate(self):
        def refuse_restore(action, replies):
            if action == "prepare" and self.client.calls["prepare"] == 2:
                replies[0].update(ok=False, error="restore refused")

        self.client.inject = refuse_restore
        await self.assert_closed(await self.control.handle("trial", self.body()))

    async def test_timing_only_in_trial_and_no_instrumented_tokens(self):
        original = self.client.generate
        measured = []

        async def generate(prompt, params, request_id):
            if request_id.startswith("rsi-measure-"):
                self.assertFalse(self.gate.open)
                self.assertFalse(self.client.paused)
                self.assertFalse(any(w.participant.observer for w in self.client.workers))
                measured.append(self.client.calls["install"])
                for n in range(1, params.max_tokens + 1):
                    yield NS(finished=n == params.max_tokens, outputs=[NS(token_ids=[4]*n)])
            else:
                async for item in original(prompt, params, request_id):
                    yield item

        self.client.generate = generate
        self.assertEqual((await self.apply("bad", benchmark=3))[0], 409)
        status, answer = await self.control.handle("trial", self.body(benchmark=3))
        self.assertEqual(status, 200, str(answer)[:400])
        self.assertEqual(measured, [0]*4 + [1]*4 + [2]*4)
        self.assertTrue(answer["benchmark"]["output_match"])
        self.assertEqual(len(answer["benchmark"]["candidate"]["samples"]), 3)
        self.assert_clean()

    async def test_benchmark_rejects_wrong_output_after_proven_undo(self):
        from tests.test_evaluator import run
        with patch("vllm_ascend_hotreload.managed.evaluator.measure",
                   side_effect=[run(5), run(15, output="wrong"), run(5)]):
            status, answer = await self.control.handle("trial", self.body(benchmark=3))
        self.assertEqual((status, answer["code"]), (409, "REJECTED"))
        self.assertTrue(answer["baseline_restored"])
        self.assert_clean()

    async def test_benchmark_restoration_drift_is_quarantined(self):
        from tests.test_evaluator import run
        with patch("vllm_ascend_hotreload.managed.evaluator.measure",
                   side_effect=[run(5), run(15), run(5, output="drift")]):
            await self.assert_closed(await self.control.handle("trial", self.body(benchmark=3)))

    async def test_status_does_not_arm_replay_or_synchronize(self):
        originals = [rank.model_runner.cudagraph_manager.run_fullgraph for rank in self.client.workers]
        with patch.object(torch.npu, "synchronize", side_effect=AssertionError("unwanted device sync")):
            self.assertEqual((await self.control.handle("status", {}))[0], 200)
        self.assertEqual((await self.control.handle("trial", self.body()))[0], 200)
        for rank, original in zip(self.client.workers, originals):
            self.assertIs(rank.model_runner.cudagraph_manager.run_fullgraph, original)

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
        def fn():
            return None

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
        baseline = dict(reference("A"), tokens=[["a" * 64, "b" * 64]])
        altered = dict(reference("wrong-B"), tokens=[["a" * 64, "c" * 64]])
        self.limits_probe.side_effect = [baseline, altered, baseline]
        status, result = await self.apply(spec=LIMITS)
        self.assertEqual((status, result["code"]), (409, "REJECTED"))
        self.assertEqual(result["limit_difference"], {
            "baseline": "pre_change", "code": "TOKENS_CHANGED", "compared_requests": 2,
            "changed_token_sequences": 1, "examples": [{"wave": 0, "dp": 0, "request": 1}],
        })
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
                self.assertEqual(receipt["limit_difference"]["code"], "UNCLASSIFIED")
                self.assertEqual((await self.control.handle("reference", {"prior": prior}))[0], 409)
                self.assertEqual((await self.undo())[0], 200)
            self.assert_clean()

    async def test_managed_cold_limit_evidence_is_fenced_and_repeatable(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/private", RSI_LIVE_LIMITS_PROFILE="stock-A"):
            self.create()
            operation = self.body("cal", {"prior": {"max_num_active_reqs": 4, "max_num_scheduled_tokens": 2048}},
                                  on_busy="refuse")
            status, result = await self.control.handle("limits-reference", operation)
            self.assertEqual(status, 200, str(result)[:300])
            self.assertEqual((result["code"], result["epoch"], result["request_id"]), ("REFERENCE", 0, "cal"))
            self.assertEqual(result["evidence"]["deployment"], "stock-A")
            self.assertEqual(self.limits_probe.await_count, 2)
            _, replay = await self.control.handle("limits-reference", operation)
            self.assertTrue(replay["replayed"])
            self.assertEqual(self.limits_probe.await_count, 2)
            self.assertFalse(self.control.history)
            self.assert_clean()

    async def test_managed_cold_limits_reject_busy_unstable_and_preapproved_runs(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/private", RSI_LIVE_LIMITS_PROFILE="stock-A"):
            self.create()
            spec = {"prior": {"max_num_active_reqs": 4, "max_num_scheduled_tokens": 2048}}
            self.control.limit_pins = {"a" * 64}
            self.assertEqual((await self.control.handle("limits-reference", self.body("pin", spec)))[0], 409)
            self.control.limit_pins = set()
            self.control.limit_store = {"root": "/unused"}
            self.assertEqual((await self.control.handle("limits-reference", self.body("store", spec)))[0], 409)
            self.control.limit_store = None
            self.client.get_num_unfinished_requests = lambda: 1
            attempt = self.body("busy-cal", spec, on_busy="refuse")
            status, result = await self.control.handle("limits-reference", attempt)
            self.assertEqual(status, 409)
            self.assertIn("BUSY", result["reason"])
            self.assertEqual(self.client.calls["pause"], 0)
            self.client.get_num_unfinished_requests = lambda: 0
            self.limits_probe.side_effect = [reference("one"), reference("two")]
            status, result = await self.control.handle("limits-reference", self.body("different", spec))
            self.assertEqual(status, 409, str(result)[:240])
            self.assertNotIn("pin", result)
            self.assertIn("unstable", result["reason"])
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

    async def test_managed_single_core_rejects_old_call_id_at_commit(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/isolated"):
            self.create()
            acks = []

            def replay(action, rows):
                if action == "prepare":
                    acks.append(rows[0]["rsi_ack"].copy())
                if action == "commit":
                    rows[1]["rsi_ack"] = acks[0]

            self.client.inject = replay
            await self.assert_closed(await self.apply())
            self.assertIn("late Worker acknowledgment", self.control.quarantined)

    async def test_managed_checkpoint_owner_cannot_be_resumed_by_reload(self):
        with patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION="/isolated"):
            self.create()
            self.client.checkpoint_state = AsyncMock(return_value=("prepared", None))
            self.client.is_sleeping = AsyncMock(return_value=False)
            for operation in ("sites", "plan"):
                _, response = await self.control.handle(operation, CODE if operation == "plan" else {})
                self.assertEqual(response["code"], "BUSY")
            self.assertFalse(self.client.calls)
            self.client.checkpoint_state.return_value = ("running", None)
            self.assertEqual((await self.control.handle("plan", CODE))[0], 200)
            self.client.is_sleeping.return_value = True
            self.assertEqual((await self.apply("sleeping"))[1]["code"], "REJECTED")
            self.assertEqual((self.client.calls["resume"], self.client.calls["pause"]), (0, 0))
            self.assert_clean()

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

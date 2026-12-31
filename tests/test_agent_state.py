"""Exercise TP1 state guards across a real checkpoint and two distinct admission fences."""
import gc
import time
import unittest
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch
from weakref import ref

from . import test_trial_state as storage
from vllm_ascend_hotreload import rollback
from vllm_ascend_hotreload.live import rollback_io
from vllm_ascend_hotreload.live import trial_state, transaction as tx
from vllm_ascend_hotreload.managed import tools as control
from vllm_ascend_hotreload.tools.protocol import Invalid


class AcrossPublication(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = storage.Controller.asyncSetUp

    async def establish(self):
        c = self.c
        c.managed, c.group, c.epoch, c.journal = True, None, 0, Mock()
        c.client = NS(vllm_config=self.worker.runner.vllm_config)
        self.spec["variant"] = "child"
        self.out.update(request_id="first", timings={}, _start=time.perf_counter())
        await trial_state.begin(c, self.spec, self.out)
        self.worker.runner.ids[:] = 12
        self.worker.active = NS(digest="child", variant="child")
        await trial_state.reset(c, "candidate_final", finish=True)
        self.assertEqual(self.worker.runner.ids.tolist(), [0, 1, 2])
        c.epoch = c.code_epoch = self.worker.epoch = 1
        c.active_digest = "child"
        c.history.append(("first", self.spec))
        c.receipts = {"first": (None, 200, dict(self.out, code="COMMITTED"))}
        # Legitimate inference ran after commit. Rolling back must never replay
        # the state bytes from an earlier request.
        self.worker.runner.ids[:] = [7, 11, 13]

    async def undo(self, *, reject=False, rebind=False):
        c = self.c
        out = dict(request_id="second", timings={}, _start=time.perf_counter())
        self.result = out
        self.publish = AsyncMock()
        c._tool_reverse = out["request_id"]

        async def transition(control, *args, **kwargs):
            self.assertFalse(control.gate.open)
            self.assertEqual(self.worker.runner.ids.tolist(), [7, 11, 13])
            self.worker.runner.ids[:] = 42
            if rebind:
                self.worker.runner.ids = self.worker.runner.ids.copy()
            if reject:
                out["restored"] = {}
                raise tx.Refused("simulated reverse refusal")
            self.worker.active = None

        with patch.object(tx, "_drain", AsyncMock()), patch.object(tx, "_transition", transition), \
                patch.object(tx, "_healthy"), patch.object(tx, "_release", AsyncMock()), \
                patch.object(tx, "_publish", self.publish), patch.object(tx.progress, "mark"), \
                patch.object(tx.progress, "remember_error"), \
                patch.object(import_module("vllm_ascend_hotreload.verifier.application"),
                             "confirm_recovery", return_value=True), \
                patch.object(import_module("vllm_ascend_hotreload.live.release_barrier"), "hold"):
            await tx._change(c, self.spec, True, None, out)

    async def test_undo_restores_current_scratch_not_original_publication_bytes(self):
        await self.establish()
        await self.undo()
        self.assertEqual(self.worker.runner.ids.tolist(), [7, 11, 13])
        self.assertTrue(self.result["trial_buffers"]["verified"])
        self.assertIsNone(self.worker.trial_buffers)
        self.publish.assert_awaited_once()

    async def test_failed_reverse_restores_latest_bytes_and_keeps_recovery(self):
        await self.establish()
        right = list(self.c.history)
        with self.assertRaisesRegex(tx.Refused, "simulated reverse refusal"):
            await self.undo(reject=True)
        self.assertEqual(self.worker.runner.ids.tolist(), [7, 11, 13])
        self.assertTrue(self.result["trial_buffers"]["verified"])
        self.assertEqual(self.c.history, right)
        self.publish.assert_not_awaited()

    async def test_rebind_during_recovery_never_releases(self):
        await self.establish()
        with self.assertRaises((ValueError, tx.Uncertain)):
            await self.undo(rebind=True)
        self.assertFalse(self.c.gate.open)
        self.publish.assert_not_awaited()
        self.assertEqual(self.worker.runner.ids.tolist(), [42, 42, 42])

    async def test_two_windows_use_fresh_bytes_and_no_saved_storage(self):
        await self.establish()
        for value in (100, 120):
            state = {}
            self.worker.runner.ids[:] = value
            await trial_state.reopen(self.c, state)
            allocation = ref(self.worker.trial_buffers.rows[0].saved)
            self.worker.runner.ids[:] = 91
            await trial_state.reset(self.c, "light_active")
            self.assertEqual(self.worker.runner.ids.tolist(), [value]*3)
            self.worker.runner.ids[:] = 99
            await trial_state.reset(self.c, "baseline_final", finish=True)
            self.assertEqual(self.worker.runner.ids.tolist(), [value]*3)
            self.assertIsNone(self.worker.trial_buffers)
            # The test fixture's RPC only stores arguments. No copy is retained.
            gc.collect()
            self.assertIsNone(allocation())
            self.assertTrue(trial_state.attestation(state)["checkpoint_id"])
        prior = ref(self.worker.runner.ids)
        self.worker.runner.ids = self.worker.runner.ids.copy()
        gc.collect()
        self.assertIsNone(prior())
        with self.assertRaises(tx.Uncertain):
            await trial_state.reopen(self.c, {})

    async def test_array_tensor_and_zero_width_tensor_keep_identity_and_version(self):
        import torch
        worker = storage.make_worker(("array", "ids_np"), ("zero", "tail"))
        self.worker = worker
        owner = worker.runner
        tensor = owner.ids_cpu = torch.arange(3, dtype=torch.int32)
        array = owner.ids_np = tensor.numpy()
        empty = owner.tail = torch.empty(2, 0, dtype=torch.int32)
        versions = tensor._version, empty._version
        await trial_state.begin(self.c, self.spec, self.out)
        worker.active = NS(digest="child")
        await trial_state.reset(self.c, "candidate_final", finish=True)
        self.c.history = [("first", self.spec)]
        self.c.receipts = {"first": (None, 200, dict(self.out,code="COMMITTED"))}
        owner.ids_np[:] = [3, 4, 5]
        self.assertEqual(worker.active._scratch.inspect(worker), trial_state.resident(self.c))
        await trial_state.reopen(self.c, {})
        with torch.inference_mode():
            owner.ids_cpu.zero_()
            owner.tail.zero_()
        await trial_state.reset(self.c, "rollback_final", finish=True)
        self.assertIs(owner.ids_cpu, tensor)
        self.assertIs(owner.ids_np, array)
        self.assertIs(owner.tail, empty)
        self.assertEqual(versions, (tensor._version, empty._version))
        self.assertEqual(owner.ids_np.tolist(), [3, 4, 5])

    async def test_guard_anchors_release_to_all_checkpoint_events(self):
        await self.establish()
        self.assertIn("checkpoint_id", trial_state.attestation(self.out))
        self.assertEqual({}, trial_state.attestation({}))
        for field, value in (("seq", 7), ("pid", -1), ("fields", []), ("resident", "wrong"),
                             ("token", "other"), ("released", False)):
            different = deepcopy(self.out)
            different["trial_buffers"]["events"][-1][field] = value
            with self.subTest(field=field), self.assertRaises(tx.Uncertain):
                trial_state.attestation(different)

    async def test_dry_run_detects_rebind_without_capture(self):
        await self.establish()
        self.c.gate.open = True
        self.c.quarantined = None
        self.c.light_archive = NS(read=lambda _: {"facts": []})
        owner = self.worker

        async def inventory(c):
            return {"worker": [dict(rss_limit_kb=0, checkpoint_binding=owner.active._scratch.inspect(owner))]}

        status = dict(mode="LIGHT", publication_id="first", participants=[], depth=1)
        with patch.object(rollback, "status", return_value=status), \
                patch.object(rollback_io.tools, "inventory", inventory), patch.object(tx, "_healthy"), \
                patch.object(rollback_io.archive, "physical", return_value=[]):
            before = self.rpc.await_count
            self.assertTrue((await rollback.preflight(self.c))["available"])
            owner.runner.ids = owner.runner.ids.copy()
            blocked = await rollback.preflight(self.c)
            self.assertFalse(blocked["available"])
            self.assertIn("CHECKPOINT_BINDING_CHANGED", blocked["blockers"])
            self.assertTrue(self.c.gate.open)
            self.assertEqual(self.rpc.await_count, before)
            self.assertIsNone(owner.trial_buffers)

    async def test_controller_requires_a_matching_restore_acknowledgement(self):
        await self.establish()
        engine = dict(self.out, request_id="first", epoch=1, release_pending=True,
                      verification={"proof_id": "vote"})
        reply = dict(code="RELEASED", gate_open=True, tx_id="first", revision=1,
                     proof_id="vote", release_pending=False, admission_closed_ns=15, executor_fence_s=0.01)
        controller = Mock(request=AsyncMock(return_value=reply))
        controller.records.get.return_value = dict(fingerprint="first", result=dict(
            code="COMMITTED", evidence=deepcopy(engine)))
        with self.assertRaisesRegex(RuntimeError, "unconfirmed release"):
            await control.release(controller, None, {}, engine)
        self.assertTrue(engine["release_pending"])
        controller.records.save.assert_not_called()
        reply.update(trial_state.attestation(engine))
        await control.release(controller, None, {}, engine)
        self.assertFalse(engine["release_pending"])
        controller.records.save.assert_called_once()

    async def test_new_checkpoint_cannot_authorize_another_worker(self):
        await self.establish()
        self.worker.active = NS(digest="other", _scratch=self.worker.active._scratch)
        with self.assertRaises(tx.Uncertain):
            await trial_state.reopen(self.c, {})
        self.assertIsNone(self.worker.trial_buffers)
        self.assertEqual(self.worker.runner.ids.tolist(), [7, 11, 13])

    async def test_commit_binds_guard_only_after_worker_decision(self):
        c = self.c
        c.managed, c.group, c.epoch, c.journal = True, None, 0, Mock()
        c.quarantined = None
        c.client = NS(vllm_config=self.worker.runner.vllm_config)
        c._candidate = NS(command="commit")
        self.spec["variant"] = "child"
        self.out.update(request_id="first", timings={}, _start=time.perf_counter())

        async def vote(*args, **kwargs):
            self.assertIsNotNone(self.worker.trial_buffers)
            self.assertFalse(c.gate.open)
            self.worker.runner.ids[:] = -3
            self.worker.active = NS(digest="child")

        async def publish(*args):
            self.assertTrue(trial_state.attestation(self.out)["checkpoint_id"])
            self.assertIsNone(self.worker.trial_buffers)
            self.assertEqual(self.worker.runner.ids.tolist(), [0, 1, 2])
            self.assertFalse(c.gate.open)
            self.out["verification"] = dict(proof_id="commit", plan={"undo": False})
            c.epoch += 1

        with patch.object(tx, "_drain", AsyncMock()), patch.object(tx, "_transition", vote), \
                patch.object(tx, "_publish", publish), patch.object(tx.progress, "mark"):
            await tx._change(c, self.spec, False, None, self.out)
        pending = c._waiting_release
        self.addCleanup(pending.timer.cancel)
        self.assertFalse(c.gate.open)
        self.assertTrue(self.out["release_pending"])
        self.assertEqual(pending.guard(), dict(tx_id="first", revision=1, proof_id="commit",
                                               **trial_state.attestation(self.out)))
        self.assertEqual(self.worker.active._scratch.inspect(self.worker), self.out["trial_buffers"]["resident"])

    def test_disallowed_effects_do_not_enter_staging(self):
        plan = dict(instance="v", base_revision=0, verification={"mode": "LIGHT"},
                    spec=self.spec, modify=["worker:0"], runtime=self.out["plan"])
        state = dict(instance="v", revision=0, topology={"tp": 1})
        control._supported(plan, state)
        for tp, levels, actions, running in (
                (2, ["L0"], ["check_trial_state"], False),
                (1, ["L0", "L2"], ["checkpoint_cpu_mirrors"], False),
                (1, ["L0"], ["unsupported_trial_state"], False),
                (1, ["L0"], ["check_trial_state"], True)):
            with self.subTest(tp=tp, levels=levels, actions=actions, running=running):
                with self.assertRaises(Invalid) as err:
                    control._supported(dict(plan, runtime=dict(levels=levels, actions=actions)),
                                       dict(state, topology={"tp": tp}, publications=running))
                self.assertEqual(err.exception.code, "UNSUPPORTED_STATE")

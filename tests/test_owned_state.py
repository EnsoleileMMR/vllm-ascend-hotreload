"""Constructor scratch changes through the signed resolver and Worker, using CPU tensors."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

from tests import test_joint_revision as fixture
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed.owned_state import retired, verified
from vllm_ascend_hotreload.managed.restart import NeedsRebuild

torch = fixture.tensor_backend
BASE = """import torch

class Layer:
    def __init__(self):
        self.calls = getattr(self, "calls", 0) + 1
        self.capacity = 4
        self.device = "cpu"
        self.weight = torch.nn.Parameter(torch.ones(self.capacity))

    def forward(self, x):
        return x * self.capacity
"""
SCRATCH = BASE.replace(
    "\n\n    def forward",
    "\n        self.scratch = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)"
    "\n\n    def forward",
).replace("return x * self.capacity", "self.scratch.fill_(x)\n        return self.scratch.sum().item()")
LARGER = SCRATCH.replace("self.capacity,),", "self.capacity, 2),")


@unittest.skipUnless(torch, "CPU torch unavailable")
class ManagedWorkspace(unittest.IsolatedAsyncioTestCase):
    async def test_trial_recording_publication_and_verified_retirement(self):
        from tests import test_layer_flow as flow
        from vllm_ascend_hotreload.managed import restart_reference
        harness = flow.CommandFlow()
        harness.addCleanup = self.addCleanup
        base = BASE.replace("self.weight = torch.nn.Parameter(torch.ones(self.capacity))", "self.extra = 0")
        base = base.replace("x * self.capacity", "x[0] + 1")
        candidate = base.replace("self.extra = 0", "self.extra = 0\n        self.tmp = torch.zeros(4, device='cpu')")
        candidate = candidate.replace("return x[0] + 1", "self.tmp.fill_(x[0])\n        return self.tmp[0].item() + 1")
        with patch.object(flow.layer, "layer", return_value=(base, {})):
            harness.setUp()
        app = harness.model.app
        # The layer fixture uses an NPU stand-in while loading the baseline.
        # Both the module and Worker subsequently use actual CPU torch.
        app.module.torch = torch
        (app.repo / fixture.PATH).write_bytes(candidate.encode())
        trial = await harness.hr("try", "--benchmark", "0", expected="TRIAL_RESTORED")
        self.assertFalse(hasattr(app.layer, "tmp"))
        record = harness.service.records.get(trial["trial_id"])["result"]
        evidence, plan = record["evidence"], record["plan"]
        self.assertTrue(restart_reference.verified(evidence, plan, "trial"))
        receipt = evidence["restoration"]["workers"][0].pop("retired_workspace")
        self.assertEqual(receipt["retained_tensors"], 0)
        self.assertFalse(restart_reference.verified(evidence, plan, "trial"))
        await harness.hr("reload", "--trial", trial["trial_id"], expected="COMMITTED")
        self.assertEqual(tuple(app.layer.tmp.shape), (4,))
        await harness.hr("rollback", expected="ROLLED_BACK")
        self.assertFalse(hasattr(app.layer, "tmp"))
        self.assertEqual(harness.model.participant.graphs.rebuilds, 4)


@unittest.skipUnless(torch, "CPU torch unavailable")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.h = fixture.Revision()
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        npu = patch.object(torch, "npu", sys.modules["torch"].npu, create=True)
        npu.start()
        self.addCleanup(npu.stop)
        sys.modules["torch"] = torch

    def test_add_undo_reinstall_and_retire(self):
        self.h.install(BASE)
        layer = self.h.layer
        weight = layer.weight
        rev = self.h.build(SCRATCH)
        self.assertFalse(hasattr(layer, "scratch"))
        rev.install()
        buf = ref(layer.scratch)
        self.assertEqual(self.h.alias(3), 12)
        self.assertEqual(layer.calls, 1)
        self.assertIs(layer.weight, weight)
        rev.seal()
        rows = rev.joint.stats()["workspaces"]
        self.assertEqual(rows[0]["candidate_bytes"], 16)
        state = self.h.source["owned_state"]
        self.assertTrue(verified(state, rows))
        self.assertFalse(verified(state, []))
        self.assertFalse(verified(state, [{**rows[0], "candidate_bytes": 17}]))
        self.assertFalse(verified(state, [{**rows[0], "owner": "model.other"}]))
        rev.restore()
        self.assertFalse(hasattr(layer, "scratch"))
        self.assertEqual(self.h.alias(3), 12)
        rev.install()  # An undo on another rank may have failed.
        self.assertIs(buf(), layer.scratch)
        rev.restore()
        receipt = rev.joint.retire_workspace()
        self.assertTrue(retired(state, rows, receipt))
        self.assertFalse(retired(state, rows, {**receipt, "bindings": 0}))
        self.assertEqual(receipt["retained_tensor_bytes"], 0)
        self.assertIsNone(buf())

    def test_inherited_width_is_read_without_running_a_getter(self):
        def model(source):
            return source.replace("class Layer:", """class Width:
    @property
    def width(self):
        return self.groups * self.capacity

class Layer(Width):""").replace("self.capacity = 4", "self.capacity = 4\n        self.groups = 2")
        self.h.install(model(BASE))
        layer = self.h.layer
        for value in ("self.width", "self.groups * self.capacity"):
            rev = self.h.build(model(SCRATCH).replace("(self.capacity,)", f"({value},)"))
            rev.install()
            self.assertEqual(layer.scratch.shape, (8,))
            self.assertEqual(self.h.alias(3), 24)
            rev.seal()
            rev.restore()
        base = type(layer).__bases__[0]
        with patch.object(base, "width", property(lambda self: self.fail_if_run())):
            with self.assertRaisesRegex(ValueError, "unverified scratch dimension"):
                self.h.build(model(SCRATCH).replace("(self.capacity,)", "(self.width,)"))
        self.assertFalse(hasattr(layer, "scratch"))

    def test_replace_across_two_owners_and_restore_under_graph_scope(self):
        self.h.install(SCRATCH)
        layers = [self.h.layer, self.h.module.Layer()]
        self.h.sites = {f"model.layers.{i}.forward": Target(obj, "forward", True)
                        for i, obj in enumerate(layers)}
        old = [layer.scratch.fill_(i + 1) for i, layer in enumerate(layers)]
        rev = self.h.build(LARGER, capture=True)
        self.assertTrue(all(layer.scratch is original for layer, original in zip(layers, old)))
        rev.install()
        self.h.capture = True
        self.assertEqual([layer.forward(3) for layer in layers], [24, 24])
        self.h.capture = False
        self.assertIsNot(layers[0].scratch, layers[1].scratch)
        rev.seal()
        self.assertEqual(len(rev.joint.stats()["workspaces"]), 2)
        rev.restore()
        for i, layer in enumerate(layers):
            self.assertIs(layer.scratch, old[i])
            self.assertEqual(layer.scratch.sum().item(), 4 * (i + 1))
        self.assertEqual(rev.joint.retire_workspace()["candidate_bytes"], 64)

    def test_delete_preserves_the_original(self):
        self.h.install(SCRATCH)
        old = self.h.layer.scratch.fill_(5)
        rev = self.h.build(BASE)
        rev.install()
        self.assertFalse(hasattr(self.h.layer, "scratch"))
        self.assertEqual(self.h.alias(3), 12)
        rev.seal()
        self.assertEqual(rev.joint.stats()["workspaces"][0]["operation"], "delete")
        rev.restore()
        self.assertIs(self.h.layer.scratch, old)
        self.assertEqual(old.sum().item(), 20)
        self.assertEqual(rev.joint.retire_workspace()["candidate_bytes"], 0)

    def test_weight_metadata_only(self):
        def module(source):
            return source.replace("class Layer:", "class Layer(torch.nn.Module):").replace(
                "self.calls =", "super().__init__()\n        self.calls =")
        self.h.install(module(BASE))
        candidate = module(SCRATCH.replace("torch.empty((self.capacity,), dtype=torch.float32, device=self.device)",
                                           "torch.zeros_like(self.weight)"))
        rev = self.h.build(candidate)
        rev.install()
        self.assertEqual(self.h.layer.scratch.sum().item(), 0)
        self.assertEqual(self.h.alias(3), 12)
        self.assertTrue(torch.equal(self.h.layer.weight, torch.ones(4)))
        rev.restore()
        self.assertEqual(list(self.h.layer.state_dict()), ["weight"])

    def test_private_double_buffer_and_partial_prepare_failure(self):
        self.h.install(BASE)
        candidate = SCRATCH.replace("self.capacity,),", "self.capacity + 1,),").replace(
            "\n\n    def forward", "\n        self.send = torch.empty_like(self.scratch)\n\n    def forward"
        ).replace("return self.scratch.sum().item()", "self.send.copy_(self.scratch)\n        return self.send.sum().item()")
        empty = torch.empty
        staged = []

        def create(*args, **kwargs):
            if staged:
                raise RuntimeError("allocation failed")
            fresh = empty(*args, **kwargs)
            staged.append(ref(fresh))
            return fresh

        with patch.object(torch, "empty", side_effect=create), self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self.h.build(candidate)
        self.assertIsNone(staged[0]())
        self.assertFalse(hasattr(self.h.layer, "scratch"))
        self.assertFalse(hasattr(self.h.layer, "send"))
        rev = self.h.build(candidate)
        rev.install()
        self.assertEqual(self.h.alias(3), 15)
        self.assertNotEqual(self.h.layer.send.data_ptr(), self.h.layer.scratch.data_ptr())
        rev.restore()
        self.assertFalse(hasattr(self.h.layer, "scratch"))
        self.assertFalse(hasattr(self.h.layer, "send"))

    def test_new_scratch_and_kernel_in_one_revision(self):
        self.h.install("import triton\n" + BASE)
        candidate = "import triton\n" + SCRATCH.replace(
            "class Layer:", "@triton.jit\ndef scale(x):\n    x[0] += 1\n\nclass Layer:"
        ).replace("return self.scratch.sum()", "scale[(1,)](self.scratch)\n        return self.scratch.sum()")
        rev = self.h.build(candidate)
        rev.install()
        self.assertEqual(self.h.alias(3), 13)
        rev.seal()
        self.assertEqual(rev.joint.stats()["launches"], {fixture.NAME + ".scale": 1})
        rev.restore()
        self.assertEqual(self.h.alias(3), 12)
        self.assertFalse(hasattr(self.h.layer, "scratch"))
        self.assertFalse(hasattr(self.h.module, "scale"))

    def test_registered_and_aliased_state_rejected(self):
        self.h.install(SCRATCH)
        layer = self.h.layer
        old = layer.scratch
        layer._buffers = {"scratch": old}
        with self.assertRaisesRegex(ValueError, "registered"):
            self.h.build(LARGER)
        del layer._buffers
        layer.registry = [old]
        with self.assertRaisesRegex(ValueError, "still bound"):
            self.h.build(LARGER)
        self.assertIs(layer.scratch, old)
        del layer.registry
        layer.duplicate = old.view(-1)
        with self.assertRaisesRegex(ValueError, "shares storage"):
            self.h.build(LARGER)

    def test_native_workspace_lanes_are_not_layer_private(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Resource:
            scratch: object

        self.h.install(SCRATCH)
        old = self.h.layer.scratch
        manager = SimpleNamespace(_persistent_resources=[{}, {1: Resource(old.detach())}],
                                  _current_workspaces=[None, None])
        with patch.dict(sys.modules, {"vllm.v1.worker.workspace": SimpleNamespace(_manager=manager)}):
            with self.assertRaisesRegex(ValueError, "WorkspaceManager"):
                self.h.build(LARGER)
            manager._persistent_resources[1].clear()
            manager._current_workspaces[0] = old.view(-1)
            with self.assertRaisesRegex(ValueError, "WorkspaceManager"):
                self.h.build(LARGER)
            manager._current_workspaces[0] = torch.empty_like(old)
            self.h.build(LARGER)
        self.assertIs(self.h.layer.scratch, old)

    def test_existing_request_state_is_not_scratch(self):
        self.h.install(SCRATCH.replace(".fill_", ".add_"))
        with self.assertRaises(NeedsRebuild):
            self.h.plan(LARGER)

    def test_distinct_tensor_wrappers_cannot_hide_shared_layer_storage(self):
        self.h.install(SCRATCH)
        other = self.h.module.Layer()
        other.scratch = self.h.layer.scratch.detach()
        self.h.sites["model.other.forward"] = Target(other, "forward", True)
        with self.assertRaisesRegex(ValueError, "shared workspace storage"):
            self.h.build(LARGER)

    def test_writer_only_change_isolated_from_original(self):
        self.h.install(SCRATCH)
        old = self.h.layer.scratch.fill_(8)
        rev = self.h.build(SCRATCH.replace("self.scratch.fill_(x)", "self.scratch[:] = x + 1"))
        rev.install()
        self.assertIsNot(self.h.layer.scratch, old)
        self.assertEqual(self.h.alias(3), 16)
        self.assertEqual(old.sum().item(), 32)
        rev.restore()
        self.assertIs(self.h.layer.scratch, old)
        self.assertEqual(old.sum().item(), 32)
        with self.assertRaises(NeedsRebuild):
            self.h.plan(SCRATCH.replace(".fill_", ".add_"))

    def test_external_alias_must_be_removed_before_undo(self):
        self.h.install(BASE)
        rev = self.h.build(SCRATCH)
        rev.install()
        self.h.alias(2)
        rev.seal()
        layer = self.h.layer
        layer.registry = [layer.scratch]
        with self.assertRaisesRegex(RuntimeError, "external binding"):
            rev.restore()
        self.assertTrue(rev.installed)
        del layer.registry
        layer.view = layer.scratch.view(-1)
        with self.assertRaisesRegex(ValueError, "shares storage"):
            rev.restore()
        del layer.view
        retained = layer.scratch
        rows = rev.joint.stats()["workspaces"]
        rev.restore()
        receipt = rev.joint.retire_workspace()
        self.assertTrue(retired(self.h.source["owned_state"], rows, receipt))
        self.assertEqual(receipt["retained_tensors"], 1)
        self.assertEqual(receipt["retained_tensor_bytes"], retained.nbytes)
        self.assertFalse(hasattr(layer, "scratch"))

    def test_binding_or_layout_drift_never_reaches_install(self):
        self.h.install(BASE)
        rev = self.h.build(SCRATCH)
        self.h.layer.capacity = 5
        with self.assertRaisesRegex(RuntimeError, "changed before install"):
            rev.install()
        self.assertFalse(hasattr(self.h.layer, "scratch"))
        self.h.layer.capacity = 4
        rev.install()
        self.h.layer.scratch.resize_(5)
        self.assertFalse(rev.joint.owned())

    def test_failed_queue_fence_keeps_sealed_workspace_alive(self):
        self.h.install(BASE)
        rev = self.h.build(SCRATCH)
        rev.install()
        self.h.alias(2)
        rev.seal()
        candidate = ref(self.h.layer.scratch)
        rev.joint.workspaces.device = True
        with (patch.object(torch.npu, "synchronize", side_effect=RuntimeError("queue busy"), create=True),
              self.assertRaisesRegex(RuntimeError, "queue busy")):
            rev.restore()
        self.assertIs(self.h.layer.scratch, candidate())
        self.assertTrue(rev.installed)
        with patch.object(torch.npu, "synchronize", create=True) as sync:
            rev.restore()
            sync.assert_called_once()
        rev.joint.retire_workspace()
        self.assertIsNone(candidate())

    def test_worker_retirement_is_after_undo_or_abort(self):
        from vllm_ascend_hotreload.live.worker import Participant
        self.h.install(BASE)
        for action in ("commit", "abort"):
            with self.subTest(action=action):
                rev = self.h.build(SCRATCH)
                rev.install()
                self.h.alias(2)
                rev.seal()
                candidate = ref(self.h.layer.scratch)
                undo = action == "commit"
                if undo:
                    rev.restore()
                worker = Participant.__new__(Participant)
                worker.tx, worker.stage, worker.epoch = "tx", "built", 0
                worker.before = rev if undo else None
                worker.pending = worker.active = None if undo else rev
                worker.plan = SimpleNamespace(recapture=False)
                worker.layers, worker.service_probe = [], None
                worker.old_capture_hits, worker.old_recordings = 0, None
                worker.status = dict
                result = worker.transition(action, {"tx": "tx", "verified_trial": True})
                self.assertEqual(result["retired_workspace"]["retained_tensor_bytes"], 0)
                self.assertIsNone(candidate())
                self.assertFalse(hasattr(self.h.layer, "scratch"))

    def test_hbm_admission_uses_measured_headroom(self):
        import os

        from vllm_ascend_hotreload.live.owned_state import _reserve
        npu = SimpleNamespace(mem_get_info=lambda: (4096, 8192))
        with patch.dict(os.environ, RSI_LIVE_MIN_FREE_MIB="0"):
            _reserve(SimpleNamespace(npu=npu), "npu", 1024)
            with self.assertRaisesRegex(ValueError, "HBM"):
                _reserve(SimpleNamespace(npu=npu), "npu", 4097)
            with self.assertRaisesRegex(ValueError, "HBM"):
                _reserve(SimpleNamespace(npu=SimpleNamespace()), "npu", 1)

    def test_unrelated_initialization_and_state_writes_stay_blocked(self):
        self.h.install(BASE)
        for candidate in (
                SCRATCH.replace("self.capacity = 4", "self.capacity = 8"),
                SCRATCH.replace("self.scratch.fill_(x)", "self.calls += 1\n        self.scratch.fill_(x)"),
                SCRATCH.replace("self.scratch.fill_(x)", "self.scratch.resize_(x)"),
                SCRATCH.replace("torch.empty(", "unknown("),
                SCRATCH.replace("self.scratch.sum().item()", "self.scratch"),
        ):
            with self.subTest(candidate=candidate), self.assertRaises(NeedsRebuild):
                self.h.plan(candidate)
        self.assertFalse(hasattr(self.h.layer, "scratch"))

    def test_budget_checked_before_allocating(self):
        self.h.install(BASE)
        candidate = SCRATCH.replace("self.capacity,),", "2_000_000_000,),")
        with (patch.object(torch, "empty", side_effect=AssertionError("unexpected allocation")),
              self.assertRaisesRegex(ValueError, "budget")):
            self.h.build(candidate)
        self.assertFalse(hasattr(self.h.layer, "scratch"))

"""QSA-style direct fallback and opaque dispatch to one existing Python callback."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from tests import test_layer_replacement as layers
from vllm_ascend_hotreload.live import discovery
from vllm_ascend_hotreload.managed import changes, definition_plan, restart

BASE = """import torch
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

class Layer:
    def forward(self, x):
        if current_platform.opaque_attention_op():
            return torch.ops.vllm.compute(x)
        else:
            return run(x)

def run(x):
    return x[0] + 1

def fake(x):
    return x

direct_register_custom_op(op_name="compute", op_func=run, fake_impl=fake, dispatch_key="PrivateUse1")
"""
EXTRA = "\ndef candidate(x):\n    return x[0] + 5\n"
TARGET = BASE.replace("return x[0] + 1", "return candidate(x)") + EXTRA


class Schema(str):
    arguments = (SimpleNamespace(name="x", alias_info=None),)


SCHEMA = Schema("vllm::compute(Tensor x) -> Tensor")
BUFFERS = """import torch
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

class Layer:
    def forward(self, x):
        if not x:
            return 0
        x = torch.tensor(x)
        output = torch.empty_like(x)
        gate = torch.empty_like(x)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.rsi_test_mixed_(x, output, gate)
        else:
            run(x, output, gate)
        return (output[0] + gate[0]).item()

def run(x, output, gate):
    output.copy_(x)
    gate.fill_(1)

def fake(x, output, gate):
    return None

direct_register_custom_op(op_name="rsi_test_mixed_", op_func=run, fake_impl=fake, mutates_args=["output", "gate"])
"""


class MixedDispatch(unittest.TestCase):
    def start(self, source=BASE, library=None):
        self.opaque = False
        self.saved = []
        self.schema = SCHEMA
        self.available = True
        utils, platforms = ModuleType("vllm.utils.torch_utils"), ModuleType("vllm.platforms")
        platforms.current_platform = SimpleNamespace(opaque_attention_op=lambda: self.opaque)

        def register(*, op_name, op_func, fake_impl, dispatch_key="PrivateUse1", mutates_args=None):
            self.saved.append((op_func, fake_impl))
            backend = sys.modules["torch"]
            backend.Tensor = getattr(layers.fixture.tensor_backend, "Tensor", type("Tensor", (), {}))
            backend.npu.is_initialized = lambda: False
            if library is not None:
                real = layers.fixture.tensor_backend
                self.assertEqual(mutates_args, ["output", "gate"])
                library.define(op_name + "(Tensor x, Tensor(a!) output, Tensor(b!) gate) -> ()")
                library.impl(op_name, op_func, "CPU")
                library.impl(op_name, op_func, dispatch_key)
                self.enterContext(patch.object(real, "npu", backend.npu, create=True))
                sys.modules["torch"] = sys.modules[op_func.__module__].torch = real
                return
            backend.ops = SimpleNamespace(vllm=SimpleNamespace(**{op_name: op_func}))
            backend._C = SimpleNamespace(
                _dispatch_has_kernel_for_dispatch_key=lambda name, key: (
                    self.available and name == "vllm::" + op_name and key == dispatch_key),
                _dispatch_find_schema_or_throw=lambda *_: SimpleNamespace(schema=lambda: self.schema))

        utils.direct_register_custom_op = register
        binding = patch.dict(sys.modules, {utils.__name__: utils, platforms.__name__: platforms})
        binding.start()
        self.addCleanup(binding.stop)
        self.h = layers.LayerReplacement()
        self.h.addCleanup = self.addCleanup
        self.h.start((source, {}), capture=True)
        self.runner = self.h.participant.runner
        self.app = self.h.app

    def identity(self, before=BASE, after=TARGET):
        snap = restart.Snapshot("a" * 40, (restart.File(layers.fixture.PATH, before.encode(), after.encode()),))
        edits, _ = changes.analyze_group(snap)
        (edit, item), = edits
        return {**edit.identity(), "file_hash": item["base"], "dependencies": item["dependencies"]}

    def outputs(self):
        result = []
        for self.opaque in (False, True):
            result.append(self.app.alias([3]))
        return result

    def test_both_paths_keep_the_callback_fake_and_registration(self):
        self.start()
        self.assertEqual(self.outputs(), [4, 4])
        identity = self.identity()
        found, row = discovery.discover_definition(self.runner, identity, graphs=True)
        self.assertEqual(len(found), 1, row)
        self.assertEqual(row["process"]["dependencies"]["graph"], ["Layer.forward", "run"])
        self.assertEqual(row["process"]["dispatcher"], SCHEMA)
        host = discovery.process("engine", identity, [])
        host["pid"] += 1
        self.assertFalse(definition_plan._foreign_dependency([host, row["process"]], "worker"))
        proposal = self.h.resolve((TARGET, {}))
        published = self.h.publish(proposal, expected=5)
        self.assertEqual(self.outputs(), [8, 8])
        self.assertEqual(self.saved, [(self.app.module.run, self.app.module.fake)])
        self.h.undo(published)
        self.assertEqual(self.outputs(), [4, 4])
        self.assertEqual(self.saved, [(self.app.module.run, self.app.module.fake)])
        self.assertFalse(hasattr(self.app.module, "candidate"))

    def test_local_call_switch_does_not_replace_the_registered_implementation(self):
        self.start()
        candidate = BASE.replace("return torch.ops.vllm.compute(x)", "return candidate(x)")
        candidate = candidate.replace("return run(x)", "return candidate(x)") + EXTRA
        proposal = self.h.resolve((candidate, {}))
        self.assertEqual(proposal["spec"]["targets"], ["model.forward"])
        published = self.h.publish(proposal, expected=5)
        self.assertEqual(self.outputs(), [8, 8])
        self.assertEqual(self.saved[0][0]([3]), 4)
        self.h.undo(published)
        self.assertEqual(self.outputs(), [4, 4])

    @unittest.skipUnless(hasattr(getattr(layers.fixture.tensor_backend, "library", None), "_scoped_library"),
                         "requires a scoped PyTorch CPU operator library")
    def test_caller_owned_output_and_gate_with_real_torch_dispatch(self):
        torch = layers.fixture.tensor_backend
        lib = self.enterContext(torch.library._scoped_library("vllm", "FRAGMENT"))
        self.start(BUFFERS, library=lib)
        self.assertEqual(self.outputs(), [4, 4])
        code = BUFFERS.replace("gate.fill_(1)", "candidate(gate)") + "\ndef candidate(gate):\n    gate.fill_(5)\n"
        identity = self.identity(BUFFERS, code)
        found, row = discovery.discover_definition(self.runner, identity, graphs=True)
        self.assertTrue(found, row)
        self.assertIn("Tensor(a!) output, Tensor(b!) gate", row["process"]["dispatcher"])
        # Capture through the actual dispatcher, then exercise both routes.
        published = self.h.publish(self.h.resolve((code, {})), expected=5)
        self.assertEqual(self.outputs(), [8, 8])
        self.h.undo(published)
        self.assertEqual(self.outputs(), [4, 4])
        self.assertEqual(self.saved, [(self.app.module.run, self.app.module.fake)])

    def test_registration_without_a_live_paired_caller_is_insufficient(self):
        self.start()
        identity = self.identity()

        def refused(**options):
            found, row = discovery.discover_definition(self.runner, identity, graphs=True, **options)
            self.assertFalse(found, row)
            self.assertIn("DISPATCHER_DEPENDENCY", [r["reason"] for r in row["diagnostics"]])

        refused(compiled=True)
        refused(index=discovery.Inventory([], layers.fixture.NAME))
        self.available = False
        refused()
        self.available = True
        self.schema = Schema("vllm::other(Tensor x) -> Tensor")
        refused()
        self.schema = Schema("vllm::compute(Tensor y) -> Tensor")
        self.schema.arguments = (SimpleNamespace(name="y", alias_info=None),)
        refused()
        self.schema = Schema("vllm::compute(Tensor(a!) x) -> Tensor")
        self.schema.arguments = (SimpleNamespace(name="x", alias_info=SimpleNamespace(is_write=True)),)
        refused()
        self.schema = SCHEMA
        with patch.object(self.app.module.Layer, "forward", lambda _self, x: x):
            refused()
        with patch.object(self.app.module, "torch", SimpleNamespace()):
            refused()

    def test_another_call_or_different_arguments_are_not_an_exclusive_pair(self):
        for source in (
            BASE + "\ndef other(x):\n    return run(x)\n",
            BASE.replace("torch.ops.vllm.compute(x)", "torch.ops.vllm.compute(x, 1)"),
            BASE.replace("torch.ops.vllm.compute(x)", "torch.ops.vllm.other(x)"),
        ):
            with self.subTest(source=source):
                self.start(source)
                target = source.replace("return x[0] + 1", "return candidate(x)") + EXTRA
                identity = self.identity(source, target)
                found, row = discovery.discover_definition(self.runner, identity, graphs=True)
                self.assertFalse(found, row)
                self.assertIn("DISPATCHER_DEPENDENCY", [r["reason"] for r in row["diagnostics"]])
                self.doCleanups()

    def test_schema_registration_and_abi_edits_are_not_applied(self):
        for target in (
            TARGET.replace("def run(x)", "def run(x, extra=1)"),
            TARGET.replace("op_func=run", "op_func=candidate"),
            TARGET.replace("op_name=\"compute\"", "op_name=\"compute_v2\""),
            TARGET.replace("fake_impl=fake", "fake_impl=candidate"),
        ):
            with self.subTest(target=target), self.assertRaises(restart.NeedsRebuild):
                self.identity(after=target)

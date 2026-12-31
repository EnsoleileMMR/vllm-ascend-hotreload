"""Register two names for each model block but retain one live method per instance."""

import asyncio
import importlib.util
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from tests.test_joint_revision import Kernel, tensor_backend
from tests.test_restart_equivalence import NAME, PATH, snapshot
from vllm_ascend_hotreload.live import discovery, packages
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.managed import definition_plan, source


class Backend:
    def __init__(self):
        self._forward_method = self.dispatch()

    def dispatch(self):
        return self.forward_oot

    def forward(self, x):
        return self._forward_method(x)


BEFORE = """\
from vllm.model_executor.custom_op import Backend

class Activation(Backend):
    def forward_oot(self, x):
        return x[0] * 2
"""
AFTER = "from vllm.triton_utils import triton, tl\n" + BEFORE.replace("        return x[0] * 2", """\
        result = [0]
        tile[(1,)](x, result, BLOCK=2)
        return result[0]

@triton.jit
def tile(x, result, BLOCK: tl.constexpr):
    result[0] = x[0] * BLOCK""")


class SharedReceivers(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        file = root / PATH
        file.parent.mkdir()
        file.write_bytes(BEFORE.encode())
        self.capturing = False
        npu = SimpleNamespace(is_current_stream_capturing=lambda: self.capturing)
        triton = ModuleType("triton")
        triton.jit = Kernel
        language = ModuleType("triton.language")
        language.constexpr = int
        provider = ModuleType("vllm.triton_utils")
        provider.triton, provider.tl = triton, language
        dispatch = ModuleType("vllm.model_executor.custom_op")
        dispatch.Backend = Backend
        modules = patch.dict(sys.modules, {m.__name__: m for m in (dispatch, triton, language, provider)},
                             torch=SimpleNamespace(npu=npu))
        modules.start()
        self.addCleanup(modules.stop)
        spec = importlib.util.spec_from_file_location(NAME, file)
        self.module = sys.modules[NAME] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.owners = [self.module.Activation() for _ in range(40)]
        self.labels = [(f"layers.{i}.{p}.act_fn", obj) for i, obj in enumerate(self.owners)
                       for p in ("shared", "experts.mirror")]
        runner = SimpleNamespace(get_model=lambda: SimpleNamespace(named_modules=lambda remove_duplicate: self.labels))
        self.runner = runner
        self.participant = SimpleNamespace(runner=runner, worker=None, compiled=False, graphs=SimpleNamespace(plan=True))
        workspace = SimpleNamespace(root=root, base="a" * 40, publish=self.publish)
        result = asyncio.run(definition_plan.resolve(workspace, {"auto_resolve": True}, 0, self.lookup,
                                                     frozen=snapshot(BEFORE, AFTER)))
        self.assertEqual(result["code"], "OK")
        spec = result["spec"]
        self.targets = tuple(spec["targets"])
        self.plan = Plan("python", spec["site"], spec["variant"], ("L0", "L1", "L2"), (), True,
                         self.targets, self.targets)

    def publish(self, group, site):
        data = group.payload(site)
        self.grant = SimpleNamespace(payload=data, digest=sha256(data).hexdigest())
        return self.grant.digest

    async def lookup(self, body):
        self.identity = body["identity"]
        _, row = discovery.discover_definition(self.runner, self.identity, graphs=True)
        self.worker = row["process"]
        self.worker["worker_owner"] = "local"
        core = discovery.process("engine", self.identity, [("engine", SimpleNamespace())])
        core["worker_owner"] = "local"
        return source.joined_targets({"matches": [], "processes": [core]},
                                     source.worker_targets([{**row, "rank": 0}]))

    def resolve(self):
        return discovery.resolve_signed(self.grant, self.participant, self.targets)

    def test_one_probe_per_physical_layer_with_real_cached_dispatch(self):
        self.assertEqual(len(self.targets), 40)
        self.assertEqual(self.worker["model_aliases"], 40)
        self.assertEqual(len(self.worker["references"]), 40)
        self.assertEqual(self.worker["dependencies"]["graph"], ["Activation.forward", "Activation.forward_oot"])
        before = [obj._forward_method for obj in self.owners]
        original = before[0].__func__.__code__
        sites = self.resolve()
        with patch.object(packages.approved, "resolve", return_value=self.grant):
            revision = packages.build_family(self.plan, sites)
        self.assertEqual(len(revision.probes), 1)
        revision.install()
        try:
            discovery.check_owners(self.runner, None, revision.members)
            self.capturing = True
            for i, (_, obj) in enumerate(self.labels[1::2]):
                self.assertIs(obj._forward_method, before[i])
                self.assertEqual(obj.forward([i]), 2 * i)
            self.assertEqual(revision.capture_vector, (1,) * 40)
            self.assertEqual(sum(revision.joint.launches.values()), 40)
            self.assertEqual(sum(revision.joint.binaries.values()), 40)
            self.capturing = False
            self.assertEqual(before[0]([9]), 18)
            self.assertEqual(revision.calls, 41)
            revision.seal()
            discovery.check_owners(self.runner, None, revision.members)
        finally:
            revision.restore()
        self.assertIs(before[0].__func__.__code__, original)
        self.assertFalse(hasattr(self.module, "tile"))
        self.assertEqual(before[0]([3]), 6)

    def test_alias_retargeted_between_discovery_prepare_and_activation(self):
        members = [SimpleNamespace(site=k, target=v) for k, v in self.resolve().items()]
        a, b = self.labels[1], self.labels[3]
        # Same canonical labels, same number of aliases, different owners.
        self.labels[1], self.labels[3] = (a[0], b[1]), (b[0], a[1])
        with self.assertRaisesRegex(ValueError, "changed since discovery"):
            self.resolve()
        with self.assertRaisesRegex(ValueError, "aliases changed"):
            discovery.check_owners(self.runner, None, members)

    def test_saved_method_retargeted_to_another_known_owner(self):
        members = [SimpleNamespace(site=k, target=v) for k, v in self.resolve().items()]
        self.owners[0]._forward_method = self.owners[1].forward_oot
        with self.assertRaisesRegex(ValueError, "changed since discovery"):
            self.resolve()
        with self.assertRaisesRegex(ValueError, "cached method binding changed"):
            discovery.check_owners(self.runner, None, members)

    @unittest.skipUnless(tensor_backend, "CPU torch unavailable")
    def test_pytorch_registration_through_a_shared_parent_module(self):
        nn = tensor_backend.nn

        class Layer(self.module.Activation, nn.Module):
            def __init__(self):
                nn.Module.__init__(self)
                super().__init__()

        with patch.dict(sys.modules, torch=tensor_backend):
            block = nn.Module()
            block.activation = Layer()
            model = nn.Module()
            model.expert = block
            model.parallel = nn.ModuleList([block])
            sites, row = discovery.discover_definition(
                SimpleNamespace(get_model=lambda: model), self.identity, graphs=True)
        self.assertEqual(list(sites), ["model.expert.activation.forward_oot"], row)
        target, = sites.values()
        self.assertIs(target.owner, block.activation)
        self.assertEqual(target.model_aliases, ("model.parallel.0.activation",))
        self.assertEqual(target.cached_methods, ("_forward_method",))

    def test_detached_callback_and_duplicate_label_are_not_tied_layers(self):
        self.owners[0]._forward_method = self.module.Activation().forward_oot
        sites, row = discovery.discover_definition(self.runner, self.identity, graphs=True)
        self.assertFalse(sites)
        self.assertEqual(row["diagnostics"][0]["reason"], "UNVERIFIED_RECEIVER")
        self.labels.append((self.labels[0][0], self.owners[1]))
        with self.assertRaisesRegex(ValueError, "duplicate registered model path"):
            self.resolve()


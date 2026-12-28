"""Synthetic whole-revision cases. No vendor kernels, imports or hardware required."""
import asyncio
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_restart_equivalence import git
from vllm_ascend_hotreload.live import joint, packages
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed import definition_plan, restart
from vllm_ascend_hotreload.managed.source import Workspace, lookup_targets

try:
    import torch as tensor_backend
except ImportError:
    tensor_backend = None


class Kernel:
    """Model the dispatch interface, not a device compilation."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, **kwargs)

    def run(self, *args, grid, **kwargs):
        self.fn(*args, **kwargs)
        return SimpleNamespace(hash="simulated-" + self.fn.__name__)


BASE = """import triton

@triton.jit
def first(x):
    x[0] += 1

@triton.jit
def second(x):
    x[0] *= 2

class Layer:
    def forward(self, x):
        first[(1,)](x)
        second[(1,)](x)
        return x[0]
"""
FUSED = """import triton

@triton.jit
def fused(x, bias):
    x[0] = (x[0] + bias) * 2

def launch(x):
    fused[(1,)](x, 1)

class Layer:
    def forward(self, x):
        launch(x)
        return x[0]
"""
NAME = "vllm_ascend.test_joint"
PATH = "vllm_ascend/test_joint.py"


class Revision(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = Path(ctx.enter_context(TemporaryDirectory())).resolve()
        self.repo = root / "edit"
        self.src = root / "installed"
        self.session = root / "session"
        for folder in (self.repo, self.src):
            (folder / "vllm_ascend").mkdir(parents=True)
        owner = ModuleType("vllm_ascend")
        owner.__path__ = [str(self.src / "vllm_ascend")]
        self.triton = ModuleType("triton")
        self.triton.jit = Kernel
        self.capture = False
        npu = SimpleNamespace(is_current_stream_capturing=lambda: self.capture)
        ctx.enter_context(patch.dict(sys.modules, vllm_ascend=owner, triton=self.triton, torch=SimpleNamespace(npu=npu)))
        ctx.enter_context(patch.dict(os.environ, ASCEND_HOTRELOAD_SESSION=str(self.session)))

    def install(self, source, extra=None):
        for path, text in [*(extra or {}).items(), (PATH, source)]:
            file = self.src / path
            file.write_bytes(text.encode())
            (self.repo / path).write_bytes(text.encode())
            name = path[:-3].replace("/", ".")
            spec = importlib.util.spec_from_file_location(name, file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "V1")
        env = {}
        self.ws = Workspace(self.repo, self.session, env)
        os.environ.update(env)
        self.module = sys.modules[NAME]
        self.layer = self.module.Layer()
        self.alias = self.layer.forward
        self.sites = {"model.forward": Target(self.layer, "forward", True)}

    def plan(self, target, current=None):
        (self.repo / PATH).write_bytes(target.encode())

        async def lookup(body):
            if body["identity"]["kind"] == "jit_consumers":
                return {"code": "OK", "matches": joint.consumers(body["identity"]["symbols"])}
            return {"code": "OK", **lookup_targets(self.sites, **body)}

        msg = {"worktree": str(self.repo), "auto_resolve": True}
        return asyncio.run(definition_plan.resolve(self.ws, msg, 0, lookup, current=current))

    def build(self, target, capture=False, standby=None, prior=None):
        proposal = self.plan(target, self.current if prior else None)
        self.assertEqual(proposal["code"], "OK")
        self.source = proposal["source"]
        spec = proposal["spec"]
        from vllm_ascend_hotreload.live.family import source_owner
        self.assertEqual(self.source.get("owner", "worker"), source_owner(spec))
        paths = tuple(spec["targets"])
        plan = Plan("python", spec["site"], spec["variant"], ("L0", "L1"), (), capture,
                    paths, paths if capture else ())
        self.current = {**proposal, "runtime": plan.to_dict(), "base_revision": 0}
        return packages.build_family(plan, self.sites, standby=standby, prior=prior.joint if prior else None)

    def extension(self, *, inputs=None, before=None):
        self.install(before or "class Layer:\n    def forward(self, x):\n        return x[0]\n")
        folder = self.repo / "hr-ops"
        folder.mkdir()
        root = self.repo.parent / "private"
        self.ws.enroll_native(root)
        payload = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(62)
        self.digest = sha256(payload).hexdigest()
        self.manifest = folder / "rsi_example.json"
        spec = {"module": "rsi_example", "entry": "op", "abi": 1, "kind": "example", "sha256": self.digest}
        if inputs:
            spec["inputs"] = inputs
        self.manifest.write_text(json.dumps(spec))
        self.image = root / (self.digest + ".so")
        self.image.write_bytes(payload)
        receipt = root / (self.digest + ".json")
        receipt.write_bytes(self.manifest.read_bytes())
        receipt.chmod(0o600)
        self.image.chmod(0o600)
        return ("from rsi_example import op as launch\nclass Layer:\n    def forward(self, x):\n"
                "        return launch(x[0])\n")

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_joint_extension_prepared_only_after_plan_and_removed_after_use(self):
        source = b"// local input"
        target = self.extension(inputs={"ops/code.asc": sha256(source).hexdigest()})
        (self.repo / "ops").mkdir()
        (self.repo / "ops/code.asc").write_bytes(source)
        with patch("vllm_ascend_hotreload.live.extensions.prepare", return_value=abs) as loader:
            self.assertEqual(self.plan(target)["code"], "OK")
            loader.assert_not_called()
            rev = self.build(target, capture=True)
            loader.assert_called_once()
        self.assertFalse(hasattr(self.module, "launch"))
        rev.install()
        self.capture = True
        probe = rev.joint
        before = probe.capture_vector()
        self.assertEqual(self.alias([-2]), 2)
        probe.record(2, before, probe.capture_vector())
        self.assertEqual(probe.stats()["native"], {NAME + ".launch": self.digest})
        rev.seal()
        self.assertIs(self.module.launch, abs)
        self.assertEqual(self.alias([-3]), 3)
        self.assertEqual(probe.stats()["helpers"], {NAME + ".launch": 1})
        rev.restore()
        rev.install()
        with rev.observe_recovery():
            self.assertEqual(probe.capture_vector(), (0,))
            self.assertEqual(self.alias([-3]), 3)
            self.assertEqual(probe.capture_vector(), (1,))
        self.assertTrue(rev._owned())
        self.assertIs(self.module.launch, abs)
        self.assertEqual(probe.stats()["native"], {NAME + ".launch": self.digest})
        rev.restore()
        self.assertFalse(hasattr(self.module, "launch"))
        self.assertEqual(self.alias([-2]), -2)
        frozen = restart.freeze(self.ws, str(self.repo), complete=True)
        with patch.object(restart, "_locate", return_value=self.src / "vllm_ascend"):
            cold = restart.materialize(frozen, self.repo.parent / "cold", workspace=self.ws)
        self.assertEqual((cold / "rsi_example.so").read_bytes(), self.image.read_bytes())
        self.assertFalse((cold / "ops").exists())
        (self.repo / "ops/code.asc").write_bytes(b"// changed")
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(target)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_native_owner_matters_even_when_abi_matches(self):
        from vllm_ascend_hotreload.live.extensions import entry_point
        from vllm_ascend_hotreload.managed import boot, restart_reference, ipc
        self.extension()
        row = json.loads(self.manifest.read_bytes())
        module = ModuleType(row["module"])
        module.abi, module.kind, module.op = 1, "example", abs
        with self.assertRaisesRegex(ValueError, "ABI"):
            entry_point(module, row, "example")
        artifact = NAME + ".launch"
        policy = {"snapshot": "f" * 64, "identities": [], "artifacts": {artifact: row}}
        cold = self.session / "cold"
        (cold / PATH).parent.mkdir(parents=True)
        python = (self.repo / PATH).read_bytes()
        (cold / PATH).write_bytes(python)
        (cold / "rsi_example.so").write_bytes(self.image.read_bytes())
        self.module.__file__ = str(cold / PATH)
        module.__file__ = str(self.image)
        manifest = {"snapshot": policy["snapshot"], "files": [
            {"module": NAME, "sha256": sha256(python).hexdigest(), "path": PATH},
            {"module": "rsi_example", "sha256": row["sha256"], "path": "rsi_example.so"}]}
        with patch.dict(os.environ, {ipc.MANAGED: str(self.session),
                                     boot.MANIFEST: ipc.encode(manifest).decode(),
                                     restart_reference._BOOT: ipc.encode(policy).decode()}), \
             patch.dict(sys.modules, rsi_example=module), \
             patch("vllm_ascend_hotreload.live.extensions.entry_point", return_value=abs):
            self.module.launch = abs
            with self.assertRaisesRegex(ValueError, "pinned snapshot"):
                restart_reference.boot_targets(None)
            module.__file__ = str(cold / "rsi_example.so")
            self.module.launch = len
            with self.assertRaisesRegex(ValueError, "pinned snapshot"):
                restart_reference.boot_targets(None)
            self.module.launch = abs
            self.assertEqual(restart_reference.boot_targets(None)["snapshot"], policy["snapshot"])

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_same_extension_retains_ownership_through_new_root_revisions(self):
        target = self.extension()
        chain = []
        with patch("vllm_ascend_hotreload.live.extensions.prepare", return_value=abs):
            for n in (1, 2, 3):
                rev = self.build(target.replace("launch(x[0])", f"launch(x[0]) + {n}"),
                                 prior=chain[-1] if chain else None)
                rev.install()
                self.assertEqual(self.alias([-2]), n + 2)
                rev.seal()
                self.assertTrue(rev.joint.sealed)
                chain.append(rev)
        self.module.launch = len
        self.assertFalse(chain[-1]._owned())
        self.module.launch = abs
        for rev in reversed(chain):
            rev.restore()
        self.assertFalse(hasattr(self.module, "launch"))

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_escaped_native_probe_prevents_reopening(self):
        target = self.extension()
        with patch("vllm_ascend_hotreload.live.extensions.prepare", return_value=abs):
            rev = self.build(target)
        rev.install()
        self.module.untracked = self.module.launch
        with self.assertRaisesRegex(RuntimeError, "probe escaped"):
            rev.seal()
        with self.assertRaisesRegex(RuntimeError, "probe escaped"):
            rev.restore()
        del self.module.untracked
        rev.restore()

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_unpinned_unreached_and_corrupt_extensions_are_refused(self):
        from vllm_ascend_hotreload.managed.planner import Rejected
        target = self.extension()
        for bad in (target.replace("launch(x[0])", "x[0]"), target.replace("launch(x[0])", "launch"),
                    target.replace("import op", "import other")):
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(bad)
        original = self.manifest.read_bytes()
        self.manifest.write_bytes(original.replace(b"example\"", b"untrusted\"", 1))
        with self.assertRaises(Rejected):
            self.plan(target)
        self.manifest.write_bytes(original)
        with patch("vllm_ascend_hotreload.live.extensions.load_image",
                   return_value=SimpleNamespace(abi=2, kind="example", op=abs)):
            with self.assertRaisesRegex(ValueError, "ABI"):
                self.build(target)
        self.image.write_bytes(b"corrupt")
        with self.assertRaises(Rejected) as skipped:
            self.plan(target)
        self.assertEqual(skipped.exception.code, "ARTIFACT_MISMATCH")
        self.assertFalse(hasattr(self.module, "launch"))

    def test_retained_new_module_can_be_tuned_and_restores_exact_prior_launcher(self):
        self.install(BASE)
        file = self.repo / "vllm_ascend" / "fused_ops.py"
        source, layer = FUSED.split("class Layer:")
        target = "from vllm_ascend.fused_ops import launch\nclass Layer:" + layer
        revisions = []
        saved = None
        for offset in (2, 3, 5):
            file.write_bytes(source.replace(" + bias", f" + bias + {offset} - {offset}").encode())
            prior = revisions[-1][0] if revisions else None
            rev = self.build(target, prior=prior)
            if prior:
                self.assertTrue(rev.covers(prior))
                self.assertIs(self.module.launch, saved)
            rev.install()
            new = sys.modules["vllm_ascend.fused_ops"]
            if prior:
                self.assertIsNot(new.fused, revisions[-1][1])
            saved = self.module.launch
            self.assertEqual(self.alias([3]), 8)
            rev.seal()
            self.assertTrue(rev._owned())
            self.assertEqual(len(self.source.get("parent_lineage", [])), len(revisions))
            revisions.append((rev, new.fused, saved.__code__))
        while revisions:
            rev, kernel, code = revisions.pop()
            self.assertIs(new.fused, kernel)
            self.assertIs(saved.__code__, code)
            self.assertEqual(self.alias([4]), 10)
            rev.restore()
            if revisions:
                self.assertTrue(revisions[-1][0]._owned())
        self.assertNotIn(new.__name__, sys.modules)
        self.assertFalse(hasattr(self.module, "launch"))

    def test_single_rollback_rebases_triton_aliases_and_new_module(self):
        import gc
        from unittest.mock import patch as mock
        import weakref
        from vllm_ascend_hotreload.live.definition_history import _freeze_base
        self.install(BASE)
        file = self.repo / "vllm_ascend" / "fused_ops.py"
        source, layer = FUSED.split("class Layer:")
        target = "from vllm_ascend.fused_ops import launch\nclass Layer:" + layer
        old = hidden = retired = None
        for version in range(1, 7):
            file.write_bytes(source.replace(" + bias", f" + bias + {version} - {version}").encode())
            patch = self.build(target, capture=True, prior=old)
            patch.install()
            mod = sys.modules["vllm_ascend.fused_ops"]
            self.assertEqual(self.alias([4]), 10)
            patch.seal()
            if old:
                _freeze_base(old, patch)
                self.assertIsNone(old.joint.prior)
                self.assertIs(patch.joint.prior, old.joint)
                self.assertEqual(len(patch.joint.guards.maps), 1)
                self.assertTrue(patch._owned())
                with self.assertRaisesRegex(RuntimeError, "stable parent"):
                    old.restore()
            if retired:
                gc.collect()
                self.assertIsNone(retired())
            retired, hidden = hidden, weakref.ref(mod.fused)
            old = patch
        patch.restore()
        self.assertIs(mod.fused, retired())
        self.assertTrue(patch.joint.prior.owned())
        self.assertIs(self.module.launch, mod.launch)
        self.assertEqual(self.alias([6]), 14)
        # Live module guards must survive flattening.
        with mock.object(mod, "launch", object()):
            self.assertFalse(patch.joint.prior.owned())

    def test_successor_grows_helper_set_and_undo_restores_only_its_delta(self):
        self.install(BASE)
        first = self.build(FUSED)
        first.install()
        self.assertEqual(self.alias([3]), 8)
        first.seal()
        saved = self.module.fused
        successor = FUSED.replace("def launch(x):", "def bias():\n    return 3\n\ndef launch(x):")
        successor = successor.replace("](x, 1)", "](x, bias())")
        second = self.build(successor, prior=first)
        self.assertEqual(self.source["parent_joint"]["helpers"], [NAME + ".launch"])
        second.install()
        self.assertEqual(self.alias([3]), 12)
        second.seal()
        self.assertTrue(second.covers(first))
        second.restore()
        self.assertTrue(first._owned())
        self.assertNotIn("bias", vars(self.module))
        self.assertIs(self.module.fused, saved)
        self.assertEqual(self.alias([3]), 8)
        first.restore()
        self.assertNotIn("fused", vars(self.module))

    def test_changed_tile_follows_retained_version_and_lost_binding_is_refused(self):
        before = BASE.replace("import triton", "import triton\n_BLOCK = 64")
        before = before.replace("first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(before)
        first = self.build(before.replace("64", "128"))
        first.install()
        self.assertEqual(self.alias([7]), 16)
        first.seal()
        saved = self.module.first
        with patch.object(self.module, "first", self.module.second):
            with self.assertRaisesRegex(ValueError, "predecessor changed"):
                joint.inspect_modules(first.joint.recipe, first.joint)
        nxt = self.build(before.replace("64", "256"), prior=first)
        self.assertTrue(nxt.covers(first))
        self.assertEqual(self.source["parent_parameters"][NAME + ".first"]["BLOCK"], 128)
        nxt.install()
        self.assertEqual(self.alias([4]), 10)
        self.assertEqual(self.module._BLOCK, 256)
        self.assertIsNot(self.module.first, saved)
        nxt.seal()
        nxt.restore()
        self.assertIs(self.module.first, saved)
        self.assertEqual(self.module._BLOCK, 128)
        first.restore()
        self.assertEqual(self.module._BLOCK, 64)

    def test_reuse_requires_verified_retirement_and_exact_revision(self):
        self.install(BASE)
        standby = {}
        symbol = NAME + ".fused"

        def trial(target, *, capture=False, specializations=1, retire=True):
            rev = self.build(target, capture=capture, standby=standby)
            rev.install()
            kernel = self.module.fused
            kernel.device_caches = {0: (dict.fromkeys(range(specializations)),)}
            self.assertEqual(self.alias([4]), 10)
            rev.joint.retire_trial()
            self.assertNotIn(kernel, standby.values())
            rev.seal()
            rev.restore()
            if retire:
                rev.joint.retire_trial()
            self.assertNotIn("run", vars(kernel))
            return kernel, rev.stats()["joint"]["reused_jit"]

        kernel, reused = trial(FUSED)
        self.assertFalse(reused)
        self.assertEqual(list(standby.values()), [kernel])
        self.assertNotIn("Layer", kernel.fn.__globals__)
        self.assertEqual(trial(FUSED), (kernel, [symbol]))
        self.assertFalse(trial(FUSED, capture=True)[1])
        with patch.dict(os.environ, TRITON_DEBUG="1"):
            self.assertFalse(trial(FUSED)[1])
        self.assertEqual(trial(FUSED, retire=False), (kernel, [symbol]))
        self.assertFalse(trial(FUSED, specializations=9)[1])
        self.assertFalse(trial(FUSED)[1])
        for n in range(2, 8):
            changed = FUSED.replace(" + bias", f" + bias + {n} - {n}")
            self.assertFalse(trial(changed)[1])
        self.assertEqual(len(standby), 4)
        self.assertFalse(trial(FUSED)[1])

    def test_triton_to_reviewed_extension_keeps_the_same_call_name(self):
        before = """import triton
@triton.jit
def launch(x):
    x[0] += 1
class Layer:
    def forward(self, x):
        launch[(1,)](x)
        return x[0]
"""
        target = "import triton\n" + self.extension(before=before)
        original = self.module.launch
        with patch("vllm_ascend_hotreload.live.extensions.prepare", return_value=abs):
            rev = self.build(target)
        self.assertTrue(rev.joint.recipe["jit"])
        self.assertEqual(self.source["changes"][-1]["previous_kind"], "triton")
        rev.install()
        self.assertEqual(self.alias([-3]), 3)
        self.assertEqual(rev.joint.stats()["native"], {NAME + ".launch": self.digest})
        rev.seal()
        self.assertIs(self.module.launch, abs)
        rev.restore()
        self.assertIs(self.module.launch, original)
        self.assertEqual(self.alias([-3]), -2)

    def test_same_name_python_to_triton_and_back(self):
        before = """import triton
def compute(x):
    return x[0] + 1
class Layer:
    def forward(self, x):
        return compute(x)
"""
        after = """import triton
@triton.jit
def compute(x):
    x[0] += 2
class Layer:
    def forward(self, x):
        compute[(1,)](x)
        return x[0]
"""
        self.install(before)
        original = self.module.compute
        rev = self.build(after)
        rev.install()
        self.assertEqual(self.alias([3]), 5)
        self.assertEqual(rev.joint.stats()["launches"], {NAME + ".compute": 1})
        rev.seal()
        rev.restore()
        self.assertIs(self.module.compute, original)
        self.assertEqual(self.alias([3]), 4)

    def test_existing_import_can_be_replaced_locally_by_a_kernel(self):
        before = ("import triton\nfrom vllm_ascend.provider import compute\n"
                  "class Layer:\n    def forward(self, x):\n        return compute(x)\n")
        self.install(before, {"vllm_ascend/provider.py": "def compute(x): return x[0] + 3\n"})
        provider = sys.modules["vllm_ascend.provider"]
        original = self.module.compute
        rev = self.build("import triton\n@triton.jit\ndef compute(x):\n    x[0] += 4\n"
                         "class Layer:\n    def forward(self, x):\n        compute[(1,)](x)\n        return x[0]\n")
        rev.install()
        self.assertIs(provider.compute, original)
        self.assertEqual(self.alias([1]), 5)
        rev.seal()
        rev.restore()
        self.assertIs(self.module.compute, original)

    def test_fuse_then_split_unregistered_kernels(self):
        self.install(BASE)
        a, b = self.module.first, self.module.second
        patch_v2 = self.build(FUSED)
        self.assertEqual(self.source["launches"], [NAME + ".fused"])
        self.assertEqual(self.alias([7]), 16)
        patch_v2.install()
        self.assertFalse(hasattr(self.module, "first"))
        self.assertEqual(self.alias([7]), 16)
        stats = patch_v2.stats()["joint"]
        self.assertEqual(stats["launches"], {NAME + ".fused": 1})
        self.assertEqual(stats["helpers"], {NAME + ".launch": 1})
        self.assertEqual(stats["retired_calls"], 0)
        patch_v2.seal()
        self.assertEqual(patch_v2.stats()["joint"]["probes"], 0)
        self.assertTrue(all("run" not in vars(obj) for obj in (a, b, self.module.fused)))
        self.assertEqual(self.alias([9]), 20)
        self.assertEqual(stats["launches"], patch_v2.stats()["joint"]["launches"])
        patch_v2.restore()
        self.assertIs(self.module.first, a)
        self.assertIs(self.module.second, b)
        self.assertFalse(hasattr(self.module, "launch"))
        self.assertFalse(hasattr(self.module, "fused"))
        self.assertEqual(self.alias([9]), 20)

    def test_split(self):
        self.install(FUSED)
        old = self.module.fused
        rev = self.build(BASE)
        rev.install()
        self.assertEqual(self.alias([3]), 8)
        self.assertEqual(rev.stats()["joint"]["launches"], {NAME + ".first": 1, NAME + ".second": 1})
        rev.seal()
        rev.restore()
        self.assertIs(self.module.fused, old)
        self.assertEqual(self.alias([3]), 8)

    def test_module_tile_and_kernel_share_launch_evidence_and_rollback(self):
        before = BASE.replace("import triton", "import triton\n_BLOCK = 12944")
        before = before.replace("first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(before)
        parent = self.module.first
        for change in ("x[0] += 1", "x[0] = x[0] + 1"):
            update = before.replace("12944", "15 * 1024").replace("x[0] += 1", change)
            revision = self.build(update)
            self.assertIs(self.module.first, parent)
            self.assertEqual(self.module._BLOCK, 12944)
            revision.install()
            self.assertIsNot(self.module.first, parent)
            self.assertEqual(self.module._BLOCK, 15360)
            self.assertEqual(self.alias([2]), 6)
            evidence = revision.stats()["joint"]
            self.assertEqual(evidence["parameters"], {NAME + ".first": {"BLOCK": 15360}})
            self.assertEqual(self.source["parameters"], evidence["parameters"])
            self.assertEqual(evidence["parameter_misses"], 0)
            self.module.first[(1,)]([2], BLOCK=12944)
            self.assertEqual(revision.stats()["joint"]["parameter_misses"], 1)
            revision.seal()
            self.assertEqual(revision.joint.probes.entries, {})
            revision.restore()
            self.assertIs(self.module.first, parent)
            self.assertEqual(self.module._BLOCK, 12944)

    def test_new_tile_controls_grid_and_launch_and_disappears_on_undo(self):
        self.install(BASE)
        self.triton.cdiv = lambda n, block: (n + block - 1) // block
        update = BASE.replace("import triton", "import triton\n_BLOCK = 4096")
        update = update.replace("first(x):", "first(x, BLOCK):").replace(
            "first[(1,)](x)", "n = triton.cdiv(len(x), _BLOCK)\n        first[(n,)](x, BLOCK=_BLOCK)")
        for other in ("def other(n):\n    return triton.cdiv(n, _BLOCK)",
                      "def other(_BLOCK):\n    return 1", "DEFAULT = _BLOCK"):
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(update + "\n" + other + "\n")
        previous = self.module.first
        rev = self.build(update)
        self.assertNotIn("_BLOCK", vars(self.module))
        rev.install()
        self.assertEqual(self.alias([3]), 8)
        self.assertEqual(self.module._BLOCK, 4096)
        self.assertEqual(rev.stats()["joint"]["parameters"], {NAME + ".first": {"BLOCK": 4096}})
        rev.seal()
        rev.restore()
        self.assertNotIn("_BLOCK", vars(self.module))
        self.assertIs(self.module.first, previous)
        self.module._BLOCK = None
        with self.assertRaisesRegex(ValueError, "stale launch constant"):
            self.build(update)

    def test_runtime_constants_update_only_their_module_slots(self):
        before = ("SCALE = 0.5\nENABLED = False\nclass Layer:\n"
                  "    def forward(self, x):\n        return x * SCALE if ENABLED else x\n")
        self.install(before)
        target = before.replace("0.5", "1.5").replace("False", "True")
        rev = self.build(target)
        self.assertFalse(rev.joint.recipe["jit"])
        rev.install()
        self.assertEqual(self.alias(4), 6)
        rev.seal()
        rev.restore()
        self.assertEqual(self.alias(4), 4)
        self.assertIs(self.module.ENABLED, False)
        self.assertEqual(self.module.SCALE, 0.5)

    def test_changing_non_launch_global_needs_a_different_update(self):
        before = BASE.replace("import triton", "import triton\n_SIZE = 128").replace("x[0] += 1", "x[0] += _SIZE")
        self.install(before)
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(before.replace("128", "256"))

    def test_new_module_and_import_are_removed_on_undo(self):
        self.install(BASE)
        file = self.repo / "vllm_ascend" / "fused_ops.py"
        source, layer = FUSED.split("class Layer:")
        file.write_bytes(source.encode())
        rev = self.build("from vllm_ascend.fused_ops import launch\nclass Layer:" + layer)
        self.assertNotIn("vllm_ascend.fused_ops", sys.modules)
        rev.install()
        self.assertEqual(self.alias([3]), 8)
        self.assertEqual(rev.stats()["joint"]["launches"], {"vllm_ascend.fused_ops.fused": 1})
        rev.seal()
        rev.restore()
        self.assertNotIn("vllm_ascend.fused_ops", sys.modules)
        self.assertNotIn("fused_ops", vars(sys.modules["vllm_ascend"]))
        self.assertNotIn("launch", vars(self.module))
        self.assertEqual(self.alias([3]), 8)

    def test_private_kernel_globals_keep_inline_dependencies_without_pinning_module_state(self):
        import weakref

        before = BASE.replace("    x[0] *= 2", "    first(x)\n    x[0] *= 2")
        self.install(before)
        self.module.unrelated = Kernel(None)
        old = weakref.ref(self.module.unrelated)
        rev = self.build(before.replace("+= 1", "+= 3"))
        rev.install()
        del self.module.unrelated
        self.assertIsNone(old())
        self.assertIs(self.module.second.fn.__globals__["first"], self.module.first)
        self.assertEqual(self.alias([1]), 14)
        rev.seal()
        self.assertIn(NAME + ".second", joint.consumers([NAME + ".first"]))
        rev.restore()
        self.assertEqual(self.alias([1]), 6)

    def test_registry_warmup_and_late_aliases_follow_the_kernel(self):
        self.install(BASE)
        old = self.module.first
        cache = {"specialization": (object(), (2, 4))}
        warm = SimpleNamespace(kernel=old, _kernel_arg_names=("before",), _compiled_cache=cache)
        registry = self.module.REGISTRY = {"list": [old], "warmup": (warm,), "tuple": (old,)}
        self.layer.cache = registry["tuple"]
        rev = self.build(BASE.replace("+= 1", "+= 7"))
        self.layer.between_prepare_and_install = [old]
        self.assertIs(warm.kernel, old)
        rev.install()
        current = self.module.first
        self.assertIsNot(current, old)
        self.assertIs(warm.kernel, current)
        self.assertIsNot(warm._compiled_cache, cache)
        self.assertEqual(warm._compiled_cache, {})
        self.assertEqual(rev.joint.stats()["invalidated_caches"], 1)
        warm._compiled_cache["trial"] = (object(), (4, 8))
        self.assertIs(self.layer.between_prepare_and_install[0], current)
        self.assertEqual(warm._kernel_arg_names, ("x",))
        self.assertIs(registry["list"][0], current)
        self.assertIs(registry["tuple"], self.layer.cache)
        self.assertIs(self.layer.cache[0], current)
        self.assertEqual(self.alias([3]), 20)
        rev.seal()
        self.layer.late = [current]
        rev.restore()
        self.assertIs(warm.kernel, old)
        self.assertIs(warm._compiled_cache, cache)
        self.assertEqual(set(cache), {"specialization"})
        self.assertIs(self.layer.between_prepare_and_install[0], old)
        self.assertEqual(warm._kernel_arg_names, ("before",))
        self.assertIs(self.layer.cache[0], old)
        self.assertIs(registry["list"][0], old)
        self.assertIs(self.layer.late[0], old)
        self.assertEqual(self.alias([3]), 8)

    def test_registered_class_kernel_and_cached_arguments_are_restored(self):
        before = """import triton
def kernel_launcher(fn):
    return fn
@triton.jit
def first(x):
    x[0] += 1
class Warmup:
    kernel = first
    @kernel_launcher
    def __call__(self, x):
        self.kernel[(1,)](x)
REGISTERED = Warmup()
class Layer:
    def forward(self, x):
        REGISTERED(x)
        return x[0]
"""
        self.install(before)
        owner = self.module.REGISTERED
        owner._kernel_arg_names = ("previous",)
        base = owner.kernel
        rev = self.build(before.replace("+= 1", "+= 4"))
        rev.install()
        self.assertEqual(self.alias([2]), 6)
        self.assertIs(owner.kernel, self.module.first)
        self.assertEqual(owner._kernel_arg_names, ("x",))
        self.assertEqual(rev.joint.launches[NAME + ".first"], 1)
        rev.seal()
        rev.restore()
        self.assertIs(owner.kernel, base)
        self.assertEqual(owner._kernel_arg_names, ("previous",))

    def test_cross_file_constructor_warmup_reuses_live_owner_without_reinitialization(self):
        kernel = """import triton
@triton.jit
def increment(x):
    x[0] += 1
"""
        launcher = """from vllm_ascend.shared import increment
class Warm:
    def __init__(self, kernel):
        self.kernel = kernel
    def __call__(self, x):
        return self.kernel[(1,)](x)
RUN = Warm(increment)
class Layer:
    def forward(self, x):
        RUN(x)
        return x[0]
"""
        path = "vllm_ascend/shared.py"
        self.install(launcher, {path: kernel})
        consumer = self.module.RUN
        previous = consumer.kernel
        self.assertIn(NAME + ".increment", joint.consumers(["vllm_ascend.shared.increment"]))
        (self.repo / path).write_text(kernel.replace("+= 1", "+= 5"), encoding="utf8")
        rev = self.build(launcher)
        rev.install()
        self.assertIs(self.module.RUN, consumer)
        self.assertIs(consumer.kernel, sys.modules["vllm_ascend.shared"].increment)
        self.assertIsNot(consumer.kernel, previous)
        self.assertEqual(self.alias([2]), 7)
        rev.seal()
        rev.restore()
        self.assertIs(consumer.kernel, previous)
        self.assertEqual(self.alias([2]), 3)

    def test_warmup_constructor_that_consumes_kernel_still_requires_initialization(self):
        before = """import triton
@triton.jit
def inc(x):
    x[0] += 1
class Warm:
    def __init__(self, kernel):
        self.kernel = kernel
        self.compiled = kernel.fn.__name__
    def __call__(self, x):
        self.kernel[(1,)](x)
RUN = Warm(inc)
class Layer:
    def forward(self, x):
        RUN(x)
        return x[0]
"""
        self.install(before)
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(before.replace("+= 1", "+= 2"))

    def test_enabled_conditional_kernel_does_not_reexecute_the_gate(self):
        before = """import triton
_HAS_TRITON = True
if _HAS_TRITON:
    @triton.jit
    def first(x):
        x[0] += 1
class Layer:
    def forward(self, x):
        first[(1,)](x)
        return x[0]
"""
        self.install(before)
        rev = self.build(before.replace("+= 1", "+= 2"))
        rev.install()
        self.assertEqual(self.alias([3]), 5)
        rev.seal()
        rev.restore()
        self.assertEqual(self.alias([3]), 4)

    def test_new_module_escape_is_detected_before_restoring_the_entry(self):
        self.install(BASE)
        source, layer = FUSED.split("class Layer:")
        (self.repo / "vllm_ascend" / "fused_ops.py").write_bytes(source.encode())
        rev = self.build("from vllm_ascend.fused_ops import launch\nclass Layer:" + layer)
        rev.install()
        rev.seal()
        self.module.other_cache = [sys.modules["vllm_ascend.fused_ops"].fused]
        with self.assertRaisesRegex(RuntimeError, "no previous implementation"):
            rev.restore()
        self.assertTrue(rev.stats()["current"])
        self.module.other_cache.clear()
        rev.restore()
        self.assertNotIn("vllm_ascend.fused_ops", sys.modules)

    def test_graph_needs_real_launch_in_each_bucket(self):
        self.install(BASE)
        rev = self.build(FUSED, capture=True)
        rev.install()
        self.alias([8])
        probe = rev.joint
        before = probe.capture_vector()
        self.assertEqual(before, (0, 0))
        with self.assertRaisesRegex(ValueError, "missing joint capture"):
            probe.record(2, before, probe.capture_vector())
        self.capture = True
        self.alias([9])
        probe.record(2, before, probe.capture_vector())
        self.assertEqual(set(probe.recordings["2"].values()), {1})
        rev.restore()

    def test_failed_undo_recaptures_the_sealed_candidate_with_fresh_evidence(self):
        from vllm_ascend_hotreload.live.graph import Graphs
        from vllm_ascend_hotreload.live.worker import Participant

        self.install(BASE)
        rev = self.build(FUSED, capture=True)
        self.capture = True
        rev.install()
        before = rev.joint.capture_vector()
        self.alias([2])
        rev.joint.record(8, before, rev.joint.capture_vector())
        rev.seal()
        rev.restore()
        graphs = Graphs.__new__(Graphs)
        graphs.manager = SimpleNamespace(_capture_stream=lambda desc: None)
        graphs.plan = [SimpleNamespace(num_tokens=n) for n in (1, 4)]
        graphs.breakable = None

        def rebuild():
            for desc in graphs.plan:
                graphs.manager._capture_stream(desc)
                self.assertEqual(self.alias([3]), 8)

        graphs.recapture = rebuild
        worker = Participant.__new__(Participant)
        worker.tx, worker.stage, worker.before = "undo", "built", rev
        worker.plan, worker.graphs = SimpleNamespace(recapture=True), graphs
        worker.active = worker.pending = None
        worker.old_capture_hits, worker.old_recordings = 1, {"8": 1}
        worker.status = lambda: {}
        worker.transition("abort", {"tx": "undo", "building": True})
        self.assertIs(worker.active, rev)
        self.assertEqual(worker.recordings, {"1": 1, "4": 1})
        self.assertEqual(set(rev.joint.recordings), {"1", "4"})
        self.assertEqual(worker.capture_hits, 2)
        self.assertEqual(rev.joint.retired_calls, 0)
        self.assertTrue(rev.sealed and rev._owned() and not rev.observed)
        self.assertFalse(rev.joint.probes.entries)
        self.assertEqual(self.alias([3]), 8)
        self.assertEqual(rev.capture_calls, 2)
        with self.assertRaisesRegex(ValueError, "missing joint capture"):
            with rev.observe_recovery():
                v = rev.joint.capture_vector()
                rev.joint.record(1, v, v)
        self.assertTrue(rev._owned() and not rev.observed and not rev.joint.probes.entries)
        rev.restore()
        self.assertEqual(self.alias([3]), 8)

    def test_removed_function_still_used_is_rejected(self):
        self.install(BASE)
        with self.assertRaises(restart.NeedsRebuild) as error:
            self.plan(FUSED.replace("launch(x)\n        return", "first[(1,)](x)\n        return"))
        self.assertEqual(error.exception.report["blockers"][0]["code"], "REMOVED_DEPENDENCY")

    def test_same_shape_tampered_bytecode_is_refused(self):
        self.install(BASE)
        self.module.first.fn.__code__ = self.module.first.fn.__code__.replace(co_consts=(None, 3, 0))
        with self.assertRaisesRegex(ValueError, "bytecode"):
            self.build(FUSED)

    def test_unchanged_module_with_two_inline_consumers_rebuilds_once(self):
        helpers = "import triton\n@triton.jit\ndef transform(x):\n    return x + 1\n"
        layer = BASE.replace("import triton", "import triton\nfrom vllm_ascend.tools_joint import transform")
        layer = layer.replace("x[0] += 1", "x[0] = transform(x[0])")
        layer = layer.replace("x[0] *= 2", "x[0] = transform(x[0])")
        self.install(layer, {"vllm_ascend/tools_joint.py": helpers})
        original = self.module.first, self.module.second, self.module.transform
        (self.repo / "vllm_ascend/tools_joint.py").write_text(helpers.replace("x + 1", "x + 2"))
        rev = self.build(layer, standby={})
        self.assertFalse(rev.joint.leaves)
        self.assertEqual(len(self.source["files"]), 1)
        self.assertEqual(self.source["launches"], [NAME + ".first", NAME + ".second"])
        self.assertEqual(self.alias([7]), 9)
        rev.install()
        self.assertEqual(self.alias([7]), 11)
        self.assertTrue(all(a is not b for a, b in zip(original, (
            self.module.first, self.module.second, self.module.transform))))
        rev.seal()
        late = sys.modules["vllm_ascend.late"] = ModuleType("vllm_ascend.late")
        late.cached = self.module.second
        rev.restore()
        self.assertIs(late.cached, original[1])
        self.assertEqual(self.alias([7]), 9)
        self.assertEqual((self.module.first, self.module.second, self.module.transform), original)

    def private_layer(self, text):
        self.install(text)
        self.sites = {"runner." + key: Target(self.layer, key, False) for key in ("forward", "_compute")}

    def test_private_signature_requires_all_callers_and_no_escape(self):
        src = ("class Layer:\n    def _compute(self, a):\n        return a\n"
               "    def forward(self, x):\n        return self._compute(x)\n")
        self.private_layer(src)
        new = src.replace("self, a", "self, x, b").replace("return a", "return x + b")
        for bad in (new, new.replace("self._compute(x)", "self._compute(x=x, b=1)"),
                    new.replace("return self._compute(x)", "f = self._compute\n        return f(x, 1)")):
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(bad)
        rev = self.build(new.replace("self._compute(x)", "self._compute(x, 1)"))
        rev.install()
        self.assertEqual(self.alias(4), 5)
        rev.seal()
        self.assertEqual(self.alias(7), 8)
        rev.restore()
        self.assertEqual(self.alias(7), 7)

    @unittest.skipIf(tensor_backend is None, "requires PyTorch CPU")
    def test_mirror_checkpoint_covers_tensor_and_numpy_vectorization(self):
        src = """class Layer:
    def _compute(self, lengths: list[int]):
        for i, x in enumerate(lengths):
            self.input_buffers.seq_lens_cpu[i] = x
            self.req_states.computed_cpu[i] = x
    def forward(self, x):
        self._compute(x)
"""
        target = """class Layer:
    def _compute(self, batch: tuple):
        counts = self.req_states.computed_cpu.numpy()
        counts[:len(batch)] = batch
        self.input_buffers.seq_lens_np[:len(batch)] = batch
    def forward(self, x):
        self._compute(tuple(x))
"""
        self.private_layer(src)
        real = tensor_backend
        with patch.dict(sys.modules, torch=real):
            x = real.tensor([1, 2, 3, 4], dtype=real.int32)
            self.layer.input_buffers = SimpleNamespace(seq_lens_cpu=x, seq_lens_np=x.numpy().copy())
            self.layer.req_states = SimpleNamespace(computed_cpu=x.clone())
            with self.assertRaisesRegex(ValueError, "alias"):
                self.build(target)
            self.layer.input_buffers.seq_lens_np = x.numpy()
            rev = self.build(target)
            self.assertEqual(len(rev.joint.view_evidence), 2)
            rev.install()
            self.alias([6, 7])
            self.assertEqual(x.tolist(), [6, 7, 3, 4])
            self.assertEqual(self.layer.req_states.computed_cpu.tolist(), x.tolist())
            rev.seal()
            self.assertIs(self.layer._compute.__annotations__["batch"], tuple)
            saved = self.layer.input_buffers.seq_lens_np
            self.layer.input_buffers.seq_lens_np = saved.copy()
            self.assertFalse(rev._owned())
            self.layer.input_buffers.seq_lens_np = saved
            rev.restore()
            self.assertEqual(self.layer._compute.__annotations__, {"lengths": list[int]})
            self.assertEqual(x.tolist(), [1, 2, 3, 4])
            self.assertEqual(self.layer.req_states.computed_cpu.tolist(), x.tolist())
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(target.replace("seq_lens_np", "different_np"))
            for extra in ("tmp = self.other\n        tmp[0] = 0", "counts.fill(0)", "counts[:] += 1"):
                with self.subTest(extra=extra), self.assertRaises(restart.NeedsRebuild):
                    self.plan(target.replace("counts[:len(batch)]", extra + "\n        counts[:len(batch)]"))

    def test_new_method_keeps_class_scope_after_removing_observers(self):
        before = """class Parent:
    def offset(self):
        return 2
class Layer(Parent):
    __increment = 3
    def forward(self, x):
        return x
"""
        self.install(before)
        after = before.replace("return x", """return self.compute(x)
    def compute(self, x):
        return x + self.__increment + super().offset()""")
        rev = self.build(after)
        rev.install()
        self.assertEqual(self.alias(1), 6)
        rev.seal()
        self.assertEqual(self.alias(1), 6)
        rev.restore()
        self.assertEqual(self.alias(1), 1)
        self.assertFalse(hasattr(self.layer, "compute"))

    def test_modified_signature_and_cached_helper_update_together(self):
        before = """def add(x, offset=1):
    return x + offset

class Layer:
    def forward(self, x):
        return add(x)
"""
        self.install(before)
        cached = self.module.add
        rev = self.build(before.replace("offset=1", "offset=3").replace("return add(x)", "return add(x, 2)"))
        rev.install()
        self.assertEqual(self.alias(5), 7)
        self.assertEqual(cached(5), 8)
        rev.seal()
        self.assertEqual(cached(5), 8)
        rev.restore()
        self.assertEqual(self.alias(5), 6)
        self.assertEqual(cached(5), 6)

    def test_many_files_share_one_immutable_read_and_mutable_files_are_checked_twice(self):
        files = {f"vllm_ascend/part{i}.py": f"value = {i}\n" for i in range(10)}
        self.install(BASE, files)
        for path in files:
            (self.repo / path).write_bytes(b"value = 100\n")
        with patch.object(self.ws, "_git", wraps=self.ws._git) as invoke:
            frozen = restart.freeze(self.ws, str(self.repo), complete=True)
        self.assertEqual({f.path: f.before.decode() for f in frozen.files}, files)
        self.assertEqual(sum(call.args[:1] == ("cat-file",) for call in invoke.call_args_list), 1)
        scan = self.ws._inventory

        def scan_then_change(path):
            result = scan(path)
            if read.call_count == 2:
                (self.repo / "vllm_ascend/part0.py").write_bytes(b"value = 101\n")
            return result

        with patch.object(self.ws, "_inventory", side_effect=scan_then_change) as read:
            with self.assertRaisesRegex(restart.Rejected, "changed while"):
                restart.freeze(self.ws, str(self.repo), complete=True)
        (self.repo / "setup.py").write_text("def install(): pass\n")
        with self.assertRaisesRegex(restart.Rejected, "outside the installed"):
            restart.freeze(self.ws, str(self.repo), complete=True)

    def test_deleted_file_can_boot_but_cannot_be_partially_published(self):
        self.install(BASE, {"vllm_ascend/stale.py": "def f(): return 2\n"})
        (self.repo / "vllm_ascend/stale.py").unlink()
        (self.repo / "vllm_ascend/new.py").write_text("def fn(): return 1\n")
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(FUSED)
        snapshot = restart.freeze(self.ws, str(self.repo), complete=True)
        self.assertEqual({f.operation for f in snapshot.files}, {"add", "modify", "delete"})
        with patch.object(restart, "_locate", return_value=self.src / "vllm_ascend"):
            dest = restart.materialize(snapshot, self.src.parent / "cold")
        self.assertFalse((dest / "vllm_ascend/stale.py").exists())
        self.assertIn("def fn", (dest / "vllm_ascend/new.py").read_text())
        self.assertEqual((dest / PATH).read_text(), FUSED)
        self.assertEqual((self.src / PATH).read_text(), BASE)

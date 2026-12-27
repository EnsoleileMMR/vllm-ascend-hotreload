"""Synthetic whole-revision cases. No vendor kernels, imports or hardware required."""
import asyncio
from contextlib import ExitStack
import importlib.util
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
        paths = tuple(spec["targets"])
        plan = Plan("python", spec["site"], spec["variant"], ("L0", "L1"), (), capture,
                    paths, paths if capture else ())
        self.current = {**proposal, "runtime": plan.to_dict(), "base_revision": 0}
        return packages.build_family(plan, self.sites, standby=standby, prior=prior.joint if prior else None)

    def test_retained_new_module_can_be_tuned_and_restores_exact_prior_launcher(self):
        self.install(BASE)
        file = self.repo / "vllm_ascend" / "fused_ops.py"
        source, layer = FUSED.split("class Layer:")
        target = "from vllm_ascend.fused_ops import launch\nclass Layer:" + layer
        revisions = []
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

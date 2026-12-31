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
from vllm_ascend_hotreload.live import extensions as live_extensions, joint, packages
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed import definition_plan, extensions, restart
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
LOCAL_TILE = BASE.replace("import triton", "import triton\n_BLOCK = 128").replace(
    "first(x):", "first(x, BLOCK):").replace("first[(1,)](x)",
    "block = _BLOCK\n        first[(triton.cdiv(len(x), block),)](x, BLOCK=block)")
EXECUTOR = BASE.split("@triton.jit\ndef second")[0] + """
class Cached:
    def __init__(self, kernel):
        self.kernel = kernel
        self._compiled_cache = {}

    def compile(self, key):
        compiled = self.kernel.warmup(grid=(1,))
        self._compiled_cache[key] = compiled, ()

    def _get_or_compile(self, key):
        if key not in self._compiled_cache:
            self.compile(key)
        return self._compiled_cache[key]

    def executor(self, key):
        return self._get_or_compile(key)

class Layer:
    def __init__(self):
        self._kernel = Cached(first)

    def forward(self, x):
        compiled, constants = self._kernel.executor("known")
        compiled[(1,)](x, *constants)
        return x[0]
"""


class Program:
    hash = "simulated"

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return self.fn
PATH = "vllm_ascend/test_joint.py"


class Revision(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = Path(ctx.enter_context(TemporaryDirectory())).resolve()
        self.repo = root / "edit"
        self.src = root / "installed"
        self.session = root / "session"
        self.session.mkdir(mode=0o700)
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

    def plan(self, target, current=None, *, force_joint=False):
        (self.repo / PATH).write_bytes(target.encode())

        async def lookup(body):
            if body["identity"]["kind"] == "jit_consumers":
                from vllm_ascend_hotreload.live.dependencies import index
                aliases = {}
                return {"code": "OK", "matches": index.consumers(
                    body["identity"]["symbols"], aliases_out=aliases), "jit_aliases": aliases}
            return {"code": "OK", **lookup_targets(self.sites, **body)}

        msg = {"worktree": str(self.repo), "auto_resolve": True}
        if force_joint:
            msg["joint"] = True
        return asyncio.run(definition_plan.resolve(self.ws, msg, 0, lookup, current=current))

    def test_explicit_joint_route_avoids_narrow_grant(self):
        self.install(BASE)
        target = BASE.replace("+= 1", "+= 5")
        with patch("vllm_ascend_hotreload.managed.source_plan.bind_edits",
                   side_effect=AssertionError("unexpected narrow grant")):
            proposal = self.plan(target, force_joint=True)
        self.assertTrue(proposal["source"]["joint_requested"])
        self.assertEqual(proposal["source"]["strategy"], "joint_update")
        spec = proposal["spec"]
        plan = Plan("python", spec["site"], spec["variant"], ("L0", "L1"), (), False,
                    tuple(spec["targets"]), ())
        rev = packages.build_family(plan, self.sites)
        rev.install()
        self.assertEqual(self.alias([2]), 14)
        rev.restore()
        self.assertEqual(self.alias([2]), 6)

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

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_direct_executor(self):
        self.install(EXECUTOR)
        self.assertEqual(self.alias([2]), 3)
        holder = self.layer._kernel
        parent = holder._compiled_cache
        rev = self.build(EXECUTOR.replace("+= 1", "+= 5"))
        rev.install()
        self.assertIsNot(holder._compiled_cache["known"][0], parent["known"][0])
        holder.executor("known")
        self.assertFalse(sum(rev.joint.launches.values()))
        self.assertEqual(self.alias([2]), 7)
        self.assertEqual(sum(rev.joint.launches.values()), 1)
        self.assertEqual(sum(rev.joint.binaries.values()), 1)
        rev.seal()
        self.assertNotIn("executor", vars(holder))
        self.assertEqual(self.alias([2]), 7)
        active = holder._compiled_cache["known"]
        holder._compiled_cache["known"] = parent["known"]
        self.assertFalse(rev.joint.owned())
        holder._compiled_cache["known"] = active
        self.assertTrue(rev.joint.owned())
        rev.restore()
        self.assertIs(holder._compiled_cache, parent)
        self.assertEqual(self.alias([2]), 3)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_executor_rejects_malformed_cache_before_first_write(self):
        self.install(EXECUTOR)
        holder = self.layer._kernel
        original = holder._compiled_cache
        for bad in (None, (), (None, ()), (Program(holder.kernel.fn), (object(),))):
            original["known"] = bad
            with self.assertRaisesRegex(ValueError, "unsupported compiled executor cache"):
                self.build(EXECUTOR.replace("+= 1", "+= 2"))
            self.assertIs(holder._compiled_cache, original)
            self.assertIs(holder.kernel, self.module.first)

    def test_two_kernels_cannot_claim_the_same_compiled_table(self):
        layer = EXECUTOR[EXECUTOR.index("class Layer:"):]
        src = EXECUTOR + "\n@triton.jit\ndef second(x):\n    x[0] *= 2\n\n" + layer.replace(
            "Layer", "Other").replace("Cached(first)", "Cached(second)")
        self.install(src)
        other = self.module.Other()
        self.sites["model.other.forward"] = Target(other, "forward", True)
        other._kernel._compiled_cache = self.layer._kernel._compiled_cache
        with self.assertRaisesRegex(ValueError, "different kernel owners"):
            self.build(src.replace("+= 1", "+= 4").replace("*= 2", "*= 3"))
        self.assertIs(other._kernel.kernel, self.module.second)
        self.assertIs(self.layer._kernel.kernel, self.module.first)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_slotted_executor_keeps_verified_keys_stable_but_allows_lazy_growth(self):
        src = EXECUTOR.replace("class Cached:", "class Cached:\n    __slots__ = ('kernel', '_compiled_cache')")
        self.install(src)
        holder = self.layer._kernel
        holder.executor("known")
        holder.executor("other")
        original = holder._compiled_cache
        rev = self.build(src.replace("+= 1", "+= 4"))
        rev.install()
        self.assertEqual(self.alias([1]), 5)
        rev.seal()
        holder.executor("new")
        table = holder._compiled_cache
        self.assertTrue(rev._owned())
        # A distinct program object may still point to another JIT owner.
        late = table["new"][0]
        late.src = SimpleNamespace(fn=object())
        self.assertFalse(rev._owned())
        late.src.fn = holder.kernel
        self.assertTrue(rev._owned())
        table["known"], table["other"] = table["other"], table["known"]
        self.assertFalse(rev._owned())
        with self.assertRaisesRegex(RuntimeError, "ownership lost"):
            rev.restore()
        table["known"], table["other"] = table["other"], table["known"]
        rev.restore()
        self.assertIs(holder._compiled_cache, original)
        self.assertNotIn("new", original)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_discarded_trial_releases_executor_without_cyclic_gc(self):
        import gc
        import weakref

        self.install(EXECUTOR)
        self.alias([1])
        holder = self.layer._kernel
        original = holder._compiled_cache
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        for capture in (False, True):
            rev = self.build(EXECUTOR.replace("+= 1", "+= 4"), capture=capture)
            rev.install()
            self.capture = capture
            self.assertEqual(self.alias([2]), 6)
            rev.seal()
            refs = [weakref.ref(obj) for obj in (
                rev.joint, holder.kernel, holder.executor("known")[0], holder.executor("lazy")[0])]
            rev.restore()
            del rev
            self.assertIs(holder._compiled_cache, original)
            self.assertTrue(all(ref() is None for ref in refs))

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_executor_program_aliases_and_late_plan_copy(self):
        from copy import copy
        self.install(EXECUTOR)
        self.alias([1])
        h = self.layer._kernel
        pair = h._compiled_cache["known"]
        self.layer.saved = [pair, pair[0]]
        mixed = self.layer.mixed = (h.kernel, pair)
        rev = self.build(EXECUTOR.replace("+= 1", "+= 3"))
        rev.install()
        fresh = h._compiled_cache["known"]
        self.assertIs(self.layer.saved[0], fresh)
        self.assertIs(self.layer.saved[1], fresh[0])
        self.assertIs(self.layer.mixed[0], h.kernel)
        self.assertIs(self.layer.mixed[1], fresh)
        self.module.new_plan = copy(self.layer)
        self.assertEqual(self.alias([2]), 5)
        rev.seal()
        self.assertIs(self.module.new_plan._kernel, h)
        self.layer.late = fresh[0]
        rev.restore()
        self.assertIs(self.layer.saved[0], pair)
        self.assertIs(self.layer.saved[1], pair[0])
        self.assertIs(self.layer.mixed, mixed)
        self.assertIs(self.layer.late, pair[0])
        self.assertEqual(self.module.new_plan.forward([2]), 3)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_executor_constant_mismatch_restores_without_launch(self):
        self.install(EXECUTOR)
        self.alias([1])
        h = self.layer._kernel
        old = h._compiled_cache
        old["known"] = old["known"][0], (1,)
        rev = self.build(EXECUTOR.replace("+= 1", "+= 3"))
        with self.assertRaisesRegex(ValueError, "constants changed"):
            rev.install()
        rev.restore()
        self.assertIs(h._compiled_cache, old)
        self.assertIs(h.kernel, self.module.first)
        self.assertEqual(sum(rev.joint.launches.values()), 0)

    def test_shared_executor_requires_independent_hits_without_recompiling(self):
        from copy import copy
        self.install(EXECUTOR)
        holder = self.layer._kernel
        other = copy(self.layer)
        self.sites["model.other.forward"] = Target(other, "forward", True)
        compiled = []

        def warmup(kernel, grid):
            compiled.append(kernel)
            return Program(kernel.fn)

        with patch.object(Kernel, "warmup", warmup, create=True):
            self.assertEqual(self.alias([2]), 3)
            rev = self.build(EXECUTOR.replace("+= 1", "+= 5"), capture=True)
            rev.install()
            self.assertEqual(len(compiled), 2)
            self.assertEqual(rev.joint.stats()["compiled_programs"], 1)
            self.capture = True
            start = rev.joint.capture_vector()
            self.assertEqual(self.alias([1]), 6)
            with self.assertRaisesRegex(ValueError, "missing joint capture"):
                rev.joint.record(1, start, rev.joint.capture_vector())
            self.assertEqual(other.forward([2]), 7)
            rev.joint.record(1, start, rev.joint.capture_vector())
            rev.seal()
            self.assertIs(self.layer._kernel, holder)
            self.assertIs(other._kernel, holder)
            self.assertEqual(len(compiled), 2)
            rev.restore()
            self.assertEqual(other.forward([3]), 4)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_direct_executor_rejects_old_handle_and_undo_restores_cache(self):
        self.install(EXECUTOR)
        self.alias([1])
        holder = self.layer._kernel
        cache = holder._compiled_cache
        old = holder.kernel
        rev = self.build(EXECUTOR.replace("+= 1", "+= 3"))
        with (patch.object(Kernel, "warmup", return_value=cache["known"][0]),
              self.assertRaisesRegex(RuntimeError, "stale")):
            rev.install()
        rev.restore()
        self.assertIs(holder._compiled_cache, cache)
        self.assertIs(holder.kernel, old)
        self.assertEqual(self.alias([1]), 2)

    @patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True)
    def test_direct_executor_failed_compile_and_missing_launch(self):
        self.install(EXECUTOR)
        self.alias([2])
        holder = self.layer._kernel
        cache = holder._compiled_cache
        rev = self.build(EXECUTOR.replace("+= 1", "+= 3"))
        with (patch.object(Kernel, "warmup", side_effect=RuntimeError("compile failed")),
              self.assertRaisesRegex(RuntimeError, "compile failed")):
            rev.install()
        rev.restore()
        self.assertIs(holder._compiled_cache, cache)
        self.assertEqual(self.alias([1]), 2)

    def test_direct_executor_must_not_escape(self):
        before = EXECUTOR.replace("return x[0]", "return compiled")
        self.install(before)
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(before.replace("+= 1", "+= 4"))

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
    def test_real_cpu_extension_reuses_image_and_reverses_two_native_entries(self):
        import shutil
        import subprocess
        import sysconfig
        include = sysconfig.get_path("include")
        cc = shutil.which("cc")
        if not cc or not sys.platform.startswith("linux") or not (Path(include) / "Python.h").exists():
            self.skipTest("requires Linux, cc and CPython headers")
        self.extension()
        source = b"""
#include <Python.h>
static PyObject *op(PyObject *m, PyObject *x) { return PyNumber_Absolute(x); }
static PyObject *other(PyObject *m, PyObject *x) { return PyNumber_Add(x, x); }
static PyMethodDef methods[] = {{"op",op,METH_O,NULL},{"other",other,METH_O,NULL},{NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,"rsi_example",NULL,-1,methods};
PyMODINIT_FUNC PyInit_rsi_example(void) {
    PyObject *m = PyModule_Create(&module);
    if (m) {
        PyModule_AddIntConstant(m,"abi",1);
        PyModule_AddStringConstant(m,"kind","example");
    }
    return m;
}
"""
        def build_image(text):
            image = self.image.parent / "test.so"
            subprocess.run([cc, "-shared", "-fPIC", "-I" + include, "-x", "c", "-", "-o", str(image)],
                           input=text, check=True, timeout=30)
            data = image.read_bytes()
            digest = sha256(data).hexdigest()
            spec = {"module": "rsi_example", "entries": ["op", "other"], "abi": 1,
                    "kind": "example", "sha256": digest}
            self.manifest.write_text(json.dumps(spec))
            binary = self.image.parent / (digest + ".so")
            binary.write_bytes(data)
            binary.chmod(0o600)
            receipt = binary.with_suffix(".json")
            receipt.write_bytes(self.manifest.read_bytes())
            receipt.chmod(0o600)
            return digest

        digest = build_image(source)
        target = ("from rsi_example import op, other\nclass Layer:\n    def forward(self, x):\n"
                  "        return other(op(x[0]))\n")
        pool = live_extensions.ImagePool()
        with patch.object(live_extensions, "_RESIDENT", pool):
            for _ in range(2):
                rev = self.build(target)
                self.assertEqual(list(pool), [digest])
                rev.install()
                self.assertEqual(self.alias([-3]), 6)
                rev.seal()
                self.assertEqual(self.alias([-7]), 14)
                self.assertIs(self.module.op, pool[digest].op)
                self.assertIs(self.module.other, pool[digest].other)
                self.assertNotIn("rsi_example", sys.modules)
                rev.restore()
                self.assertEqual(self.alias([-3]), -3)
                self.assertFalse(hasattr(self.module, "op"))
                self.assertFalse(hasattr(self.module, "other"))
            rev = self.build(target)
            rev.install()
            self.assertEqual(self.alias([-3]), 6)
            rev.seal()
            self.layer.saved = self.module.other
            next_digest = build_image(source.replace(b"PyNumber_Add", b"PyNumber_Multiply"))
            child = self.build(target, prior=rev)
            child.install()
            self.assertEqual(self.alias([-3]), 9)
            self.assertIs(self.layer.saved, pool[next_digest].other)
            child.seal()
            usage = live_extensions.residency(child, rollback=[rev])
            self.assertEqual(usage["active_extensions"], 1)
            self.assertEqual(usage["rollback_extensions"], 1)
            child.restore()
            self.assertIs(self.layer.saved, pool[digest].other)
            self.assertEqual(self.alias([-3]), 6)
            self.assertEqual(len(pool), 2)
            usage = live_extensions.residency(rev)
            self.assertEqual(usage["active_extensions"], 1)
            self.assertEqual(usage["unclaimed_extensions"], 1)
            del self.layer.saved
            rev.restore()
            self.assertEqual(self.alias([-3]), -3)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_two_native_entries_one_image_two_verified_calls(self):
        self.extension()
        spec = json.loads(self.manifest.read_bytes())
        spec["entries"] = [spec.pop("entry"), "other"]
        self.manifest.write_text(json.dumps(spec))
        receipt = self.image.with_suffix(".json")
        receipt.write_bytes(self.manifest.read_bytes())
        target = ("from rsi_example import op as launch, other as step\n"
                  "class Layer:\n    def forward(self, x):\n        return step(launch(x[0]), 3)\n")
        with patch.object(extensions, "checked_image", wraps=extensions.checked_image) as checked, patch(
                "vllm_ascend_hotreload.live.extensions.prepare",
                side_effect=lambda _, row: abs if row["entry"] == "op" else max):
            rev = self.build(target)
            checked.assert_called_once()
        rev.install()
        self.assertEqual(self.alias([-1]), 3)
        self.assertEqual(rev.joint.stats()["native"], {NAME + "." + k: self.digest for k in ("launch", "step")})
        rev.seal()
        self.assertIs(self.module.step, max)
        self.assertIs(self.module.launch, abs)
        rev.restore()
        self.assertFalse(hasattr(self.module, "step"))
        self.assertFalse(hasattr(self.module, "launch"))
        frozen = restart.freeze(self.ws, str(self.repo), complete=True)
        with patch.object(restart, "_locate", return_value=self.src / "vllm_ascend"):
            cold = restart.materialize(frozen, self.repo.parent / "cold", workspace=self.ws)
        self.assertEqual((cold / "rsi_example.so").read_bytes(), self.image.read_bytes())
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(target.replace("other as", "unapproved as"))
        receipt.write_text(json.dumps({**spec, "entries": ["op"]}))
        with self.assertRaises(extensions.Rejected) as error:
            self.plan(target)
        self.assertEqual(error.exception.code, "ARTIFACT_MISMATCH")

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
        nxt = self.build(before.replace("64", "256").replace("+= 1", "= x[0] + 1"), prior=first)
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

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_two_old_kernels_share_native_entry_but_late_alias_is_ambiguous(self):
        self.extension(before=BASE)
        first, second = self.module.first, self.module.second
        self.layer.saved = first, second
        target = ("import triton\nfrom rsi_example import op as first, op as second\n"
                  "class Layer:\n    def forward(self, x):\n        return second(first(x[0]))\n")
        with patch.object(live_extensions, "prepare", return_value=abs):
            rev = self.build(target)
        rev.install()
        self.assertEqual(self.alias([-4]), 4)
        rev.seal()
        self.assertEqual(self.layer.saved, (abs, abs))
        self.layer.late = self.module.first
        with self.assertRaisesRegex(RuntimeError, "no previous implementation"):
            rev.restore()
        self.assertTrue(rev._owned())
        self.assertEqual(self.alias([-4]), 4)
        del self.layer.late
        rev.restore()
        self.assertEqual(self.layer.saved, (first, second))
        self.assertEqual(self.alias([-4]), -6)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_retained_triton_native_triton_chain_reverses_exact_versions(self):
        startup = BASE.split("@triton.jit\ndef second")[0].replace("first", "launch") + (
            "class Layer:\n    def forward(self, x):\n        launch[(1,)](x)\n        return x[0]\n")
        native = "import triton\n" + self.extension(before=startup)
        manifest = self.manifest.read_bytes()
        self.manifest.unlink()
        original = self.layer.saved = self.module.launch
        changed = startup.replace("+= 1", "+= 2").replace("return x[0]", "return x[0] + 0")
        first = self.build(changed)
        first.install()
        self.assertEqual(self.alias([-5]), -3)
        first.seal()
        kernel = self.module.launch
        self.assertIs(self.layer.saved, kernel)
        self.manifest.write_bytes(manifest)
        with patch.object(live_extensions, "prepare", return_value=abs):
            second = self.build(native, prior=first)
        second.install()
        self.assertEqual(self.alias([-5]), 5)
        second.seal()
        self.assertIs(self.layer.saved, abs)
        self.assertTrue(second.covers(first))
        self.manifest.unlink()
        third = self.build(changed.replace("+= 2", "+= 4"), prior=second)
        third.install()
        self.assertEqual(self.alias([-5]), -1)
        third.seal()
        self.assertTrue(third.covers(second))
        self.assertIsNot(self.module.launch, kernel)
        self.assertIs(self.layer.saved, self.module.launch)
        for rev, expected, result in ((third, abs, 5), (second, kernel, -3), (first, original, -4)):
            rev.restore()
            self.assertIs(self.layer.saved, expected)
            self.assertIs(self.module.launch, expected)
            self.assertEqual(self.alias([-5]), result)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_native_to_renamed_kernel_retires_the_correct_original_slot(self):
        startup = BASE.split("@triton.jit\ndef second")[0].replace("first", "launch") + (
            "class Layer:\n    def forward(self, x):\n        launch[(1,)](x)\n        return x[0]\n")
        native = "import triton\n" + self.extension(before=startup)
        original = self.module.launch
        with patch.object(live_extensions, "prepare", return_value=abs):
            parent = self.build(native)
        parent.install()
        self.assertEqual(self.alias([-4]), 4)
        parent.seal()
        self.manifest.unlink()
        renamed = startup.replace("launch", "replacement").replace("+= 1", "+= 2")
        # A removed native name must not leave a callable in a live registry.
        current = self.current
        self.layer.saved = self.module.launch
        with self.assertRaisesRegex(ValueError, "still bound in a registry"):
            self.build(renamed, prior=parent)
        self.assertIs(self.module.launch, abs)
        del self.layer.saved
        self.current = current
        child = self.build(renamed, prior=parent)
        child.install()
        self.assertEqual(self.alias([-4]), -2)
        child.seal()
        self.assertNotIn("launch", vars(self.module))
        self.assertTrue(child.covers(parent))
        child.restore()
        self.assertIs(self.module.launch, abs)
        self.assertNotIn("replacement", vars(self.module))
        self.assertEqual(self.alias([-4]), 4)
        parent.restore()
        self.assertIs(self.module.launch, original)
        self.assertEqual(self.alias([-4]), -3)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_deleted_jit_can_be_reintroduced_by_a_reviewed_native_entry(self):
        startup = BASE.split("@triton.jit\ndef second")[0].replace("first", "launch") + (
            "class Layer:\n    def forward(self, x):\n        launch[(1,)](x)\n        return x[0]\n")
        native = "import triton\n" + self.extension(before=startup)
        manifest = self.manifest.read_bytes()
        self.manifest.unlink()
        original = self.module.launch
        eager = "import triton\nclass Layer:\n    def forward(self, x):\n        return x[0] + 1\n"
        parent = self.build(eager)
        parent.install()
        self.assertEqual(self.alias([-4]), -3)
        parent.seal()
        self.assertNotIn("launch", vars(self.module))
        self.manifest.write_bytes(manifest)
        with patch.object(live_extensions, "prepare", return_value=abs):
            child = self.build(native, prior=parent)
        child.install()
        self.assertEqual(self.alias([-4]), 4)
        child.seal()
        self.assertTrue(child.covers(parent))
        child.restore()
        self.assertNotIn("launch", vars(self.module))
        self.assertEqual(self.alias([-4]), -3)
        parent.restore()
        self.assertIs(self.module.launch, original)

    def test_retained_fusion_can_split_again_without_leaving_old_names(self):
        self.install(BASE)
        original = self.module.first, self.module.second
        parent = self.build(FUSED)
        parent.install()
        self.assertEqual(self.alias([3]), 8)
        parent.seal()
        prior = self.module.fused, self.module.launch
        split = BASE.replace("first", "stage_one").replace("second", "stage_two")
        child = self.build(split, prior=parent)
        self.assertEqual(set(self.source["withdrawn"]), {NAME + ".fused", NAME + ".launch"})
        child.install()
        self.assertEqual(self.alias([3]), 8)
        child.seal()
        self.assertTrue(child.covers(parent))
        self.assertTrue({"fused", "launch", "first", "second"}.isdisjoint(vars(self.module)))
        self.assertEqual(child.stats()["joint"]["retired_calls"], 0)
        child.restore()
        self.assertEqual((self.module.fused, self.module.launch), prior)
        self.assertTrue({"stage_one", "stage_two"}.isdisjoint(vars(self.module)))
        self.assertEqual(self.alias([3]), 8)
        parent.restore()
        self.assertEqual((self.module.first, self.module.second), original)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_removing_a_new_native_branch_rejects_escaped_references(self):
        native = self.extension(before=BASE).replace("from rsi_example", "import triton\nfrom rsi_example")
        # A prior revision adds a separate native branch without displacing
        # either of the Triton globals present at startup.
        native = native.split("class Layer:")[0] + BASE.split("import triton\n")[1]
        native = native.replace("        first[(1,)](x)", "        if x[0] < 0:\n"
                                "            return launch(x[0])\n        first[(1,)](x)")
        with patch.object(live_extensions, "prepare", return_value=abs):
            parent = self.build(native)
        parent.install()
        self.assertEqual(self.alias([-4]), 4)
        self.assertEqual(self.alias([1]), 4)
        parent.seal()
        self.manifest.unlink()
        current = self.current
        self.layer.escaped = self.module.launch
        with self.assertRaisesRegex(ValueError, "still bound in a registry"):
            self.build(FUSED.replace("launch", "combine"), prior=parent)
        self.assertTrue(parent._owned())
        self.current = current
        del self.layer.escaped
        child = self.build(FUSED.replace("launch", "combine"), prior=parent)
        self.assertEqual(self.source["withdrawn"], [NAME + ".launch"])
        child.install()
        self.assertEqual(self.alias([3]), 8)
        child.seal()
        child.restore()
        self.assertIs(self.module.launch, abs)
        self.assertEqual(self.alias([-4]), 4)
        parent.restore()
        self.assertEqual(self.alias([-4]), -6)

    def test_sampler_call_helper_and_jit_change_as_a_single_revision(self):
        # vLLM #71490: skip pre-filling the output, with a corresponding
        # defaulted launcher argument and a constexpr in another module.
        provider = """import triton
@triton.jit
def count(buf, single):
    buf[0] = 1 if single else buf[0]
def sampled(buf):
    count[(1,)](buf, False)
    return buf[0]
"""
        before = """from vllm_ascend.counts import sampled
class Layer:
    def __call__(self, x):
        return sampled([1])
    def forward(self, x):
        return self(x)
"""
        path = "vllm_ascend/counts.py"
        self.install(before, {path: provider})
        self.sites = {"runner.sampler.__call__": Target(self.layer, "__call__", False)}
        saved, original = self.layer.__call__, self.module.sampled
        module = sys.modules["vllm_ascend.counts"]
        original_kernel = module.count
        updated = provider.replace("def sampled(buf):", "def sampled(buf, single=False):").replace(
            "def count(buf, single):", "def count(buf, single, block):").replace(
            "(buf, False)", "(buf, single, 32)")
        (self.repo / path).write_text(updated)
        rev = self.build(before.replace("sampled([1])", "sampled(x, single=True)"))
        rev.install()
        value = [7]
        self.assertEqual(self.layer(value), 1)
        self.assertEqual(value, [1])
        self.assertIsNot(module.count, original_kernel)
        self.assertIs(self.module.sampled, original)
        self.assertEqual(saved([8]), 1)
        self.assertEqual(rev.stats()["joint"]["launches"], {"vllm_ascend.counts.count": 2})
        rev.seal()
        self.assertEqual(self.alias([9]), 1)
        self.assertEqual(original([5]), 5)
        rev.restore()
        self.assertIs(module.count, original_kernel)
        value = [7]
        self.assertEqual(self.layer(value), 1)
        self.assertEqual(value, [7])
        self.assertEqual(original([5]), 5)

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

    def test_tile_only_change_finds_unchanged_external_caller(self):
        self.triton.cdiv = lambda n, d: (n + d - 1) // d
        layer = ("from vllm_ascend.tools_joint import first\n"
                 "class Layer:\n    def forward(self, x):\n        first[(1,)](x, BLOCK=x[1])\n        return x[0]\n")
        self.install(layer, {"vllm_ascend/tools_joint.py": LOCAL_TILE})
        provider = sys.modules["vllm_ascend.tools_joint"]
        self.sites["model.provider.forward"] = Target(provider.Layer(), "forward", True)
        old = self.module.first
        (self.repo / "vllm_ascend/tools_joint.py").write_text(LOCAL_TILE.replace("128", "256"))
        rev = self.build(layer)
        self.assertEqual(set(self.current["spec"]["targets"]), set(self.sites))
        rev.install()
        self.assertIsNot(self.module.first, old)
        self.assertEqual(self.alias([5, 256]), 6)
        self.assertEqual(provider.Layer().forward([5]), 12)
        self.assertEqual(rev.stats()["joint"]["parameters"], {"vllm_ascend.tools_joint.first": {"BLOCK": 256}})
        rev.seal()
        rev.restore()
        self.assertIs(self.module.first, old)

    def test_local_tile_must_not_escape_or_be_reassigned(self):
        self.install(LOCAL_TILE)
        for extra in ("block = 64", "self.saved = block", "consume(block)"):
            target = LOCAL_TILE.replace("128", "256").replace("block = _BLOCK", "block = _BLOCK\n        " + extra)
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(target)

    def test_branch_local_tile_is_verified_only_on_a_real_launch(self):
        self.triton.cdiv = lambda n, d: (n + d - 1) // d
        before = LOCAL_TILE.replace("block = _BLOCK\n        first[",
                                    "if x:\n            block = _BLOCK\n            first[")
        self.install(before)
        rev = self.build(before.replace("128", "256"))
        rev.install()
        self.assertEqual(rev.stats()["joint"]["parameters"], {})
        self.assertEqual(self.alias([4]), 10)
        self.assertEqual(rev.stats()["joint"]["parameters"], {NAME + ".first": {"BLOCK": 256}})
        rev.seal()
        rev.restore()
        self.assertEqual(self.module._BLOCK, 128)

    @unittest.skipUnless(os.name == "posix", "private build permissions")
    def test_graph_observes_native_and_specialized_kernel_in_one_revision(self):
        self.triton.cdiv = lambda n, d: (n + d - 1) // d
        native = self.extension(before=LOCAL_TILE)
        target = native.split("class Layer:")[0] + LOCAL_TILE.replace("128", "256").replace(
            "return x[0]", "return launch(x[0])")
        parent = self.module.first
        with patch.object(live_extensions, "prepare", return_value=abs):
            rev = self.build(target, capture=True)
        rev.install()
        self.capture = True
        probe = rev.joint
        start = probe.capture_vector()
        self.assertEqual(self.alias([-4]), 6)
        probe.record(1, start, probe.capture_vector())
        self.assertEqual(probe.recordings["1"], {NAME + ".first": 1, NAME + ".launch": 1})
        self.assertEqual(probe.parameter_misses, 0)
        rev.seal()
        self.assertIs(self.module.launch, abs)
        self.assertEqual(self.module._BLOCK, 256)
        rev.restore()
        self.assertEqual(self.alias([-4]), -6)
        self.assertIs(self.module.first, parent)
        self.assertEqual(self.module._BLOCK, 128)
        self.assertFalse(hasattr(self.module, "launch"))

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

    def test_retire_kernel_and_retune_new_launch_in_one_revision(self):
        before = BASE.replace("import triton", "import triton\n_BLOCK = 128")
        before = before.replace("first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(before)
        original = self.module.first
        update = before.replace("first", "replacement").replace("128", "256")
        rev = self.build(update)
        rev.install()
        self.assertNotIn("first", vars(self.module))
        self.assertEqual(self.alias([3]), 8)
        stats = rev.stats()["joint"]
        self.assertEqual(stats["parameters"], {NAME + ".replacement": {"BLOCK": 256}})
        self.assertEqual(stats["parameter_misses"], 0)
        self.assertEqual(stats["launches"][NAME + ".replacement"], 1)
        rev.seal()
        rev.restore()
        self.assertIs(self.module.first, original)
        self.assertNotIn("replacement", vars(self.module))
        self.assertEqual(self.module._BLOCK, 128)
        self.assertEqual(self.alias([3]), 8)

    def _retune_group(self, split):
        pair = BASE.replace("import triton", "import triton\n_BLOCK = 128")
        for name in ("first", "second"):
            pair = pair.replace(f"{name}(x):", f"{name}(x, BLOCK):").replace(
                f"{name}[(1,)](x)", f"{name}[(1,)](x, BLOCK=_BLOCK)")
        fused = FUSED.replace("import triton", "import triton\n_BLOCK = 256").replace(
            "fused(x, bias):", "fused(x, bias, BLOCK):").replace(
            "fused[(1,)](x, 1)", "fused[(1,)](x, 1, BLOCK=_BLOCK)")
        self.install(fused if split else pair)
        old = self.module._BLOCK
        rev = self.build(pair if split else fused)
        rev.install()
        self.assertEqual(self.alias([3]), 8)
        stats = rev.stats()["joint"]
        names = ("first", "second") if split else ("fused",)
        expected = {NAME + "." + name: {"BLOCK": 128 if split else 256} for name in names}
        self.assertEqual(stats["parameters"], expected)
        self.assertEqual(stats["parameter_misses"], 0)
        self.assertEqual(stats["retired_calls"], 0)
        self.assertTrue(all(stats["launches"][key] == 1 for key in expected))
        rev.seal()
        rev.restore()
        self.assertEqual(self.module._BLOCK, old)
        self.assertEqual(self.alias([3]), 8)
        for name in names:
            self.assertNotIn(name, vars(self.module))

    def test_retune_and_split_kernel(self):
        self._retune_group(True)

    def test_retune_and_fuse_kernels(self):
        self._retune_group(False)

    def test_tile_replacement_must_retire_old_kernel_and_keep_parameter(self):
        before = BASE.replace("import triton", "import triton\n_BLOCK = 128")
        before = before.replace("first(x):", "first(x, BLOCK):").replace("first[(1,)](x)", "first[(1,)](x, BLOCK=_BLOCK)")
        self.install(before)
        update = before.replace("first", "replacement").replace("128", "256")
        for unsafe in (update.replace("BLOCK=", "WIDTH=").replace("x, BLOCK):", "x, WIDTH):"),
                       update + "\n@triton.jit\ndef first(x, BLOCK):\n    x[0] += 1\n"):
            with self.subTest(unsafe=unsafe), self.assertRaises(restart.NeedsRebuild) as ctx:
                self.plan(unsafe)
            self.assertEqual(ctx.exception.report["blockers"][0]["code"], "CONSTANT_DEPENDENCY")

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

    def test_threshold_is_a_python_dependency_not_a_triton_tile(self):
        before = BASE.replace("import triton", "import triton\n_MIN_ROWS = 2").replace(
            "first[(1,)](x)", "if len(x) >= _MIN_ROWS:\n            first[(1,)](x)")
        self.install(before)
        update = before.replace("_MIN_ROWS = 2", "_MIN_ROWS = 4")
        rev = self.build(update)
        self.assertEqual(self.alias([1, 2]), 4)
        rev.install()
        self.assertEqual(self.alias([1, 2]), 2)
        self.assertEqual(self.alias([1, 2, 3, 4]), 4)
        self.assertEqual(rev.joint.recipe["parameters"], {})
        self.assertFalse(rev.joint.recipe["jit"])
        rev.seal()
        rev.restore()
        self.assertEqual(self.alias([1, 2]), 4)
        for unsafe in (update.replace("first[(1,)]", "first[(_MIN_ROWS,)]"),
                       update.replace("+= 1", "+= _MIN_ROWS"),
                       update + "\nFROZEN = _MIN_ROWS\n"):
            with self.assertRaises(restart.NeedsRebuild):
                self.plan(unsafe)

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

    def test_qualified_override_reads_installed_companion_without_editing_it(self):
        from vllm_ascend_hotreload.managed import checkout

        package = self.src / "vllm"
        package.mkdir()
        (package / "__init__.py").write_text("")
        backend = package / "backend.py"
        data = b"import triton\n@triton.jit\ndef port(x): x[0] += 8\n"
        backend.write_bytes(data)
        name = "vllm.backend"
        parent = ModuleType("vllm")
        parent.__path__ = [str(package)]
        sys.modules["vllm"] = parent
        spec = importlib.util.spec_from_file_location(name, backend)
        parent.backend = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent.backend)
        source = "import triton\n@triton.jit\ndef native_port(x): x[0] += 3\n"
        target = ("from vllm import backend\nclass Layer:\n    def forward(self, x):\n"
                  "        backend.port[(1,)](x)\n        return x[0]\n")
        provider = "vllm_ascend/platform_impl.py"
        self.install(target, {provider: source})
        impl = sys.modules["vllm_ascend.platform_impl"]
        old = parent.backend.port = impl.native_port
        (self.repo / provider).write_bytes(source.replace("+= 3", "+= 7").encode())
        with patch.object(checkout, "_locate", return_value=package):
            rev = self.build(target)
        self.assertFalse((self.repo / "vllm").exists())
        self.assertEqual(backend.read_bytes(), data)
        rev.install()
        self.assertIs(parent.backend.port, impl.native_port)
        self.assertEqual(self.alias([1]), 8)
        rev.seal()
        rev.restore()
        self.assertIs(parent.backend.port, old)
        self.assertEqual(self.alias([1]), 4)
        backend.write_bytes(data + b"# drift\n")
        with self.assertRaisesRegex(ValueError, "installed dependency differs"):
            joint.inspect_modules(rev.joint.recipe)

    def test_worker_override_uses_live_provider_and_restores_upstream_alias(self):
        source = "import triton\n@triton.jit\ndef replacement(x): x[0] += 3\n"
        provider = "vllm_ascend/platform_impl.py"
        self.install(BASE, {provider: source})
        backend = sys.modules["vllm_ascend.platform_impl"]
        old = self.module.first = backend.replacement
        (self.repo / provider).write_text(source.replace("+= 3", "+= 7"), encoding="utf-8")
        rev = self.build(BASE)
        rev.install()
        self.assertIs(self.module.first, backend.replacement)
        self.assertIsNot(self.module.first, old)
        self.assertEqual(self.alias([3]), 20)
        self.assertEqual(rev.joint.launches["vllm_ascend.platform_impl.replacement"], 1)
        rev.seal()
        rev.restore()
        self.assertIs(self.module.first, old)
        self.assertEqual(self.alias([3]), 12)
        self.module.first = self.module.second
        with self.assertRaisesRegex(ValueError, "platform JIT override changed"):
            joint.inspect_modules(rev.joint.recipe)

    def test_module_attribute_rebinding_requires_actual_module_storage(self):
        before = (BASE + "\nfrom vllm_ascend import backend\n"
                  "backend.first = first\n")
        self.install(before, {"vllm_ascend/backend.py": "first = None\n"})
        target = before.replace("+= 1", "+= 7")
        backend = self.module.backend
        old = backend.first
        rev = self.build(target)
        self.assertTrue(rev.joint.recipe["module_stores"])
        rev.install()
        self.assertIs(backend.first, self.module.first)
        rev.seal()
        rev.restore()
        self.assertIs(backend.first, old)
        self.module.backend = SimpleNamespace(first=old)
        with self.assertRaisesRegex(ValueError, "framework module binding changed"):
            joint.inspect_modules(rev.joint.recipe)

    def test_dispatch_table_reloads_without_replaying_module_initialization(self):
        before = BASE + "\nOVERRIDES = {'vllm.backend.first': first}\n"
        self.install(before)
        registry = self.module.OVERRIDES
        old = registry["vllm.backend.first"]
        rev = self.build(before.replace("+= 1", "+= 4"))
        rev.install()
        self.assertIs(self.module.OVERRIDES, registry)
        self.assertIs(registry["vllm.backend.first"], self.module.first)
        self.assertEqual(self.alias([2]), 12)
        rev.seal()
        rev.restore()
        self.assertIs(registry["vllm.backend.first"], old)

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
        self.layer.late_cache = warm._compiled_cache
        rev.restore()
        self.assertIs(self.layer.late_cache, cache)
        self.assertIs(warm.kernel, old)
        self.assertIs(warm._compiled_cache, cache)
        self.assertEqual(set(cache), {"specialization"})
        self.assertIs(self.layer.between_prepare_and_install[0], old)
        self.assertEqual(warm._kernel_arg_names, ("before",))
        self.assertIs(self.layer.cache[0], old)
        self.assertIs(registry["list"][0], old)
        self.assertIs(self.layer.late[0], old)
        self.assertEqual(self.alias([3]), 8)

    def test_direct_launcher_tile_only_change_retires_candidate_and_skips_unrelated_kernel(self):
        before = """import triton
@triton.jit
def fused(x, tile):
    x[0] = (x[0] + tile) * 2
@triton.jit
def other(x):
    x[0] *= 2
class Layer:
    def forward(self, x):
        tile = 8
        fused[(1,)](x, tile)
        return x[0]
"""
        self.install(before)
        original, unrelated = self.module.fused, self.module.other
        rev = self.build(before.replace("tile = 8", "tile = 4"))
        rev.install()
        try:
            self.assertIsNot(self.module.fused, original)
            self.assertIs(self.module.other, unrelated)
            self.assertEqual(self.alias([2]), 12)
            self.assertEqual(rev.joint.launches[NAME + ".fused"], 1)
            rev.seal()
            self.assertEqual(self.alias([2]), 12)
        finally:
            rev.restore()
        self.assertIs(self.module.fused, original)
        self.assertEqual(self.alias([2]), 20)

    def test_registered_launcher_tile_only_change_uses_an_isolated_jit(self):
        before = """import triton
@triton.jit
def packed(x, tile):
    x[0] += tile
class Launcher:
    kernel = packed
    def __call__(self, x):
        tile = 8
        self.kernel[(1,)](x, tile)
REGISTERED = Launcher()
class Layer:
    def forward(self, x):
        REGISTERED(x)
        return x[0]
"""
        self.install(before)
        owner = self.module.REGISTERED
        original = owner.kernel
        self.sites["model._jit_launcher.__call__"] = Target(owner, "__call__", True)
        rev = self.build(before.replace("tile = 8", "tile = 4"))
        rev.install()
        try:
            self.assertIsNot(owner.kernel, original)
            self.assertEqual(self.alias([2]), 6)
            self.assertEqual(rev.joint.launches[NAME + ".packed"], 1)
            rev.seal()
            self.assertEqual(self.alias([2]), 6)
        finally:
            rev.restore()
        self.assertIs(owner.kernel, original)
        self.assertEqual(self.alias([2]), 10)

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

    def test_existing_holder_is_the_anchor_for_a_new_kernel_name(self):
        helper = "vllm.model_executor.warmup.jit_warmup_triton_helper"
        api = sys.modules[helper] = ModuleType(helper)
        api.VllmTritonJitKernel = type("Base", (), {})
        before = f"""import triton
from {helper} import VllmTritonJitKernel
@triton.jit
def baseline(x):
    x[0] += 1
class Prepared(VllmTritonJitKernel):
    kernel = baseline
    version = 1
    def __call__(self, x):
        self.kernel[(1,)](x)
launch = Prepared()
class Layer:
    def forward(self, x):
        launch(x)
        return x[0]
"""
        target = before.replace("baseline", "previously_unseen").replace("+= 1", "+= 6")
        self.install(before)
        m = self.module
        original, owner = m.baseline, m.launch
        owner._kernel_arg_names = ("old",)
        cache = owner._compiled_cache = {}
        for bad in (target.replace("version = 1", "version = 2"),
                    target.replace("kernel = previously_unseen", "kernel = None")):
            with self.assertRaises(restart.NeedsRebuild) as rejected:
                self.plan(bad)
            self.assertEqual(rejected.exception.report["blockers"][0]["code"], "STRUCTURAL_CHANGE")
        for field, value in (("_warming", True), ("kernel", original), ("_compiled_cache", {"k": object()})):
            with self.subTest(field=field), patch.object(owner, field, value, create=True):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.build(target)
                self.assertIs(m.baseline, original)
                self.assertNotIn("previously_unseen", vars(m))
        rev = self.build(target)
        rev.install()
        self.assertNotIn("baseline", vars(m))
        self.assertIs(m.launch, owner)
        self.assertIs(owner.kernel, m.previously_unseen)
        self.assertIsNot(owner._compiled_cache, cache)
        self.assertEqual(owner._kernel_arg_names, ("x",))
        self.assertEqual(self.alias([2]), 8)
        self.assertEqual(rev.joint.launches[NAME + ".previously_unseen"], 1)
        rev.seal()
        self.layer.saved = m.previously_unseen
        rev.restore()
        self.assertNotIn("previously_unseen", vars(m))
        self.assertIs(self.layer.saved, original)
        self.assertIs(owner.kernel, original)
        self.assertIs(owner._compiled_cache, cache)
        self.assertEqual(owner._kernel_arg_names, ("old",))
        self.assertEqual(self.alias([2]), 3)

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

"""An index is a hint over bytecode, never an authority on live object ownership."""
import ast
import gc
import sys
import unittest
from types import ModuleType, SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from weakref import ref

from vllm_ascend_hotreload.live.dependencies import DependencyIndex
from vllm_ascend_hotreload.managed.source import joint_jit


class DependencyTests(unittest.TestCase):
    def test_offline_census_uses_the_real_planner_without_importing_the_checkout(self):
        from tools.triton_coverage import census

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "vllm_ascend"
            root.mkdir()
            source = root / "sample.py"
            text = """import triton
raise AssertionError('must not import')
@triton.jit
def inc(x): x[0] += 1
@triton.jit
def unused(x): x[0] += 2
def launch(x):
    inc[(1,)](x)
"""
            source.write_bytes(text.encode())
            ok, unused = list(census(root, check_plans=True))
            self.assertEqual(ok["joint_plan"], "PLANNED")
            self.assertEqual(ok["planned_launchers"], "vllm_ascend.sample.inc")
            self.assertEqual(unused["joint_plan"], "NO_LAUNCHER")
            self.assertEqual(source.read_bytes(), text.encode())

    def test_offline_passive_registry_does_not_count_as_a_launch(self):
        from tools.triton_coverage import census

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "vllm_ascend"
            root.mkdir()
            (root / "triton_ops.py").write_bytes(
                b"import triton\n@triton.jit\ndef kernel(x): x[0] += 1\n"
                b"def launch(x): kernel[(1,)](x)\n")
            (root / "platform.py").write_bytes(
                b"from vllm_ascend.triton_ops import kernel as local\n"
                b"overrides = {'vllm.example.kernel': local}\n")
            row, = census(root, check_plans=True)
            self.assertEqual(row["joint_plan"], "PLANNED")
            self.assertEqual(row["planned_launchers"], "vllm_ascend.triton_ops.kernel")
            src = root / "triton_ops.py"
            original = src.read_bytes()
            src.write_bytes(original.split(b"def launch")[0])
            missing, = census(root, check_plans=True)
            self.assertEqual(missing["joint_plan"], "NO_LAUNCHER")
            self.assertEqual(missing["next_check"], "LOOKUP_LIVE_CONSUMERS")
            self.assertIn("registry['vllm.example.kernel']", missing["binding_sites"])
            src.write_bytes(original)
            with (root / "platform.py").open("ab") as f:
                f.write(b"compiled = prepare(overrides)\n")
            row, = census(root, check_plans=True)
            self.assertEqual(row["joint_plan"], "INITIALIZER_DEPENDENCY")
            self.assertEqual(row["next_check"], "CHECK_STARTUP_BINDINGS")
            self.assertEqual(row["binding_sites"], "vllm_ascend/platform.py:2 registry['vllm.example.kernel']")

    def test_launcher_alias_is_passive_but_a_module_call_is_not(self):
        from vllm_ascend_hotreload.managed import changes, restart
        template = """import triton
@triton.jit
def op(x):
    x[0] += 1
def launcher(x):
    def grid(meta):
        return (1,)
    op[grid](x)
selected = launcher
"""
        def resolve(text):
            data = text.encode()
            return changes.analyze_group(restart.Snapshot("base", (
                restart.File("vllm_ascend/ops.py", data, data.replace(b"+= 1", b"+= 9")),)))
        entries, bundle = resolve(template)
        self.assertEqual([e.qualname for e, _ in entries], ["launcher"])
        self.assertEqual(bundle["launches"], ["vllm_ascend.ops.op"])
        with self.assertRaises(restart.NeedsRebuild):
            resolve(template + "initial = selected([0])\n")

    def test_triton_grid_lambdas_are_scoped_to_launches(self):
        from vllm_ascend_hotreload.managed.source import _validate_method, Rejected
        src = "def call(x):\n    grid = lambda meta: (1,)\n    kernel[grid](x)"
        _validate_method(ast.parse(src).body[0], "vllm_ascend.sample", "call")
        with self.assertRaises(Rejected):
            _validate_method(ast.parse(src + "\n    return grid").body[0], "vllm_ascend.sample", "call")

    def test_triton_named_defaults_reject_unsafe_indexing(self):
        from vllm_ascend_hotreload.managed.jit_config import named_default
        node = ast.parse("_SECTIONS[1]", mode="eval").body
        self.assertTrue(named_default(node, {"_SECTIONS": (1, 2)}))
        for value in ((1,), [1, 2], (1, object())):
            self.assertFalse(named_default(node, {"_SECTIONS": value}))
        self.assertFalse(named_default(ast.parse("lookup()[1]", mode="eval").body, {}))

    def test_changed_code_and_late_imports_invalidate_reverse_edges(self):
        index = DependencyIndex()
        mod = ModuleType("vllm_ascend.kernels")
        other = ModuleType("vllm_ascend.launch")
        mod.helper = object()
        exec("def inner(x): return helper(x)\ndef noop(x): return x", vars(mod))
        mod.inline = SimpleNamespace(fn=mod.inner)
        del mod.inner
        with patch.dict(sys.modules, {mod.__name__: mod}):
            symbol = ["vllm_ascend.kernels.helper"]
            self.assertEqual(index.consumers(symbol), ["vllm_ascend.kernels.inline"])
            sys.modules[other.__name__] = other
            other.impl = mod.inline
            exec("def launch(x): return impl(x)", vars(other))
            self.assertEqual(index.consumers(symbol), ["vllm_ascend.kernels.inline", "vllm_ascend.launch.launch"])
            self.assertGreater(index.hits, 0)
            old = mod.inline.fn.__code__
            mod.inline.fn.__code__ = mod.noop.__code__
            self.assertEqual(index.consumers(symbol), [])
            mod.inline.fn.__code__ = old
            other.impl = None
            self.assertEqual(index.consumers(symbol), ["vllm_ascend.kernels.inline"])

    def test_disagreeing_workers_cannot_publish_a_platform_override(self):
        from vllm_ascend_hotreload.managed.source import joined_targets, worker_targets
        one = {"matches": ["vllm.runner.Layer.forward"], "jit_aliases": {
            "vllm.runner.op": "vllm_ascend.device.op"}}
        self.assertEqual(worker_targets([one, {**one, "jit_aliases": {}}])["code"], "OWNER_MISMATCH")
        joined = joined_targets({"matches": []}, worker_targets([one, one]))
        self.assertEqual(joined["jit_aliases"], one["jit_aliases"])

    def test_cache_is_bounded_and_never_pins_old_code(self):
        index = DependencyIndex(capacity=2, max_edges=4)
        for name in ("foo", "bar", "baz"):
            code = compile(name + " + var", "<trial>", "eval")
            index.names(code, "test", lambda c: c.co_names)
        self.assertEqual(index.edges, 4)
        previous = ref(code)
        del code
        gc.collect()
        self.assertIsNone(previous())
        code = compile("a+b+c+d+e", "<trial>", "eval")
        self.assertEqual(len(index.names(code, "test", lambda c: c.co_names)), 5)
        self.assertLessEqual(index.edges, 4)

    def test_named_configs_and_tuning_domains_are_checked_before_execution(self):
        def fn(configs):
            text = ("@triton.heuristics({'A': lambda args: max(16, triton.next_power_of_2(args['x']))})\n"
                    "@triton.heuristics({'B': lambda args: args['x'] is not None})\n"
                    "@triton.autotune(configs=" + configs + ", key=['x'])\n"
                    "@triton.jit(do_not_specialize_on_alignment=['x'])\ndef kernel(x): pass")
            return ast.parse(text).body[0]

        comp = fn("[triton.Config({'BLOCK': b}, num_warps=w) for b in SIZES for w in [1, 2, 4]]")
        self.assertTrue(joint_jit(comp))
        self.assertTrue(joint_jit(comp, {"SIZES": [32, 64]}))
        self.assertFalse(joint_jit(comp, {"SIZES": list(range(100))}))
        self.assertFalse(joint_jit(comp, {"SIZES": iter([32])}))
        self.assertFalse(joint_jit(fn("load_configs()")))
        self.assertFalse(joint_jit(fn("[triton.Config({}, num_warps=load())]")))
        cfg = fn("CONFIGS")
        env = {"triton": SimpleNamespace(Config=SimpleNamespace), "CONFIGS": [SimpleNamespace()]}
        self.assertTrue(joint_jit(cfg, env))
        env["CONFIGS"].append(object())
        self.assertFalse(joint_jit(cfg, env))

"""CPU checks for discovery of unchanged Python launchers over edited JIT globals."""
import sys
import unittest
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import patch

from tests import test_runtime_discovery as runtime
from tests.test_joint_revision import Kernel
from tests.test_restart_equivalence import NAME, snapshot
from vllm_ascend_hotreload.live import discovery, jit_scope
from vllm_ascend_hotreload.managed import changes, definition_plan

SOURCE = runtime.BASE + """
import triton

@triton.jit
def first(x):
    x[0] += 1

@triton.jit
def second(x):
    x[0] += 2

def launch(x, primary):
    if primary:
        first[(1,)](x)
    else:
        second[(1,)](x)
    return x[0]
"""


def _unexpected(*args, **kwargs):
    raise AssertionError("discovery must not warm up, launch or invoke arbitrary accessors")


@contextmanager
def _replace(obj, name, new):
    # Function slots such as __code__ cannot be deleted by patch.object.
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _OpaqueDict(dict):
    values = __len__ = __bool__ = _unexpected


class JitScope(unittest.TestCase):
    def setUp(self):
        report = self.report = runtime.Report()
        self.addCleanup(report.doCleanups)
        report.setUp()
        report.npu.is_initialized = lambda: False
        triton = sys.modules["triton"] = ModuleType("triton")
        jit = sys.modules["triton.runtime.jit"] = ModuleType("triton.runtime.jit")
        triton.jit = jit.JITFunction = Kernel
        report.path.write_bytes(SOURCE.encode())
        spec = spec_from_file_location(NAME, report.path)
        self.mod = report.module = sys.modules[NAME] = module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        report.runner = self.mod.Runner()
        for instance in (self.mod.first, self.mod.second):
            instance.device_caches = defaultdict(_unexpected)
        # Freeze a real two-slot edit. Neither the launcher nor its ABI changes.
        after = SOURCE.replace("+= 1", "+= 4").replace("+= 2", "+= 5")
        edits, bundle = changes.analyze_group(snapshot(SOURCE, after))
        (edit, info), = edits
        self.assertEqual(edit.before, edit.after)
        definitions = bundle["modules"][NAME]["definitions"]
        self.identity = report.identity = dict(
            edit.identity(), file_hash=info["base"], dependencies=info["dependencies"],
            jit_entry=True, jit_slots={key: definitions[key]["before"] for key in ("first", "second")},
        )

    def bindings(self, **override):
        return jit_scope.bindings(self.mod, self.identity | override)

    def test_cross_module_verified_global_and_local_imports(self):
        from vllm_ascend_hotreload.live.dependencies import index

        name = "vllm_ascend.launch_other"
        path = self.report.root / "launch_other.py"
        path.write_text(
            f"from {NAME} import first as selected\n"
            "def launch(x):\n    selected[(1,)](x)\n"
            f"def local(x):\n    from {NAME} import first as picked\n    picked[(1,)](x)\n"
            f"def shadow(x):\n    from {NAME} import first as picked\n"
            "    picked = selected\n    picked[(1,)](x)\n",
            encoding="utf-8",
        )
        spec = spec_from_file_location(name, path)
        other = sys.modules[name] = module_from_spec(spec)
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(other)
        origin = NAME + ".first"
        consumers = index.consumers([origin], aliases_out={})
        self.assertIn(name + ".local", consumers)
        stamp = self.identity["jit_slots"]["first"]

        def bind(entry, slot):
            identity = {"module": name, "qualname": entry, "jit_entry": True,
                        "jit_slots": {slot: stamp}, "jit_origins": {slot: origin}}
            return jit_scope.bindings(other, identity)

        self.assertTrue(bind("launch", "selected"))
        self.assertTrue(bind("local", origin))
        self.assertFalse(bind("shadow", origin))
        self.assertFalse(bind("launch", origin))
        with _replace(other, "selected", self.mod.second):
            self.assertFalse(bind("launch", "selected"))
        with _replace(self.mod, "first", self.mod.second):
            self.assertFalse(bind("local", origin))
            self.assertFalse(bind("launch", "selected"))

    def worker(self, **kwargs):
        sites, result = self.report.lookup(**kwargs)
        self.assertTrue(sites, result)
        return result["process"]

    def host(self, roots=(), role="api"):
        host = discovery.process(role, self.identity, roots)
        host["pid"] += 1  # Separate host, no Worker in the same process.
        return host

    def caller(self):
        # The alias name is neither a direct from-import nor the launcher name.
        name = "vllm_ascend.user_of_kernel"
        path = self.report.root / "consumer.py"
        path.write_text(
            f"from {NAME} import launch\n"
            "relocated = launch\n"
            "def caller(x):\n    return relocated(x, True)\n"
            "def qualified(x):\n    return provider.launch(x, True)\n"
            "def indirect(x):\n    return getattr(provider, 'launch')(x, True)\n"
            "def unrelated(x):\n    return x\n",
            encoding="utf-8",
        )
        spec = spec_from_file_location(name, path)
        other = sys.modules[name] = module_from_spec(spec)
        spec.loader.exec_module(other)
        other.provider = self.mod
        return other

    def test_foreign_saved_qualified_and_kernel_references(self):
        consumer = self.caller()
        worker = self.worker(graphs=True)
        for ref in (consumer.qualified, consumer.indirect, self.mod.first, self.mod.second.run,
                    partial(self.mod.first.run, grid=(1,))):
            with self.subTest(ref=ref):
                host = self.host([("api", SimpleNamespace(callback=ref))])
                self.assertTrue(host.get("operator_user"), host)
                self.assertTrue(definition_plan._foreign_dependency([worker, host], "worker"))
        unrelated = Kernel(self.mod.launch)
        host = self.host([("api", SimpleNamespace(callback=unrelated.run))])
        self.assertFalse(definition_plan._foreign_dependency([worker, host], "worker"))

    def test_cache_shape_and_counts_have_no_side_effects(self):
        inner = defaultdict(_unexpected, {"small": object(), "large": object()})
        outer = defaultdict(_unexpected, {0: (inner, object()), 1: ({"cold": None},)})
        self.assertEqual(jit_scope._specializations({}), 0)
        self.assertEqual(jit_scope._specializations(outer), 3)
        self.assertEqual(tuple(outer), (0, 1))
        self.assertEqual(tuple(inner), ("small", "large"))
        for cache in (None, [], _OpaqueDict(), {0: ()}, {0: [{}]}, {0: (None,)},
                      {0: (_OpaqueDict(),)}, {0: ({},), 1: "bad"}):
            with self.subTest(kind=type(cache)):
                self.assertIsNone(jit_scope._specializations(cache))

    def test_inventory_never_populates_caches_or_resolves_lazy_fields(self):
        first = self.mod.first
        with patch.object(Kernel, "run", _unexpected):
            self.worker(graphs=True)
            self.host()
            self.assertFalse(first.device_caches)
            self.assertFalse(self.mod.second.device_caches)
        del first.device_caches
        with patch.object(Kernel, "device_caches", property(_unexpected), create=True):
            self.assertIsNone(self.bindings())
        jit = sys.modules["triton.runtime.jit"]
        del jit.JITFunction
        jit.__getattr__ = _unexpected
        self.assertIsNone(self.bindings())

    def test_frozen_owner_and_guard_allow_only_population_changes(self):
        first = self.mod.first
        counts, guard = self.bindings()
        self.assertEqual(counts, {"first": 0, "second": 0})
        cold = self.worker(graphs=True)
        self.assertEqual((cold["scope_basis"], cold["level"]), ("live_jit_binding", "L2"))
        self.assertEqual(cold["jit_specializations"], counts)
        self.assertEqual(self.worker(graphs=False)["level"], "L0")
        self.assertFalse(self.report.lookup(graphs=True, compiled=True)[0])
        first.device_caches[0] = ({"a": object()}, None)
        first.device_caches[1] = ({"b": object()}, None)
        self.assertEqual(self.bindings(), ({"first": 2, "second": 0}, guard))
        self.assertEqual(self.worker(graphs=True)["guard"], cold["guard"])
        programs = first.device_caches[0][0]
        programs["another_shape"] = object()
        self.assertEqual(self.bindings(), ({"first": 3, "second": 0}, guard))
        self.assertEqual(self.worker(graphs=True)["guard"], cold["guard"])
        programs.clear()
        self.assertEqual(self.bindings(), ({"first": 1, "second": 0}, guard))
        self.assertEqual(self.worker(graphs=True)["guard"], cold["guard"])
        # Equivalent source and names cannot hide a resource swap between fences.
        body = first.fn
        clone = FunctionType(body.__code__, vars(self.mod), body.__name__)
        replacement = Kernel(body)
        replacement.device_caches = first.device_caches
        for obj, name, new in (
            (self.mod, "first", replacement), (first, "fn", clone),
            (body, "__code__", body.__code__.replace()), (first, "device_caches", dict(first.device_caches)),
        ):
            with self.subTest(field=name), _replace(obj, name, new):
                self.assertNotEqual(self.bindings()[1], guard)
                self.assertNotEqual(self.worker(graphs=True)["guard"], cold["guard"])
        self.assertEqual(self.bindings()[1], guard)

    def test_launcher_and_each_direct_slot_must_match(self):
        mod, first = self.mod, self.mod.first
        self.assertIsNone(self.bindings(jit_slots={}))
        self.assertIsNone(self.bindings(jit_entry=False))
        self.assertIsNone(jit_scope.bindings(SimpleNamespace(**vars(mod)), self.identity))
        slots = self.identity["jit_slots"]
        self.assertIsNone(self.bindings(jit_slots={**slots, "first": "0" * 64}))
        with patch.object(mod, "other", first, create=True):
            self.assertIsNone(self.bindings(jit_slots={"other": slots["first"]}))
        for fn in (mod.launch, first.fn):
            for field, value in (("__qualname__", "different"), ("__module__", "elsewhere"),
                                 ("__code__", mod.Runner.my_custom_function.__code__)):
                with self.subTest(fn=fn, field=field), _replace(fn, field, value):
                    self.assertIsNone(self.bindings())
        for obj, field, value in (
            (mod, "launch", FunctionType(mod.launch.__code__, vars(mod).copy())),
            (first, "fn", FunctionType(first.fn.__code__, vars(mod).copy())),
            (mod, "first", mod.second), (mod, "second", None),
            (first, "device_caches", _OpaqueDict()), (first, "run", _unexpected),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertIsNone(self.bindings())
        class AlmostKernel(Kernel):
            device_caches = property(_unexpected)
        with patch.object(mod, "first", AlmostKernel(first.fn)):
            self.assertIsNone(self.bindings())
        with patch.dict(sys.modules, {"triton.runtime.jit": None}):
            self.assertIsNone(self.bindings())
            self.assertIsNone(sys.modules["triton.runtime.jit"])

    def test_changed_imports_and_transitive_aliases_affect_guard(self):
        original = self.worker(graphs=True)["guard"]
        consumer = self.caller()
        aliases, saved = jit_scope.aliases(discovery.Inventory([], NAME), NAME, "launch")
        self.assertFalse(saved)
        for owner, field in ((self.mod, "launch"), (consumer, "relocated"), (consumer, "caller")):
            fn = vars(owner)[field]
            self.assertIn((owner.__name__, field, id(fn), id(fn.__code__)), aliases)
        self.assertFalse(any(row[1] == "unrelated" for row in aliases))
        current = self.worker(graphs=True)["guard"]
        self.assertNotEqual(current, original)
        with patch.object(consumer, "relocated", consumer.unrelated):
            self.assertNotEqual(self.worker(graphs=True)["guard"], current)
        with _replace(consumer.caller, "__code__", consumer.caller.__code__.replace()):
            self.assertNotEqual(self.worker(graphs=True)["guard"], current)
        self.assertEqual(self.worker(graphs=True)["guard"], current)
        for fn, expected in ((consumer.caller, True), (partial(consumer.caller, 0), True),
                             (consumer.unrelated, False)):
            roots = [("api", SimpleNamespace(callback=fn))]
            _, saved = jit_scope.aliases(discovery.Inventory(roots, NAME), NAME, "launch")
            self.assertEqual(saved, expected)

    def _load_single(self, source):
        from vllm_ascend_hotreload.managed.source import _tree_hash, _installed_node
        self.report.path.write_bytes(source.encode())
        spec = spec_from_file_location(NAME, self.report.path)
        self.mod = self.report.module = sys.modules[NAME] = module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        inner = self.mod.first
        while type(inner) is not Kernel:
            inner = inner.fn
        inner.device_caches = defaultdict(_unexpected)
        self.identity["jit_slots"] = {"first": _tree_hash(_installed_node(inner.fn))}
        return inner

    def test_unchanged_launcher_reads_live_warmup_kernel(self):
        helper = "vllm.model_executor.warmup.jit_warmup_triton_helper"
        api = sys.modules[helper] = ModuleType(helper)
        api.VllmTritonJitKernel = type("Base", (), {})
        src = SOURCE.split("def launch(")[0] + f"""
from {helper} import VllmTritonJitKernel
class Held(VllmTritonJitKernel):
    kernel = first
    def __call__(self, x):
        self.kernel[(1,)](x)

saved = Held()
saved._compiled_cache = {{}}
def launch(x):
    return saved(x)
"""
        inner = self._load_single(src)
        owner = self.mod.saved
        counts, guard = self.bindings()
        self.assertEqual(counts, {"first": 0})
        self.assertIn(id(owner), jit_scope.references(guard))
        self.assertIn(id(inner), jit_scope.references(guard))
        with patch.object(owner, "_compiled_cache", {}):
            self.assertNotEqual(self.bindings()[1], guard)
        for key, value in (("_warming", True), ("_warming_compile_key", (1,)),
                           ("_compiled_cache", {4: object()}), ("kernel", self.mod.second)):
            with self.subTest(field=key), patch.object(owner, key, value, create=True):
                self.assertIsNone(self.bindings())
        with patch.object(self.mod.Held, "kernel", property(_unexpected)):
            self.assertIsNone(self.bindings())
        with patch.object(self.mod.Held, "__call__", self.mod.launch):
            self.assertIsNone(self.bindings())
        with patch.object(api, "VllmTritonJitKernel", type("Base", (), {})):
            self.assertIsNone(self.bindings())
        host = discovery.Inventory([("api", SimpleNamespace(cb=owner))], NAME)
        self.assertTrue(jit_scope.aliases(host, NAME, "launch", counts, guard)[1])
        self.assertFalse(inner.device_caches)

    def test_loaded_tuner_and_heuristics_keep_private_jit_identity(self):
        class Tuner(Kernel):
            def __init__(self, fn):
                super().__init__(fn)
                self.cache = {}

        class Rules(Kernel):
            pass

        api = sys.modules["triton.runtime.autotuner"] = ModuleType("triton.runtime.autotuner")
        api.Autotuner, api.Heuristics = Tuner, Rules
        triton = sys.modules["triton"]
        triton.heuristics = lambda rules: Rules
        triton.autotune = lambda **kw: Tuner
        triton.Config = lambda d: d
        src = SOURCE.replace("@triton.jit\ndef first", """@triton.heuristics({"USE": lambda a: a["x"] is not None})
@triton.autotune(configs=[triton.Config({"BLOCK": 128})], key=["x"])
@triton.jit
def first""")
        inner = self._load_single(src)
        tuner = self.mod.first.fn
        counts, guard = self.bindings()
        tuner.cache["warm"] = object()
        self.assertEqual(self.bindings(), (counts, guard))
        inner.device_caches[0] = ({"program": object()},)
        self.assertEqual(self.bindings(), ({"first": 1}, guard))
        with patch.object(tuner, "cache", {}):
            self.assertNotEqual(self.bindings()[1], guard)
        with patch.object(tuner, "fn", self.mod.second):
            self.assertIsNone(self.bindings())
        with patch.object(tuner, "run", _unexpected):
            self.assertIsNone(self.bindings())
        with patch.object(api, "Autotuner", None):
            self.assertIsNone(self.bindings())
        host = discovery.Inventory([("api", SimpleNamespace(cb=tuner.run))], NAME)
        self.assertTrue(jit_scope.aliases(host, NAME, "launch", counts, guard)[1])

    def test_foreign_host_needs_idle_device_matching_entry_and_no_saved_user(self):
        consumer = self.caller()
        worker = self.worker(graphs=True)
        for role in ("api", "engine"):
            idle = self.host(role=role)
            self.assertEqual(idle["jit_entry"], worker["jit_entry"])
            self.assertFalse(definition_plan._foreign_dependency([worker, idle], "worker"))
            for callback, blocked in ((consumer.caller, True), (consumer.unrelated, False)):
                host = self.host([(role, SimpleNamespace(callback=callback))], role)
                self.assertEqual(definition_plan._foreign_dependency([worker, host], "worker"), blocked)
            for change in ({"jit_entry": "other.launch"}, {"device_uninitialized": False},
                           {"pid": worker["pid"]}, {"incomplete": True}):
                self.assertTrue(definition_plan._foreign_dependency([worker, idle | change], "worker"))
        self.mod.second.device_caches[0] = ({"program": object()},)
        host = self.host()
        self.assertEqual(host["jit_specializations"]["second"], 1)
        self.assertTrue(host["operator_user"])
        self.assertTrue(definition_plan._foreign_dependency([worker, host], "worker"))

    def test_initialized_foreign_host_needs_all_devices_idle(self):
        self.caller()
        worker = self.worker(graphs=True)
        npu = self.report.npu
        npu.is_initialized = lambda: True
        npu.device_count = lambda: 2
        memory = [0, 0]
        npu.memory_allocated = memory.__getitem__
        self.assertFalse(definition_plan._foreign_dependency([worker, self.host()], "worker"))
        memory[1] = 4
        self.assertTrue(definition_plan._foreign_dependency([worker, self.host()], "worker"))
        memory[1] = 0

        class Owner:
            def dispatch(self, value):
                return self.relocated(value)

        owner = Owner()
        host = self.host([("api", owner)])
        self.assertTrue(host["operator_user"])
        self.assertTrue(definition_plan._foreign_dependency([worker, host], "worker"))

    def test_failed_slot_verification_cannot_fall_back_to_import_only(self):
        self.report._import_function("launch")
        worker = self.worker(graphs=True)
        for cache in ((), _OpaqueDict(), {0: ({},), 1: (None,)}, {0: (_OpaqueDict(),)}):
            with self.subTest(cache=cache), patch.object(self.mod.first, "device_caches", cache):
                self.assertIsNone(self.bindings())
                sites, report = self.report.lookup(graphs=True)
                self.assertFalse(sites)
                for process in (report["process"], self.host(role="api"), self.host(role="engine")):
                    with self.subTest(role=process["role"]):
                        self.assertTrue(process["incomplete"])
                        self.assertIn({"reason": "UNVERIFIED_JIT_BINDING"}, process["diagnostics"])
                        self.assertNotIn("jit_entry", process)
                        if process["role"] != "worker":
                            self.assertTrue(definition_plan._foreign_dependency([worker, process], "worker"))

"""Discovery is driven by the edited symbol, not the legacy /sites catalogue."""
import asyncio
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from tests.test_restart_equivalence import NAME, PATH, snapshot
from vllm_ascend_hotreload.live import discovery
from vllm_ascend_hotreload.live.definitions import Definitions
from vllm_ascend_hotreload.live.family import definition_site
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.live.sites import discover
from vllm_ascend_hotreload.managed import definition_plan, restart, source


BASE = """\
class Model:
    def named_modules(self, remove_duplicate=False):
        yield '', self
    def forward(self, x):
        return self.hidden_piece(x)
    def hidden_piece(self, x):
        return x * 2

class Helper:
    def adjust(self, x):
        return x + 4

class Runner:
    def __init__(self):
        self.model = Model()
        self.callback = self.my_custom_function
        self.helper = Helper()
        self.loop = self
    @property
    def poison(self):
        raise AssertionError('do not evaluate properties')
    def get_model(self):
        return self.model
    def execute_model(self, x):
        return self.callback(x) + self.helper.adjust(x)
    def my_custom_function(self, x):
        return x + 3
"""


class OptionalProfile:
    """Inherited vLLM capture setup lives in a different file from the backend."""
    def capture_model(self, profile_only=False):
        if self.capture_decoder:
            self.cudagraph_manager.capture()
            if self.adaptive_verification is not None and not profile_only:
                self.profile_adaptive_verification()

    def profile_adaptive_verification(self):
        self.execute_model(1)


class TemporaryCapture:
    def capture_model(self):
        if self.scratch is not None:
            self.execute_model(1)
        self.scratch = None


class Report(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / PATH
        self.path.parent.mkdir()
        ctx = patch.dict(sys.modules)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.npu = types.SimpleNamespace(is_current_stream_capturing=lambda: False)
        sys.modules["torch"] = types.SimpleNamespace(npu=self.npu)

    def load(self, before=BASE, after=None):
        if after is None:
            after = before.replace("x + 3", "x + 7")
        self.path.write_bytes(before.encode())
        spec = importlib.util.spec_from_file_location(NAME, self.path)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = self.module
        spec.loader.exec_module(self.module)
        self.runner = self.module.Runner()
        self.delta = snapshot(before, after)
        (self.edit, info), = restart.analyze(self.delta)
        self.identity = {**self.edit.identity(), "file_hash": info["base"], "dependencies": info["dependencies"]}

    def lookup(self, **options):
        return discovery.discover_definition(self.runner, self.identity, **options)

    def change(self, sites):
        keys = sorted(sites)
        plan = Plan("python", definition_site(keys, self.delta.id), "a"*64, ("L0",), (), False, tuple(keys))
        factory = source.method_factory(self.identity, self.edit.source)
        return Definitions(plan, sites, dict.fromkeys(keys, factory))

    def test_dotted_forward_context_layers_are_model_roots_without_duplicate_sites(self):
        self.load(BASE, BASE.replace("x + 4", "x + 8"))
        del self.runner.helper
        layer = self.module.Model()
        layer.plan = self.module.Helper()
        context = {"model.layers.0.attn": layer, "model.layers.1.attn": self.runner.model}
        config = self.runner.compilation_config = types.SimpleNamespace(static_forward_context=context)
        self.runner.vllm_config = types.SimpleNamespace(compilation_config=config)
        sites, report = self.lookup(graphs=True)
        self.assertEqual(len(sites), 1, report)
        label, target = next(iter(sites.items()))
        self.assertTrue(label.startswith("model._ctx_") and label.endswith(".plan.adjust"))
        self.assertIs(target.owner, layer.plan)
        self.assertTrue(target.in_model)
        self.assertEqual(report["process"]["level"], "L2")
        inventory = discovery.Inventory.worker(self.runner, NAME)
        self.assertIs(inventory.owners["model"], self.runner.model)
        member = types.SimpleNamespace(site=label, target=target)
        discovery.check_owners(self.runner, None, [member])
        layer.plan = self.module.Helper()
        with self.assertRaisesRegex(ValueError, "owner replaced"):
            discovery.check_owners(self.runner, None, [member])

    def test_registered_warmup_singleton_tracks_live_launch_and_rollback(self):
        before = BASE + """
class Launcher:
    def __call__(self, x):
        tile = 1024
        return x // tile
LAUNCH = Launcher()
"""
        self.load(before, before.replace("tile = 1024", "tile = 512"))
        owner = self.module.LAUNCH
        self.assertFalse(self.lookup(graphs=True)[0])
        name = "vllm.model_executor.warmup.jit_warmup"
        sys.modules[name] = types.SimpleNamespace(JitWarmupRegistry=types.SimpleNamespace)
        sys.modules[name + "_triton_helper"] = types.SimpleNamespace(VllmTritonJitKernel=self.module.Launcher)
        table = {owner: [((), {})]}
        self.runner.vllm_config = config = object()
        registry = self.runner.jit_warmup_registry = types.SimpleNamespace(vllm_config=config, _registrations=table)
        owner._compiled_cache = {}
        sites, report = self.lookup(graphs=True)
        self.assertEqual(len(sites), 1, report)
        label, target = next(iter(sites.items()))
        self.assertTrue(label.startswith("model._jit_") and label.endswith(".__call__"))
        self.assertTrue(target.in_model)
        self.assertEqual(report["process"]["level"], "L2")
        change = self.change(sites)
        change.install()
        try:
            self.assertEqual(owner(1024), 2)
            self.assertEqual(change.calls, 1)
            discovery.check_owners(self.runner, None, change.members)
            registry._registrations = {}
            with self.assertRaisesRegex(ValueError, "owner replaced"):
                discovery.check_owners(self.runner, None, change.members)
        finally:
            registry._registrations = table
            change.restore()
        self.assertEqual(owner(1024), 1)
        self.module.LAUNCH = self.module.Launcher()
        self.assertFalse(self.lookup(graphs=True)[0])
        self.module.LAUNCH = owner
        for attr, value in (("_warming", True), ("_compiled_cache", {1: object()})):
            with patch.object(owner, attr, value, create=True):
                self.assertFalse(self.lookup(graphs=True)[0])
        registry.vllm_config = object()
        self.assertFalse(self.lookup(graphs=True)[0])
        registry.vllm_config = self.runner.vllm_config = None
        self.assertFalse(self.lookup(graphs=True)[0])

    def test_classmethod_updates_cached_class_and_instance_dispatch(self):
        before = BASE.replace("    def adjust(self, x):", "    @classmethod\n    def adjust(cls, x):")
        self.load(before, before.replace("x + 4", "x + 9"))
        self.runner.other = self.module.Helper()
        self.runner.adjust_alias = self.module.Helper.adjust
        previous = self.runner.other.adjust
        sites, report = self.lookup()
        self.assertEqual(len(sites), 1, report)
        revision = self.change(sites)
        revision.install()
        self.assertEqual(self.runner.adjust_alias(1), 10)
        self.assertEqual(previous(1), 10)
        self.assertEqual(revision.stats()["member_calls"], [2])
        revision.seal()
        self.assertIs(previous.__func__, self.runner.other.adjust.__func__)
        self.assertEqual(self.module.Helper.adjust(1), 10)
        revision.restore()
        self.assertEqual(previous(1), 5)

    def test_shared_class_binding_preserves_model_scope_without_duplicate_probes(self):
        before = BASE.replace("    def adjust(self, x):", "    @classmethod\n    def adjust(cls, x):")
        self.load(before, before.replace("x + 4", "x + 6"))
        self.runner.model.helper = self.module.Helper()
        sites, report = self.lookup(graphs=True)
        self.assertEqual(len(sites), 1, report)
        self.assertEqual(report["process"]["level"], "L2")
        self.assertIn("model.helper.adjust", report["process"]["references"])
        self.assertTrue(next(iter(sites.values())).in_model)

    def _import_function(self, name):
        other = types.ModuleType("vllm_ascend.user_of_kernel")
        path = self.root / "caller.py"
        path.write_text(f"from {NAME} import {name}\n")
        other.__file__ = str(path)
        setattr(other, name, getattr(self.module, name))
        sys.modules[other.__name__] = other
        return other

    def test_live_patch_provider_is_bound_and_observed_per_model_layer(self):
        before = BASE + ("\ndef patched_forward(self, x):\n    return x + 12\n"
                         "Model.forward = patched_forward\n")
        self.load(before, before.replace("x + 12", "x + 14"))
        model = self.runner.model
        model.child = self.module.Model()
        self.npu.is_initialized = lambda: False
        self.npu.is_current_stream_capturing = lambda: True
        saved = model.child.forward
        sites, report = self.lookup(graphs=True)
        self.assertEqual(set(sites), {"model.forward", "model.child.forward"}, report)
        worker = report["process"]
        self.assertEqual(worker["level"], "L2")
        host = discovery.process("api", self.identity, [])
        host["pid"] += 1
        self.assertTrue(host["forward_provider"])
        self.assertFalse(definition_plan._foreign_dependency([host, worker], "worker"))
        for update in ({"operator_user": True}, {"device_uninitialized": False},
                       {"forward_provider": "other"}, {"references": ["api.forward"]}):
            self.assertTrue(definition_plan._foreign_dependency([{**host, **update}, worker], "worker"))
        self.assertTrue(definition_plan._foreign_dependency([host, worker, {"role": "worker"}], "worker"))
        self.assertFalse(self.lookup(graphs=True, compiled=True)[0])
        patch = self.change(sites)
        patch.install()
        self.assertEqual((model.forward(2), saved(3)), (16, 17))
        self.assertEqual(patch.stats()["member_calls"], [1, 1])
        self.assertEqual(patch.capture_calls, 2)
        patch.seal()
        self.assertEqual(saved(3), 17)
        patch.restore()
        self.assertEqual(saved(3), 15)
        model.child.forward = lambda x: x
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "INSTANCE_OVERRIDE")

    def test_patch_provider_requires_an_actual_model_and_same_live_binding(self):
        before = BASE + ("\ndef patched_forward(self, x):\n    return x + 12\n"
                         "Model.forward = patched_forward\n")
        self.load(before, before.replace("x + 12", "x + 14"))
        model = self.runner.model
        other = self.module.Model()
        self.runner.unowned = other
        self.assertFalse(self.lookup()[0])
        del self.runner.unowned
        sites, _ = self.lookup()
        old = model.forward
        self.module.Model.forward = lambda *args: 3
        self.assertFalse(source.matches(old, self.identity))
        self.assertFalse(self.lookup()[0])
        with self.assertRaises(ValueError):
            self.change(sites)

    def test_jit_entry_needs_exact_import_and_idle_host(self):
        before = BASE + "\ndef launch(x):\n    return x + 5\n"
        self.load(before, before.replace("x + 5", "x + 9"))
        other = self._import_function("launch")
        self.assertFalse(self.lookup(graphs=True)[0])
        self.identity["jit_entry"] = True
        eager, report = self.lookup(graphs=False)
        self.assertTrue(eager, report)
        self.assertTrue(report["process"]["graph_sensitive"])
        self.assertFalse(self.lookup(graphs=True, compiled=True)[0])
        sites, row = self.lookup(graphs=True)
        self.assertTrue(sites, row)
        self.assertTrue(next(iter(sites.values())).in_model)
        self.assertEqual(row["process"]["direct_imports"], [other.__name__])
        self.npu.is_initialized = lambda: False
        host = discovery.process("api", self.identity, [])
        host["pid"] += 1
        self.assertFalse(definition_plan._foreign_dependency([host, row["process"]], "worker"))
        for update in ({"operator_user": True}, {"device_uninitialized": False}, {"jit_entry": "different"}):
            self.assertTrue(definition_plan._foreign_dependency([{**host, **update}, row["process"]], "worker"))
        other.alias = other.launch
        self.assertFalse(self.lookup(graphs=True)[0])
        del other.alias
        for code in ("launch = None", "saved = launch(1)", "def run(x=launch(1)): pass"):
            Path(other.__file__).write_text(f"from {NAME} import launch\n{code}\n")
            self.assertFalse(self.lookup(graphs=True)[0])

    def test_step_jit_shares_a_verified_import_with_its_local_driver(self):
        before = "def score(x):\n    return x + 7\n" + BASE.replace("self.helper.adjust(x)", "external(x)")
        self.load(before, before.replace("x + 7", "x + 9"))
        self.identity["jit_entry"] = True
        other = self._import_function("score")
        exec("def external(x): return score(x)", vars(other))
        self.module.external = other.external
        sites, report = self.lookup(graphs=True)
        self.assertTrue(sites, report)
        worker = dict(report["process"], worker_owner="local")
        host = dict(discovery.process("engine", self.identity, []), worker_owner="local")
        self.assertEqual(worker["jit_entry"], NAME + ".score")
        self.assertFalse(worker["graph_sensitive"])
        self.assertEqual(worker["direct_imports"], [other.__name__])
        self.assertFalse(definition_plan._foreign_dependency([host, worker], "worker"))
        for diff in ({"worker_owner": "stale"}, {"operator_user": True}, {"jit_entry": "other"}):
            self.assertTrue(definition_plan._foreign_dependency([{**host, **diff}, worker], "worker"))
        other.alias = other.score
        self.assertFalse(self.lookup(graphs=True)[0])

    def test_sampling_override_requires_registered_and_installed_implementation(self):
        before = "def score(x):\n    return x + 7\n" + BASE.replace("self.helper.adjust(x)", "platform_score(x)")
        self.load(before, before.replace("x + 7", "x + 9"))
        self.identity["jit_entry"] = True
        class KernelOverride:
            def __call__(self, x):
                return self._impl(x)
        dispatcher = types.ModuleType("vllm.triton_utils.dispatcher")
        upstream = types.ModuleType("vllm.sample")
        table = types.ModuleType("vllm_ascend.triton_kernel_overrides")
        for mod in (dispatcher, upstream, table):
            sys.modules[mod.__name__] = mod
        table.__file__ = str(self.root / "table.py")
        Path(table.__file__).write_text(
            f"from {NAME} import score\nTRITON_KERNEL_OVERRIDES: dict = {{'vllm.sample.score': score}}\n")
        target = table.score = self.module.score
        wrapper = self.module.platform_score = upstream.score = KernelOverride()
        wrapper._impl = wrapper.func = target
        table.TRITON_KERNEL_OVERRIDES = {"vllm.sample.score": target}
        dispatcher.KernelOverride = KernelOverride
        dispatcher._registry = {"vllm.sample.score": (abs, target)}
        sites, report = self.lookup(graphs=True)
        self.assertTrue(sites, report)
        worker = dict(report["process"], worker_owner="local")
        host = dict(discovery.process("engine", self.identity, []), worker_owner="local")
        self.assertFalse(definition_plan._foreign_dependency([host, worker], "worker"))
        self.assertIn("vllm.sample.score", worker["direct_imports"])
        self.assertFalse(worker["graph_sensitive"])
        change = self.change(sites)
        change.install()
        try:
            self.assertEqual(upstream.score(2), 11)
        finally:
            change.restore()
        self.assertEqual(upstream.score(2), 9)
        for owner, attr, bad in ((dispatcher, "_registry", {}), (upstream, "score", abs),
                                 (table, "TRITON_KERNEL_OVERRIDES", {})):
            with patch.object(owner, attr, bad):
                self.assertFalse(self.lookup(graphs=True)[0])

    def test_direct_dispatch_is_distinct_from_inlined_and_fake_functions(self):
        from vllm_ascend_hotreload.live.plan import classify
        registry = {}
        utils = sys.modules["vllm.utils.torch_utils"] = types.ModuleType("vllm.utils.torch_utils")
        utils.direct_register_custom_op = lambda **kw: registry.update(kw)
        schema = "vllm::compute(Tensor x) -> Tensor"
        c = sys.modules["torch"]._C = types.SimpleNamespace(
            _dispatch_has_kernel_for_dispatch_key=lambda name, key: (name, key) == ("vllm::compute", "PrivateUse1"),
            _dispatch_find_schema_or_throw=lambda *args: types.SimpleNamespace(schema=lambda: schema))
        before = BASE + """
from vllm.utils.torch_utils import direct_register_custom_op
def run(x):
    return x + 5
def fake(x):
    return x
direct_register_custom_op(op_name="compute", op_func=run, fake_impl=fake, dispatch_key="PrivateUse1")
"""
        self.load(before, before.replace("x + 5", "x + 9"))
        sites, row = self.lookup(compiled=True, graphs=True)
        self.assertEqual(row["process"]["dispatcher"], schema)
        target, = sites.values()
        self.assertTrue(target.in_model)
        self.assertEqual(target.dispatch, schema)
        expected = {"dispatcher_required": ["vllm::different"]}
        with patch.dict(self.identity, dependencies=expected):
            self.assertFalse(self.lookup(compiled=True, graphs=True)[0])
        self.npu.is_initialized = lambda: False
        cpu = discovery.process("engine", self.identity, [])
        self.assertTrue(cpu["module_function"] and cpu["device_uninitialized"])
        # A second Worker revision must still verify the unmodified API
        # registration against BOTH the initial function and file digests.
        import hashlib
        path = Path(sys.modules[self.identity["module"]].__file__)
        successor = dict(self.identity, parent="v1", before="changed",
                         host_before=self.identity["before"], file_hash=hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(discovery.process("api", successor, [])["dispatcher"], schema)
        for mismatch in ({"host_before": "wrong"}, {"file_hash": "wrong"}, {"file_hash": None}):
            self.assertNotIn("dispatcher", discovery.process("api", {**successor, **mismatch}, []))
        self.assertTrue(definition_plan._foreign_dependency([cpu, row["process"]], "worker"))
        cpu["pid"] += 1
        self.assertFalse(definition_plan._foreign_dependency([cpu, row["process"]], "worker"))
        for diff in ({"device_uninitialized": False}, {"dispatcher": "other"},
                     {"references": ["some.alias"]}, {"incomplete": True}):
            self.assertTrue(definition_plan._foreign_dependency([{**cpu, **diff}, row["process"]], "worker"))
        self.assertTrue(definition_plan._foreign_dependency([cpu, row["process"], {"role": "worker"}], "worker"))
        self.npu.is_initialized = lambda: True
        self.npu.device_count = lambda: 2
        self.npu.memory_allocated = lambda i: 0
        host = discovery.process("api", self.identity, [])
        host["pid"] += 2
        self.assertFalse(definition_plan._foreign_dependency([host, row["process"]], "worker"))
        successor = dict(self.identity, parent="published", before=self.edit.after,
                         dispatch_base=self.edit.before)
        self.assertFalse(source.matches(self.module.run, successor))
        for role in ("api", "engine"):
            registered = discovery.process(role, successor, [])
            self.assertEqual(registered["dispatcher"], schema)
            self.assertFalse(discovery.discover_definition(self.runner, successor)[0])
            for corrupt in ({"dispatch_base": None}, {"dispatch_base": self.edit.after},
                            {"file_hash": "changed"}, {"parent": None}):
                self.assertNotIn("dispatcher", discovery.process(role, {**successor, **corrupt}, []))
        self.npu.memory_allocated = lambda i: i * 32
        self.assertFalse(discovery.process("api", self.identity, [])["no_device_tensors"])
        self.assertFalse(discovery.process("api", successor, [])["no_device_tensors"])

        class Caller:
            def call(self):
                return self.compute()

        host = discovery.process("api", self.identity, [("client", Caller())])
        self.assertTrue(host["operator_user"])
        self.assertTrue(discovery.process("api", successor, [("client", Caller())])["operator_user"])
        plan = classify("python", "definitions.test", "v", in_model=True, graphs=True,
                        compiled=True, dispatched=bool(target.dispatch))
        self.assertTrue(plan.recapture)
        self.assertEqual(plan.levels, ("L0", "L2"))
        op = registry["op_func"]
        self.npu.is_current_stream_capturing = lambda: True
        change = self.change(sites)
        change.install()
        self.assertEqual(op(4), 13)
        self.assertEqual(change.capture_calls, 1)
        change.seal()
        self.assertEqual(op(4), 13)
        change.restore()
        self.assertEqual(op(4), 9)
        with patch.object(c, "_dispatch_has_kernel_for_dispatch_key", return_value=False):
            self.assertFalse(self.lookup(compiled=True, graphs=True)[0])
        other = types.ModuleType("vllm.another")
        other.func = op
        with patch.dict(sys.modules, {"vllm.another": other}):
            self.assertFalse(self.lookup(compiled=True, graphs=True)[0])
        self.assertIsNone(discovery._dispatcher(self.module, "fake"))
        imported = self._import_function("run")
        self.assertFalse(self.lookup(compiled=True, graphs=True)[0])
        sites, row = self.lookup(graphs=True)
        self.assertTrue(sites, row)
        self.assertEqual(row["process"]["dispatcher"], schema)
        self.assertEqual(row["process"]["direct_imports"], [imported.__name__])
        change = self.change(sites)
        change.install()
        try:
            self.assertEqual(imported.run(4), 13)
        finally:
            change.restore()
        self.assertEqual(imported.run(4), 9)
        del sys.modules[imported.__name__]
        before += "\ndef direct(x):\n    return run(x)\n"
        self.load(before, before.replace("x + 5", "x + 9"))
        self.assertFalse(self.lookup(compiled=True, graphs=True)[0])

    def test_mixed_kernel_registration_is_a_saved_callback_not_a_startup_call(self):
        from vllm_ascend_hotreload.managed.changes import analyze_group
        before = """import triton
from vllm.utils.torch_utils import direct_register_custom_op
@triton.jit
def kernel(x):
    x[0] += 3
def run(x):
    kernel[(1,)](x)
    return x
def fake(x):
    return x
direct_register_custom_op(op_name="compute", op_func=run, fake_impl=fake, dispatch_key="PrivateUse1")
"""
        after = before.replace("+= 3", "+= 4")
        (edit,), bundle = analyze_group(snapshot(before, after))
        self.assertEqual(edit[1]["dependencies"], {"dispatcher_required": ["vllm::compute"]})
        self.assertEqual(bundle["launches"], [NAME + ".kernel"])
        for extra in ("run([])", "OTHER = run", "def boot(x=run([])): pass"):
            with self.assertRaises(restart.NeedsRebuild):
                analyze_group(snapshot(before + extra, after + extra))
        with self.assertRaises(restart.NeedsRebuild):
            analyze_group(snapshot(before, after.replace("def run(x)", "def run(x, b=3)")))

    def test_verified_input_guard_is_kept_around_a_replaced_launcher(self):
        guards = types.ModuleType("vllm_ascend.sample_utils")
        sys.modules[guards.__name__] = guards
        exec("""from functools import wraps
def input_guard(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs) + 10
    return wrapper
""", vars(guards))
        before = ("from vllm_ascend.sample_utils import input_guard\n"
                  "@input_guard\ndef apply(x):\n    return x + 4\n"
                  + BASE.replace("return x * 2", "return apply(x)"))
        self.load(before, before.replace("return x + 4", "return x + 8", 1))
        outer = self.module.apply
        sites, row = self.lookup()
        self.assertTrue(sites, row)
        revision = self.change(sites)
        revision.install()
        self.assertEqual(outer(1), 19)
        revision.seal()
        self.assertIs(self.module.apply, outer)
        revision.restore()
        self.assertEqual(outer(1), 15)

    def test_arbitrary_helper_cached_callback_and_unwrapped_restore(self):
        self.load()
        sites, row = self.lookup(graphs=True)
        key = "runner.my_custom_function"
        self.assertNotIn(key, discover(self.runner))
        self.assertEqual(row["matches"], [key], row)
        self.assertEqual(row["process"]["level"], "L0")
        self.assertEqual(row["process"]["references"], ["runner.callback"])
        self.assertEqual(row["process"]["dependencies"]["step"],
                         ["Runner.execute_model", "Runner.my_custom_function"])
        callback = self.runner.callback
        baseline = callback.__func__.__code__
        keys = set(vars(self.module))
        change = self.change(sites)
        change.install()
        self.assertEqual(callback(10), 17)
        self.assertEqual(change.stats()["member_calls"], [1])
        self.assertNotIn("my_custom_function", vars(self.runner))
        change.seal()
        self.assertEqual(set(vars(self.module)), keys)
        self.assertIs(callback, self.runner.callback)
        self.assertEqual(callback(10), 17)
        self.assertEqual(change.stats()["member_calls"], [1])
        self.assertEqual(self.module.Runner().callback(10), 17)
        change.restore()
        self.assertIs(callback.__func__.__code__, baseline)
        self.assertEqual(callback(10), 13)
        self.assertEqual(set(vars(self.module)), keys)

    def test_capture_setup_only_reaches_step_when_the_optional_manager_is_live(self):
        self.load(BASE.replace("class Runner:", """from tests.test_runtime_discovery import OptionalProfile
class Runner(OptionalProfile):"""))
        self.runner.adaptive_verification = self.runner.speculator = self.runner.speculative_config = None
        sites, row = self.lookup(compiled=True, graphs=True)
        self.assertIn("runner.my_custom_function", sites, row)
        for name in ("speculative_config", "speculator", "adaptive_verification"):
            setattr(self.runner, name, object())
            self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")
            setattr(self.runner, name, None)
        del self.runner.adaptive_verification
        self.assertFalse(self.lookup(compiled=True)[0])

    def test_capture_alias_and_reordered_guard_are_equivalent(self):
        self.load(BASE.replace("class Runner:", """class Runner:
    def capture_model(self, profile_only=False):
        manager = self.cudagraph_manager
        manager.capture()
        if not profile_only and self.adaptive_verification is not None:
            self.profile_adaptive_verification()
    def profile_adaptive_verification(self):
        self.execute_model(1)
"""))
        self.runner.adaptive_verification = self.runner.speculator = self.runner.speculative_config = None
        self.assertTrue(self.lookup(compiled=True, graphs=True)[0])
        self.runner.speculator = object()
        self.assertFalse(self.lookup(compiled=True, graphs=True)[0])

    def test_cleared_field_does_not_prove_a_branch_was_inactive_during_capture(self):
        self.load(BASE.replace("class Runner:", """from tests.test_runtime_discovery import TemporaryCapture
class Runner(TemporaryCapture):"""))
        self.runner.scratch = None
        self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")

    def test_actual_model_helper_requires_graph_coverage_and_compile_is_blocked(self):
        self.load(BASE, BASE.replace("x * 2", "x * 3"))
        sites, row = self.lookup(graphs=True)
        self.assertEqual(row["matches"], ["model.hidden_piece"], row)
        self.assertEqual(row["process"]["dependencies"]["graph"], ["Model.forward", "Model.hidden_piece"])
        self.assertEqual(row["process"]["level"], "L2")
        self.assertEqual(self.lookup()[1]["process"]["level"], "L0")
        self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")
        self.npu.is_current_stream_capturing = lambda: True
        change = self.change(sites)
        change.install()
        self.assertEqual(self.runner.model.forward(3), 9)
        self.assertEqual(change.stats()["member_captures"], [1])
        change.restore()
        self.assertEqual(self.runner.model.forward(3), 6)

    def test_slotted_runner_finds_live_helper_and_bound_callback(self):
        before = BASE.replace("class Runner:", """class Holder:
    __slots__ = ('helper', 'callback', 'uninitialized')

class Runner(Holder):
    __slots__ = ('model', 'loop')""")
        self.load(before, before.replace("x + 4", "x + 9"))
        sites, report = self.lookup(graphs=True)
        self.assertEqual(report["matches"], ["runner.helper.adjust"])
        change = self.change(sites)
        change.install()
        self.assertEqual(self.runner.execute_model(2), 16)
        change.restore()
        self.assertEqual(self.runner.execute_model(2), 11)
        self.load(before)
        _, report = self.lookup(graphs=True)
        self.assertIn("runner.callback", report["process"]["references"])

    def test_nested_object_and_ambiguous_capture(self):
        self.load(BASE, BASE.replace("x + 4", "x + 9"))
        sites, result = self.lookup(graphs=True)
        self.assertEqual(result["matches"], ["runner.helper.adjust"], result)
        self.assertEqual(result["process"]["level"], "L0")
        change = self.change(sites)
        change.install()
        self.assertEqual(self.runner.execute_model(2), 16)
        change.restore()
        self.assertEqual(self.runner.execute_model(2), 11)
        self.load(BASE.replace("self.helper.adjust(x)", "x"), BASE.replace("self.helper.adjust(x)", "x")
                  .replace("x + 4", "x + 9"))
        self.assertEqual(self.lookup(graphs=True)[1]["diagnostics"][0]["reason"], "UNKNOWN_GRAPH_SCOPE")

    def test_mro_saved_reference_and_unverified_objects(self):
        self.load()
        self.runner.my_custom_function = lambda x: x
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "INSTANCE_OVERRIDE")
        del self.runner.my_custom_function
        self.runner.callback = self.module.Runner().my_custom_function
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "UNVERIFIED_RECEIVER")
        self.runner = type("Override", (self.module.Runner,), {"my_custom_function": lambda self, x: x})()
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "OVERRIDDEN_METHOD")
        self.assertTrue(self.lookup()[1]["process"]["incomplete"])

    def test_ambiguous_worker_cannot_certify_a_scheduler_only_edit(self):
        self.load()
        empty = discovery.Inventory([], self.identity["module"])
        self.assertFalse(self.lookup(index=empty)[1]["process"].get("incomplete"))
        empty.truncated = True
        _, row = self.lookup(index=empty)
        self.assertTrue(row["process"]["incomplete"])
        self.assertEqual(row["process"]["diagnostics"][0]["reason"], "DISCOVERY_LIMIT")

    def test_delegating_override_updates_only_the_called_base_definition(self):
        self.load()

        class Dispatcher(self.module.Runner):
            def my_custom_function(self, x):
                if x > 0:
                    return super().my_custom_function(x)
                return 0

        self.runner = Dispatcher()
        outer = Dispatcher.my_custom_function
        original = self.module.Runner.my_custom_function.__code__
        sites, row = self.lookup(graphs=True)
        self.assertEqual(row["matches"], ["runner.my_custom_function"], row)
        change = self.change(sites)
        change.install()
        self.assertEqual(self.runner.callback(0), 0)
        self.assertEqual(change.stats()["member_calls"], [0])
        self.assertEqual(self.runner.callback(10), 17)
        self.assertEqual(change.stats()["member_calls"], [1])
        change.seal()
        self.assertIs(Dispatcher.my_custom_function, outer)
        with patch.object(Dispatcher, "my_custom_function", lambda obj, x: 99):
            with self.assertRaisesRegex(ValueError, "super dispatch changed"):
                change._owned()
        change.restore()
        self.assertIs(self.module.Runner.my_custom_function.__code__, original)
        self.assertEqual(self.runner.callback(10), 13)

    def test_detached_copy_cannot_be_updated_by_code_swap(self):
        self.load()
        fn = self.runner.my_custom_function.__func__
        copy = types.FunctionType(fn.__code__, fn.__globals__)
        copy.__qualname__ = fn.__qualname__
        self.runner.callback = types.MethodType(copy, self.runner)
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "DETACHED_REFERENCE")

    def test_module_function_preserves_import_alias(self):
        before = "def adjust(x):\n    return x + 7\n" + BASE.replace("return x * 2", "return adjust(x)")
        self.load(before, before.replace("x + 7", "x + 8"))
        with self.assertRaises(source.Rejected):
            source.analyze(PATH, self.delta.files[0].before, self.delta.files[0].after)
        sites, row = self.lookup(graphs=True)
        self.assertEqual(row["matches"], ["runner.function." + NAME + ".adjust"], row)
        self.assertEqual(row["process"]["level"], "L2")
        imported = self.module.adjust
        before = imported.__code__
        change = self.change(sites)
        change.install()
        self.assertEqual(imported(3), 11)
        self.assertEqual(change.stats()["member_calls"], [1])
        change.seal()
        self.assertIs(self.module.adjust, imported)
        self.assertEqual(imported(3), 11)
        change.restore()
        self.assertIs(imported.__code__, before)
        self.assertEqual(imported(3), 10)

    def test_imported_platform_override_and_nested_callable_keep_the_full_path(self):
        before = """def scores(x):
    return x + 7
def topk(x):
    return scores(x)
class Stage:
    def __call__(self, x):
        return from_backend(x)
""" + BASE.replace("self.helper.adjust(x)", "self.stage(x)")
        self.load(before, before.replace("x + 7", "x + 8"))
        dispatcher = types.ModuleType("vllm.triton_utils.dispatcher")
        class KernelOverride:
            def __call__(self, x):
                return self._impl(x)
        dispatcher.KernelOverride = KernelOverride
        wrapped = self.module.from_backend = KernelOverride()
        wrapped.func = wrapped._impl = self.module.topk
        self.runner.stage = self.module.Stage()
        self.assertFalse(self.lookup(graphs=True)[0])  # unknown proxy
        sys.modules[dispatcher.__name__] = dispatcher
        sites, row = self.lookup(compiled=True, graphs=True)
        self.assertEqual(row["process"]["dependencies"].get("step"),
                         ["Runner.execute_model", "Stage.__call__", "topk", "scores"], row)
        change = self.change(sites)
        change.install()
        self.assertEqual(self.runner.stage(3), 11)
        change.restore()
        self.assertEqual(self.runner.stage(3), 10)
        wrapped.func = self.module.scores
        self.assertFalse(self.lookup(graphs=True)[0])
        wrapped.func = wrapped._impl
        del self.runner.stage
        self.runner.unused = self.module.Stage()
        self.assertFalse(self.lookup(graphs=True)[0])
        self.module.Runner.capture_model = self.module.Runner.execute_model
        self.runner.stage = self.runner.unused
        self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")

    def test_nested_processor_requires_a_live_list_and_a_call_from_the_runner(self):
        before = """def penalty(x):
    return x + 7
class Processor:
    def apply(self, value):
        return penalty(value)
class Stage:
    def transform(self, value):
        for proc in self.processors:
            value = proc.apply(value)
        return value
    def __call__(self, x):
        return self.transform(x)
""" + BASE.replace("self.helper.adjust(x)", "self.stage(x)")
        self.load(before, before.replace("x + 7", "x + 8"))
        sampler = self.runner.stage = self.module.Stage()
        sampler.unused = [self.module.Processor()]
        sampler.processors = []
        self.assertFalse(self.lookup(compiled=True, graphs=True)[0])
        sampler.processors = list(sampler.unused)
        sites, row = self.lookup(compiled=True, graphs=True)
        self.assertEqual(row["process"]["dependencies"]["step"],
                         ["Runner.execute_model", "Stage.__call__", "Stage.transform", "Processor.apply", "penalty"])
        revision = self.change(sites)
        revision.install()
        self.assertEqual(sampler(3), 11)
        revision.restore()
        self.assertEqual(sampler(3), 10)
        self.module.Runner.capture_model = self.module.Runner.execute_model
        self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")

    def test_live_import_from_another_module_reaches_step_and_graph(self):
        before = "def score(x):\n    return x + 7\n" + BASE.replace("self.helper.adjust(x)", "external(x)")
        self.load(before, before.replace("x + 7", "x + 9"))
        other = types.ModuleType("vllm_ascend.pack")
        other.copied = self.module.score
        sys.modules[other.__name__] = other
        exec("def pack(x): return copied(x)", vars(other))
        self.module.external = other.pack
        sites, row = self.lookup(compiled=True)
        self.assertTrue(sites, row)
        self.assertEqual(row["process"]["dependencies"]["step"],
                         ["Runner.execute_model", "vllm_ascend.pack.pack", "score"])
        self.module.Runner.capture_model = self.module.Runner.execute_model
        self.assertEqual(self.lookup(compiled=True)[1]["diagnostics"][0]["reason"], "COMPILED_DEPENDENCY")
        other.copied = lambda x: x
        self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "NO_RUNTIME_REFERENCE")

    def test_top_level_and_constructor_dependencies_are_not_l0(self):
        for use in ("seed = adjust(1)", "def build(seed=adjust(1)):\n    return seed",
                    "class Cache:\n    seed = adjust(1)", "class Cache:\n    def __init__(self):\n        self.seed = adjust(1)"):
            before = "def adjust(x):\n    return x + 7\n" + use
            with self.subTest(use=use), self.assertRaises(restart.NeedsRebuild) as exc:
                restart.analyze(snapshot(before, before.replace("x + 7", "x + 8")))
            self.assertEqual(exc.exception.report["blockers"][0]["code"], "INITIALIZER_DEPENDENCY")

    def test_lazy_module_no_implicit_import_or_descriptor_evaluation(self):
        self.load()
        missing = {**self.identity, "module": "vllm_ascend.missing_extension"}
        for role in ("api", "engine"):
            result = discovery.process(role, missing, [(role, self.runner)])
            self.assertFalse(result["loaded"])
        self.assertNotIn(missing["module"], sys.modules)
        _, row = discovery.discover_definition(self.runner, missing)
        self.assertEqual(row["diagnostics"], [{"reason": "MODULE_NOT_LOADED"}])
        with patch.object(discovery, "_MAX_OBJECTS", 1):
            self.assertEqual(self.lookup()[1]["diagnostics"][0]["reason"], "DISCOVERY_LIMIT")

    def test_recheck_identity_and_owner_on_each_rank_without_executing_grant(self):
        self.load()
        report = self.lookup()[1]

        async def lookup(request):
            return source.worker_targets([{**report, "rank": 0}])

        class Workspace:
            root = self.root
            base = "head"

            def publish(_, group, site):
                self.payload = group.payload(site)
                return "a" * 64
        with patch.object(definition_plan, "freeze", return_value=self.delta):
            result = asyncio.run(definition_plan.resolve(Workspace(), {"worktree": "."}, 0, lookup))
        participant = types.SimpleNamespace(runner=self.runner, worker=None, compiled=False,
                                            graphs=types.SimpleNamespace(plan=[]))
        grant = types.SimpleNamespace(payload=self.payload + b"raise AssertionError('must stay inert')\n")
        paths = tuple(result["spec"]["targets"])
        self.assertEqual(sorted(discovery.resolve_signed(grant, participant, paths)), list(paths))
        participant.runner = self.module.Runner()
        with self.assertRaises(ValueError):
            discovery.resolve_signed(grant, participant, paths)

    def test_callable_instance_requires_an_actual_execution_path(self):
        before = """class Sampler:
    def __call__(self, x):
        return x + 4
""" + BASE.replace("self.helper.adjust(x)", "self.sampler(x)")
        self.load(before, before.replace("x + 4", "x + 6", 1))
        self.runner.sampler = sampler = self.module.Sampler()
        saved = sampler.__call__
        sites, row = self.lookup(graphs=True)
        self.assertEqual(list(sites), ["runner.sampler.__call__"], row)
        self.assertEqual(row["process"]["dependencies"]["step"], ["Runner.execute_model", "Sampler.__call__"])
        revision = self.change(sites)
        revision.install()
        self.assertEqual((sampler(2), saved(2)), (8, 8))
        revision.seal()
        revision.restore()
        self.assertEqual((sampler(2), saved(2)), (6, 6))
        sampler.__call__ = lambda x: x
        self.assertFalse(self.lookup(graphs=True)[0])

    def test_signed_paths_are_labels_not_object_expressions(self):
        for invalid in ("runner.__init__", "worker.__class__.do", "model.x[0].g", "api.fn", "runner.1",
                        "runner.a..b", "runner.a/../b", "worker.thing()", "runner.__call__.invoke"):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                definition_site([invalid], "f"*64)

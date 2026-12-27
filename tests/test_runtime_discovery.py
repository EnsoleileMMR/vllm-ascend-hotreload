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

    def test_signed_paths_are_labels_not_object_expressions(self):
        for invalid in ("runner.__init__", "worker.__class__.do", "model.x[0].g", "api.fn", "runner.1",
                        "runner.a..b", "runner.a/../b", "worker.thing()"):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                definition_site([invalid], "f"*64)

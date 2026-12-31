"""The same loaded symbol can be consumed before and during inference."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import importlib.util
from operator import methodcaller
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tests.test_restart_equivalence import NAME, PATH, snapshot
from vllm_ascend_hotreload.live import discovery, lifecycle
from vllm_ascend_hotreload.managed import restart, source
from vllm_ascend_hotreload.managed.ipc import MANAGED


SOURCE = """\
class Model:
    def named_modules(self, remove_duplicate=False):
        yield '', self

class Helper:
    def adjust(self, x):
        return x + 1

class Other:
    def adjust(self, x):
        return x + 2

class Runner:
    def __init__(self):
        self.model = Model()
        self.helper = Helper()
    def get_model(self):
        return self.model
    def execute_model(self, x):
        return self.helper.adjust(x)
    def capture_model(self, callback):
        self.prepared = callback(self.helper)
"""


def dynamic(obj, name="adjust"):
    return getattr(obj, name)(3)


def registry(obj):
    ops = {"selected": obj.adjust}
    return ops["selected"](3)


def skip(obj):
    return 0


class Worker:
    def __init__(self, runner):
        self.model_runner = runner

    def init_device(self, callback):
        self.cache = callback(self.model_runner.helper)
        return self.cache

    def get_kv_cache_spec(self, callback):
        return callback(self.model_runner.helper)

    def initialize_from_config(self, callback):
        return callback(self.model_runner.helper)

    def load_model(self, *, callback):
        return callback(self.model_runner.helper)

    def compile_or_warm_up_model(self, callback):
        self.model_runner.execute_model(1)  # ordinary warmup, before capture
        self.model_runner.capture_model(callback)
        self.model_runner.execute_model(2)  # optional profiling, after capture


class Lifecycle(TestCase):
    def setUp(self):
        ctx = patch.dict(os.environ, {MANAGED: "isolated"})
        ctx.start()
        self.addCleanup(ctx.stop)
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / PATH
        self.path.parent.mkdir()
        ctx = patch.dict(sys.modules)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.load()

        class Wrapper:
            def __init__(self, worker):
                self.worker = worker

            def init_device(self, callback):
                return self.worker.init_device(callback)

            def __getattr__(self, name):
                return getattr(self.worker, name)

        class Concrete(Worker):
            def __init__(self, runner, before=skip, after=skip):
                self.first = before(runner.helper)
                super().__init__(runner)
                self.last = after(runner.helper)

        self.worker_base = NS(WorkerWrapperBase=Wrapper, WorkerBase=Worker,
                              resolve_obj_by_qualname={"worker": Concrete, "other": NS}.__getitem__)
        self.wrapper = Wrapper
        lifecycle.install(self.worker_base)
        self.concrete = self.worker_base.resolve_obj_by_qualname("worker")

    def load(self, before=SOURCE):
        self.path.write_bytes(before.encode())
        spec = importlib.util.spec_from_file_location(NAME, self.path)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = self.module
        spec.loader.exec_module(self.module)
        (edit, info), = restart.analyze(snapshot(before, before.replace("x + 1", "x + 3")))
        self.identity = {**edit.identity(), "file_hash": info["base"], "dependencies": info["dependencies"]}

    def boot(self, *, init=skip, load=skip, config=skip, capture=skip):
        w = self.wrapper(self.concrete(self.module.Runner()))
        self.assertEqual(w.init_device(init), w.worker.cache)
        w.load_model(callback=load)
        w.initialize_from_config(config)
        w.compile_or_warm_up_model(capture)
        return w.worker

    def lookup(self, worker, graphs=True, compiled=False):
        return discovery.discover_definition(worker.model_runner, self.identity, worker=worker,
                                             graphs=graphs, compiled=compiled)[1]

    def test_startup_and_capture_are_independent_of_call_syntax(self):
        for path in (dynamic, registry, methodcaller("adjust", 3), lambda obj: partial(obj.adjust, 3)(),
                     lambda obj: type(obj).adjust(obj, 3), lambda obj: NS(fn=obj.adjust).fn(3),
                     lambda obj: next(map(obj.adjust, (3,))), lambda obj: [obj.adjust][0](3)):
            for phase, expected in (("init", "init_device"), ("load", "load_model"),
                                    ("config", "initialize_from_config"), ("capture", "capture_model")):
                with self.subTest(callback=path, phase=phase):
                    worker = self.boot(**{phase: path})
                    report = self.lookup(worker)
                    self.assertEqual(report["matches"], [])
                    why = "CAPTURE_DEPENDENCY" if phase == "capture" else "INITIALIZER_DEPENDENCY"
                    self.assertIn({"reason": why, "observed_in": expected}, report["diagnostics"])
                    self.assertIn("step", report["process"]["dependencies"])
                    self.assertTrue(report["process"]["incomplete"])

    def test_concrete_constructor_before_and_after_super_is_observed(self):
        # Simulate the resolver call after plugins were loaded inside init_worker.
        resolve = self.worker_base.resolve_obj_by_qualname
        constructor = self.concrete.__init__
        self.assertIs(resolve("worker"), self.concrete)
        self.assertIs(self.concrete.__init__, constructor)
        self.assertIs(resolve("other"), NS)
        for side in ("before", "after"):
            worker = self.concrete(self.module.Runner(), **{side: registry})
            self.assertEqual(getattr(worker, "first" if side == "before" else "last"), 4)
            wrapper = self.wrapper(worker)
            wrapper.init_device(skip)
            wrapper.load_model(callback=skip)
            wrapper.initialize_from_config(skip)
            self.assertIn({"reason": "INITIALIZER_DEPENDENCY", "observed_in": "worker_constructor"},
                          self.lookup(worker, graphs=False)["diagnostics"])

    def test_delegated_cache_spec_is_observed_when_present(self):
        worker = self.boot()
        self.assertEqual(self.wrapper(worker).get_kv_cache_spec(registry), 4)
        self.assertIn({"reason": "INITIALIZER_DEPENDENCY", "observed_in": "get_kv_cache_spec"},
                      self.lookup(worker, graphs=False)["diagnostics"])

    def test_warmup_after_failed_capture_is_not_part_of_the_graph(self):
        worker = self.boot()
        runner = worker.model_runner
        with lifecycle.observe(worker, "compile_or_warm_up_model"):
            with self.assertRaises(ZeroDivisionError):
                runner.capture_model(lambda obj: 1 / 0)
            self.assertEqual(runner.execute_model(3), 4)
        self.assertEqual(self.lookup(worker)["process"]["level"], "L0")

    def test_eager_and_ordinary_warmup(self):
        worker = self.boot(capture=dynamic)
        self.assertEqual(self.lookup(worker, graphs=False)["process"]["level"], "L0")
        self.assertFalse(self.lookup(self.boot(init=dynamic), graphs=False)["matches"])
        clean = self.boot()
        self.assertEqual(clean.model_runner.execute_model(3), 4)
        self.assertEqual(self.lookup(clean)["process"]["level"], "L0")

    def test_observations_do_not_downgrade_graph_or_compiler_checks(self):
        self.load(SOURCE.replace("callback(self.helper)", "self.helper.adjust(1)"))
        worker = self.boot()
        self.assertEqual(self.lookup(worker)["process"]["level"], "L2")
        self.assertIn({"reason": "COMPILED_DEPENDENCY"}, self.lookup(worker, compiled=True)["diagnostics"])
        self.assertFalse(self.lookup(self.boot(init=dynamic))["matches"])

    def test_static_edges_still_apply_to_unexecuted_branches(self):
        self.load(SOURCE.replace("self.prepared = callback(self.helper)",
                                 "if False:\n            self.helper.adjust(1)"))
        self.assertEqual(self.lookup(self.boot())["process"]["level"], "L2")

    def test_recheck_rejects_a_new_dependency_after_discovery(self):
        worker = self.boot()
        result = self.lookup(worker)
        keys = tuple(result["matches"])
        entries = ((self.identity, keys, (result["process"]["guard"],)),)
        grant = NS(payload=f"__rsi_bindings__ = {entries!r}")
        participant = NS(runner=worker.model_runner, worker=worker, compiled=False, graphs=NS(plan=True))
        self.assertEqual(tuple(discovery.resolve_signed(grant, participant, keys)), keys)
        with lifecycle.observe(worker, "compile_or_warm_up_model"):
            worker.model_runner.capture_model(registry)
        with self.assertRaisesRegex(ValueError, "dependencies changed"):
            discovery.resolve_signed(grant, participant, keys)

    def test_no_cross_worker_or_same_name_leak(self):
        first = self.boot(init=dynamic)
        second = self.boot(init=lambda obj: self.module.Other().adjust(1))
        self.assertFalse(self.lookup(first)["matches"])
        if sys.version_info >= (3, 11):
            self.assertEqual(self.lookup(second)["process"]["level"], "L0")
        else:
            self.assertFalse(self.lookup(second)["matches"])

    def test_unobserved_worker_busy_profiler_and_budget_fail_closed(self):
        def check(w):
            self.assertIn("LIFECYCLE_EVIDENCE_INCOMPLETE", [d["reason"] for d in self.lookup(w)["diagnostics"]])
        check(Worker(self.module.Runner()))
        with patch.object(lifecycle, "_LIMIT", 1):
            # On Python 3.10 two classes' adjust methods share one short-name key.
            check(self.boot(init=dynamic, config=lambda obj: self.module.Runner().get_model()))
        previous = sys.getprofile()
        other = lambda *args: None
        try:
            sys.setprofile(other)
            with patch.object(lifecycle, "_monitor", None):
                check(self.boot())
            self.assertIs(sys.getprofile(), other)
        finally:
            sys.setprofile(previous)

    def test_errors_and_repeated_registration_preserve_native_behavior(self):
        original = self.wrapper.init_device
        lifecycle.install(self.worker_base)
        self.assertIs(original, self.wrapper.init_device)
        previous = sys.getprofile()
        with self.assertRaisesRegex(LookupError, "load error"):
            def fail(obj):
                raise LookupError("load error")
            self.boot(load=fail)
        self.assertIs(sys.getprofile(), previous)
        del os.environ[MANAGED]
        worker = self.boot(init=registry)
        self.assertNotIn(lifecycle._STATE, vars(worker))
        self.assertEqual(worker.cache, 4)
        self.assertEqual(self.lookup(worker)["process"]["level"], "L0")

    def test_a_stronger_obligation_on_one_rank_prevents_the_group_plan(self):
        clean = self.lookup(self.boot())
        for other in (self.boot(init=dynamic), self.boot(capture=registry)):
            blocked = self.lookup(other)
            group = source.worker_targets([{**clean, "rank": 0}, {**blocked, "rank": 1}])
            self.assertEqual(group["code"], "OWNER_MISMATCH")
            self.assertTrue(group["processes"][1]["incomplete"])
            self.assertIn("observed_lifecycle", group["processes"][1])

    def test_preserve_previous_capture_after_recapture(self):
        worker = self.boot(capture=dynamic)
        with lifecycle.observe(worker, "capture_model"):
            worker.model_runner.capture_model(skip)
        self.assertIn({"reason": "CAPTURE_DEPENDENCY", "observed_in": "capture_model"},
                      self.lookup(worker)["diagnostics"])

    def test_light_recapture_tracks_preparation_without_changing_retirement(self):
        from contextlib import nullcontext
        from tests.test_graph_runtime import Descriptor, manager
        from vllm_ascend_hotreload.live.worker import Participant

        class Program:
            pass

        worker = self.boot()
        runner = worker.model_runner
        self.assertEqual(self.lookup(worker)["process"]["level"], "L0")
        runner.vllm_config = NS(compilation_config=NS(mode=NS(value=0)))
        desc = Descriptor(4)
        owner = runner.cudagraph_manager = manager(desc)
        owner.graphs[desc] = Program()
        owner.release_graphs = lambda: owner.graphs.clear()
        probe = NS(capture_calls=0)

        def rebuild():
            # The helper first runs during recapture, before the recording stream.
            registry(runner.helper)
            owner._capture_stream(desc)
            probe.capture_calls += 1
            owner.graphs[desc] = Program()

        runner.capture_model = rebuild
        graphs = Participant(worker).graphs
        graphs.fence = lambda: None
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: None, get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=lambda r: None)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: None)),
        }
        with patch.dict(sys.modules, modules):
            with graphs.recordings(probe, light=True) as hits:
                graphs.recapture()
            self.assertEqual(hits, dict.fromkeys(graphs.labels, 1))
            self.assertFalse(graphs.retirement["full_gc"])
            self.assertIn({"reason": "CAPTURE_DEPENDENCY", "observed_in": "capture_model"},
                          self.lookup(worker)["diagnostics"])
            graphs.recapture()
            self.assertTrue(graphs.retirement["full_gc"])
            self.assertTrue(graphs.snapshot()["ready"])

    def test_missing_boundary_and_lost_profiler_are_reported(self):
        worker = Worker(self.module.Runner())
        with lifecycle.observe(worker, "init_device"):
            worker.init_device(skip)
        diag = self.lookup(worker)["diagnostics"][0]
        self.assertEqual(diag["missing"], ["capture", "initialize_from_config", "load_model", "worker_constructor"])
        previous = sys.getprofile()
        try:
            other = lambda *args: None
            with patch.object(lifecycle, "_monitor", None), lifecycle.observe(worker, "load_model"):
                sys.setprofile(other)
            self.assertIs(sys.getprofile(), other)
        finally:
            sys.setprofile(previous)
        self.assertEqual(self.lookup(worker)["diagnostics"][0]["errors"], ["profiler_changed"])

    def test_late_binding_does_not_rebuild_a_derived_value(self):
        worker = self.boot(init=registry)
        fn = self.module.Helper.adjust
        original = fn.__code__
        candidate = lambda self, x: x + 3
        # Demonstrate why accepting the old step path alone is insufficient.
        # Neither implementation writes state. Only the caller retains a value.
        try:
            fn.__code__ = candidate.__code__
            fresh = self.boot(init=registry)
            self.assertEqual(worker.model_runner.execute_model(3), fresh.model_runner.execute_model(3))
            self.assertEqual((worker.cache, fresh.cache), (4, 6))
        finally:
            fn.__code__ = original
        self.assertEqual(self.lookup(worker)["diagnostics"][0]["reason"], "INITIALIZER_DEPENDENCY")

    def test_module_function_and_non_instance_methods(self):
        header = "class Helper:\n    def adjust(self, x):\n        return x + 1"
        for replacement in ("class Helper:\n    @staticmethod\n    def adjust(x):\n        return x + 1",
                            "class Helper:\n    @classmethod\n    def adjust(cls, x):\n        return x + 1"):
            with self.subTest(header=replacement):
                self.load(SOURCE.replace(header, replacement))
                worker = self.boot(init=registry)
                self.assertIn({"reason": "INITIALIZER_DEPENDENCY", "observed_in": "init_device"},
                              self.lookup(worker)["diagnostics"])
        self.load(SOURCE.replace(header, "class Helper:\n    pass\n\ndef adjust(x):\n    return x + 1")
                  .replace("self.helper.adjust(x)", "adjust(x)"))
        worker = self.boot(capture=lambda obj: self.module.adjust(3))
        self.assertIn({"reason": "CAPTURE_DEPENDENCY", "observed_in": "capture_model"},
                      self.lookup(worker)["diagnostics"])

    def test_dispatch_choice_can_be_deleted_before_audit(self):
        self.load(SOURCE.replace("self.prepared = callback(self.helper)",
                                 'self.key = "adjust"\n'
                                 '        self.prepared = getattr(self.helper, self.key)(1)\n'
                                 '        del self.key'))
        w = self.boot()
        self.assertNotIn("key", vars(w.model_runner))
        self.assertEqual(w.model_runner.prepared, 2)
        self.assertEqual(self.lookup(w)["diagnostics"][0]["reason"], "CAPTURE_DEPENDENCY")

    def test_temporary_receiver_cannot_certify_scheduler_only_ownership(self):
        w = self.boot(init=registry)
        del w.model_runner.helper
        report = self.lookup(w)
        self.assertFalse(report["matches"])
        self.assertTrue(report["process"]["incomplete"])
        self.assertIn({"reason": "INITIALIZER_DEPENDENCY", "observed_in": "init_device"},
                      report["diagnostics"])

    def test_no_capture_cannot_certify_a_graph_worker(self):
        worker = self.concrete(self.module.Runner())
        wrapper = self.wrapper(worker)
        wrapper.init_device(skip)
        wrapper.load_model(callback=skip)
        wrapper.initialize_from_config(skip)
        self.assertEqual(self.lookup(worker, graphs=False)["process"]["level"], "L0")
        diag = self.lookup(worker)["diagnostics"][0]
        self.assertEqual(diag["missing"], ["capture"])

    def test_call_collection_does_not_hold_objects_or_frames(self):
        import gc
        import weakref

        worker = self.boot()
        with lifecycle.observe(worker, "initialize_from_config"):
            helper = self.module.Helper()
            ref = weakref.ref(helper)
            dynamic(helper)
        del helper
        gc.collect()
        self.assertIsNone(ref())
        self.assertIsNone(sys.getprofile())

    @skipUnless(hasattr(sys, "monitoring"), "requires CPython 3.12+")
    def test_existing_thread_pool_during_startup_and_capture(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(int, 0).result()

            def background(helper):
                return pool.submit(dynamic, helper).result()

            for stage in ("init", "load", "config", "capture"):
                with self.subTest(stage=stage):
                    row = self.lookup(self.boot(**{stage: background}))
                    self.assertFalse(row["matches"])
                    why = "CAPTURE_DEPENDENCY" if stage == "capture" else "INITIALIZER_DEPENDENCY"
                    self.assertEqual(row["diagnostics"][0]["reason"], why)
            self.assertEqual(self.lookup(self.boot())["process"]["level"], "L0")

    @skipUnless(hasattr(sys, "monitoring"), "requires CPython 3.12+")
    def test_monitoring_slot_cleanup_contention_and_coexistence(self):
        api = sys.monitoring

        def slots():
            return [(api.get_tool(i), api.get_events(i)) for i in lifecycle._TOOLS]

        initial = slots()
        previous = sys.getprofile()
        try:
            other = lambda *args: None
            sys.setprofile(other)
            self.assertEqual(self.lookup(self.boot())["process"]["level"], "L0")
            self.assertIs(sys.getprofile(), other)
            self.assertEqual(slots(), initial)
            with patch.object(lifecycle, "_TOOLS", ()):
                reason = self.lookup(self.boot())["diagnostics"][0]
                self.assertIn("monitor_busy", reason["errors"])
        finally:
            sys.setprofile(previous)
        with self.assertRaises(ZeroDivisionError):
            self.boot(load=lambda obj: 1 / 0)
        self.assertEqual(slots(), initial)

    def test_legacy_profiler_uses_the_same_decisions_on_its_thread(self):
        with patch.object(lifecycle, "_monitor", None):
            self.assertEqual(self.lookup(self.boot())["process"]["level"], "L0")
            self.assertEqual(self.lookup(self.boot(load=dynamic))["diagnostics"][0]["reason"],
                             "INITIALIZER_DEPENDENCY")
            self.assertEqual(self.lookup(self.boot(capture=registry))["diagnostics"][0]["reason"],
                             "CAPTURE_DEPENDENCY")

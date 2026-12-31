"""Worker-owned warmup holders and precompiled Triton launch metadata."""
import ast
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import test_saved_programs as saved
from vllm_ascend_hotreload.live.bindings import Slots
from vllm_ascend_hotreload.live.executors import Executor, _candidate
from vllm_ascend_hotreload.live.saved_programs import _rebuild


WARMUP = "vllm.model_executor.warmup.jit_warmup"


class DirectProgram(saved.Program):
    def __getitem__(self, grid):
        return self._run


class NativeWarmup(unittest.TestCase):
    def setUp(self):
        module = ModuleType(WARMUP)
        batches = self.batches = []
        context = {}
        self.expression = "n + 1"

        class Trace:
            pass

        class Base:
            def __init__(owner):
                owner._compiled_cache = {}
                trace = owner._dispatch_trace = Trace()
                trace.globals = context
                trace.local_exprs = ()
                trace.field_exprs = (("n", ast.parse(self.expression)),)
                trace.input_names = frozenset({"n"})
                trace.named_parameters = None
                trace.defaults = {}

            def compile_many(owner, keys):
                batches.append(tuple(keys))
                for key in keys:
                    owner.compile(key)

        Base.__module__ = WARMUP
        module.VllmJitKernel = Base
        module._CompileKeyDispatchTrace = Trace
        modules = patch.dict(sys.modules, {WARMUP: module})
        modules.start()
        self.addCleanup(modules.stop)

        class Native(Base):
            def __init__(self):
                raise AssertionError("must not rerun layer setup")

            def dispatch(self, n):
                raise AssertionError("dispatch itself must not execute")

            def compile(self, key):
                self._compiled_cache[key] = DirectProgram(self.kernel), ()

            def executor(self, key):
                return self._compiled_cache[key]

        holder = self.old = object.__new__(Native)
        Base.__init__(holder)
        holder.kernel = NS(arg_names=["n"])
        holder._constexpr_names = ("TILE",)
        holder.compile(1)
        holder.compile(2)
        self.new = NS(arg_names=["n"])
        self.owner = NS(_kernel=holder)

    def prepare(self):
        old = self.old
        route = dict(slot="_kernel", holder=type(old).__module__+"."+type(old).__qualname__,
                     kernel="op", rebuild_abi=dict(names=["n"], constants=[]))
        row = Executor(NS(owner=self.owner), route, {id(old.kernel): (old.kernel, self.new, "op")},
                       {}, {}, None, Slots())
        row.retired = frozenset(id(pair[0]) for pair in old._compiled_cache.values())
        return row

    def test_batch_rebuild_preserves_dispatch_without_old_cache_or_registration(self):
        row = self.prepare()
        fresh = row.holder
        self.assertIsNot(fresh._dispatch_trace, self.old._dispatch_trace)
        self.assertIsNot(fresh._compiled_cache, self.old._compiled_cache)
        self.assertIs(fresh._constexpr_names, self.old._constexpr_names)
        self.assertIs(self.owner._kernel, self.old)
        row.rebuild(Slots())
        row.rebuild(Slots())
        self.assertEqual(self.batches, [(1, 2)])
        for key in (1, 2):
            self.assertIs(fresh.executor(key)[0].src.fn, self.new)
            self.assertIs(self.old.executor(key)[0].src.fn, self.old.kernel)

    def test_reject_changed_dispatch_or_unknown_storage(self):
        self.expression = "n + 2"
        with self.assertRaisesRegex(ValueError, "dispatch changed"):
            self.prepare()
        self.expression = "n + 1"
        self.old.stream = object()
        with self.assertRaisesRegex(ValueError, "unsupported compiled executor state: stream"):
            _candidate(self.old, self.new, {}, None)

    def test_wrong_jit_owner_even_when_no_constants_changed(self):
        row = self.prepare()
        row.cache[2] = DirectProgram(self.old.kernel), ()
        with self.assertRaisesRegex(ValueError, "another kernel"):
            row.rebuild(Slots())
        self.assertIs(self.owner._kernel, self.old)


class IsolatedMetadata(unittest.TestCase):
    def setUp(self):
        state = self.state = saved.Stored()
        self.addCleanup(state.doCleanups)
        state.setUp()

    def test_shared_jit_cache_or_wrong_source_refused_before_compilation(self):
        s = self.state
        old = s.holder.slot
        old.src.fn = s.new
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _rebuild(old, s.old, s.new)
        old.src.fn = s.old
        s.new.device_caches = s.old.device_caches
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _rebuild(old, s.old, s.new)

    def test_failed_compilation_cannot_modify_parent_metadata(self):
        s = self.state
        old = s.holder.slot
        old.src.attrs = {(0,): [("tt.divisibility", 16)]}

        def fail(key, signature, device, constants, options, attrs, warmup):
            signature.clear()
            constants[0,] = "new"
            attrs[0,].clear()
            raise RuntimeError("compiler failed")

        s.new._do_compile = fail
        with self.assertRaisesRegex(RuntimeError, "compiler failed"):
            _rebuild(old, s.old, s.new)
        self.assertEqual(old.src.signature, {"tiles": ("i32", "i32")})
        self.assertEqual(old.src.constants, {})
        self.assertEqual(old.src.attrs, {(0,): [("tt.divisibility", 16)]})

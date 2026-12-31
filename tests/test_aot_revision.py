"""Compiler proof is distinct from eager warmup and Python capture."""
from contextlib import contextmanager
from copy import deepcopy
import os
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.aot import Revision, root_for
from vllm_ascend_hotreload.live.graph_runtime import capture_ok


class Wrapper:
    def __init__(self, compile_prefix="", is_encoder=False):
        self._is_encoder = is_encoder
        self._compile_prefix = compile_prefix
        self._allow_aot_compile = True
        self._compiled_callable = object()
        self.compiled = False
        self.do_not_compile = False

    def modules(self):
        return (self, self.layer)

    def aot_compile(self):
        frame = Translator()
        frame.output = NS(shape_env=NS(guards=[]))
        frame.f_code = Layer.forward.__code__
        frame.symbolic_locals = {"self": NS(value=self.layer)}
        frame.inline_call_()
        return lambda module, x: x + 1


class Translator:
    def inline_call_(self):
        pass


class Layer:
    def forward(self, x):
        return x + 1


class Models(unittest.TestCase):
    def setUp(self):
        root = self.root = Wrapper()
        root.layer = Layer()
        self.before = root.aot_compiled_fn = lambda *a: 0
        root.was_aot_compile_fn_loaded_from_disk = True
        mode = NS(name="FULL")
        root.compilation_config = NS(cudagraph_mode=mode, cache_dir="a", local_cache_dir="b", traced_files={"f"})
        root.vllm_config = NS(compilation_config=root.compilation_config)
        self.runner = NS(model=root, vllm_config=root.vllm_config)
        self.site = NS(owner=root.layer, in_model=True, method=root.layer.forward, dispatch="")
        self.member = NS(target=self.site, calls=0)
        self.patch = NS(members=[self.member], bodies=[Layer.forward],
                        changes={Layer.forward: (None, Layer.forward.__code__)}, digest="variant")
        self.v = Revision(root, self.patch)

        @contextmanager
        def use(_):
            yield

        @contextmanager
        def observe(record, factory):
            self.stream = factory(lambda e: None, str, "full")
            yield

        self.graphs = NS(_observe=observe, labels={"4", "8"}, recapture=self.capture)
        envs = self.envs = ModuleType("vllm.envs")
        envs.VLLM_USE_AOT_COMPILE = True
        envs.VLLM_CACHE_ROOT = "baseline"
        modules = {
            "vllm": NS(envs=envs), "vllm.envs": envs,
            "vllm.config": NS(set_current_vllm_config=use),
            "vllm.compilation.wrapper": NS(TorchCompileWithNoGuardsWrapper=Wrapper),
            "torch": NS(npu=NS(is_current_stream_capturing=lambda: self.capturing)),
            "torch._dynamo.symbolic_convert": NS(InliningInstructionTranslator=Translator)}
        for ctx in (patch.dict(sys.modules, modules), patch.dict(os.environ, RSI_LIVE_EXPERIMENTAL_AOT="1")):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.addCleanup(lambda: self.v.scratch and self.v.scratch.cleanup())

    def capture(self):
        m = self.root
        self.capturing = False
        if m.aot_compiled_fn is None:
            m.aot_compiled_fn = m.aot_compile()
        self.assertEqual(m.aot_compiled_fn(m, 10), 11)
        for i in (4, 8):
            self.stream(i)
            self.capturing = True
            m.aot_compiled_fn(m, 20)
            self.capturing = False

    def test_trace_rebuild_rebind_restore_and_recover_interrupted_undo(self):
        original = self.root._compiled_callable
        self.assertIs(root_for(self.runner, {"a": self.site}), self.root)
        self.assertEqual(self.v.capture(self.graphs), {"4": 1, "8": 1})
        self.assertIs(self.root._compiled_callable, original)
        self.assertTrue(self.v.current())
        self.assertEqual(self.v.report()["traced"], [1])
        self.assertEqual(self.v.report()["warmups"], 1)
        self.assertIs(self.root.aot_compiled_fn, self.v.program)
        self.v.restore()
        self.assertIs(self.root.aot_compiled_fn, self.before)
        self.v.rebind()
        self.assertIs(self.root.aot_compiled_fn, self.v.program)
        self.v.capture(self.graphs)
        self.assertEqual(self.v.report()["traced"], [1])
        self.assertIs(self.root.aot_compiled_fn, self.v.program)
        self.root.aot_compiled_fn = object()
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            self.v.restore()

    def test_warmup_or_same_code_on_another_layer_is_not_proof(self):
        self.root.layer = Layer()
        self.assertIsNone(root_for(self.runner, {"a": self.site}))
        with self.assertRaisesRegex(ValueError, "trace"):
            self.v.capture(self.graphs)
        self.assertIs(self.root.aot_compiled_fn, self.before)
        self.assertEqual(self.member.calls, 0)

    def test_error_cleans_hooks_flags_cache_and_callable(self):
        original = Translator.inline_call_
        def fail():
            self.capture()
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = "temporary"
            raise RuntimeError("failed to record")
        self.graphs.recapture = fail
        old = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.v.capture(self.graphs)
        self.assertIs(Translator.inline_call_, original)
        self.assertNotIn("aot_compile", vars(self.root))
        self.assertIs(self.root.aot_compiled_fn, self.before)
        self.assertTrue(self.root.was_aot_compile_fn_loaded_from_disk)
        self.assertEqual(self.envs.VLLM_CACHE_ROOT, "baseline")
        self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", vars(self.envs))
        self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), old)

    def test_receipt_needs_artifact_and_every_descriptor(self):
        recordings = self.v.capture(self.graphs)
        stats = dict(aot=self.v.report(), calls=1, member_calls=[1], capture_calls=0, member_captures=[0])
        w = dict(compiled=True, graph=dict(kind="full"), recordings=recordings, capture_hits=2,
                 active=dict(digest="variant", stats=stats))
        args = (["a"], self.graphs.labels, {"a"})
        self.assertTrue(capture_ok(w, *args, aot=True))
        self.assertFalse(capture_ok(w, *args))
        for key, v in (("traced", [0]), ("warmups", 0), ("variant", "stale"), ("fresh", False),
                       ("bound", False), ("recordings", {"4": 1})):
            row = deepcopy(w)
            row["active"]["stats"]["aot"][key] = v
            self.assertFalse(capture_ok(row, *args, aot=True), key)
        w["graph"] = dict(kind="mixed", descriptors={
            "4": dict(kind="full", fields={}), "8": dict(kind="segmented", fields={"acl_piece": 0})})
        self.assertFalse(capture_ok(w, *args, aot=True))
        stats["aot"]["pieces"] = ["8"]
        self.assertTrue(capture_ok(w, *args, aot=True))
        stats["joint"] = {"helpers": {"activate": 4}}
        self.assertFalse(capture_ok(w, *args, aot=True))
        stats["aot"]["helpers"] = {"activate": 4}
        self.assertTrue(capture_ok(w, *args, aot=True))

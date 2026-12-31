"""Only a live, verified model call can qualify a method-local JIT import."""
import sys
import types
import unittest
from unittest.mock import patch

from tests import test_runtime_discovery as cases
from vllm_ascend_hotreload.live import discovery
from vllm_ascend_hotreload.managed import definition_plan


CLASS = """class Experts:
    def forward(self, x):
        return self.finish(x)

    def finish(self, x):
        return self.apply_gate(x)

    def apply_gate(self, x):
        if x is not None:
            from MOD import launch as tile
            return tile(x)
        return 0
""".replace("MOD", cases.NAME)


class LocalLauncher(unittest.TestCase):
    setUp = cases.Report.setUp
    load = cases.Report.load
    lookup = cases.Report.lookup
    change = cases.Report.change

    def model(self, source=CLASS):
        before = cases.BASE + "\ndef launch(x):\n    return x + 5\n"
        self.load(before, before.replace("x + 5", "x + 9"))
        self.identity["jit_entry"] = True
        holder = types.ModuleType("vllm_ascend.shared_gate")
        path = self.root / ("gate_" + str(len(list(self.root.glob("gate*.py")))) + ".py")
        path.write_text(source, encoding="utf-8")
        holder.__file__ = str(path)
        sys.modules[holder.__name__] = holder
        exec(compile(source, str(path), "exec"), vars(holder))
        self.runner.model.experts = obj = object.__new__(holder.Experts)
        return obj

    def test_alias_and_direct_import_bind_to_the_same_live_function(self):
        for text in (CLASS, CLASS.replace(" as tile", "").replace("tile(x)", "launch(x)")):
            with self.subTest(alias=" as tile" in text):
                obj = self.model(text)
                self.assertNotIn("launch", obj.forward.__globals__)
                sites, row = self.lookup(graphs=True)
                self.assertTrue(sites, row)
                info = row["process"]
                self.assertEqual(info["local_imports"], 1)
                self.assertEqual(info["level"], "L2")
                self.assertEqual(info["dependencies"]["graph"],
                                 ["Experts.forward", "Experts.finish", "Experts.apply_gate", "launch"])
                self.assertFalse(self.lookup(graphs=True, compiled=True)[0])
                self.assertEqual(obj.forward(2), 7)
                revision = self.change(sites)
                revision.install()
                self.assertEqual(obj.forward(2), 11)
                revision.seal()
                self.assertEqual(obj.forward(2), 11)
                revision.restore()
                self.assertEqual(obj.forward(2), 7)

    def test_lazy_import_is_not_a_global_and_still_needs_a_live_receiver(self):
        obj = self.model()
        self.identity.pop("jit_entry")
        self.assertFalse(self.lookup()[0])
        self.identity["jit_entry"] = True
        sites, row = self.lookup(graphs=True)
        self.assertTrue(sites, row)
        with patch.object(obj, "apply_gate", lambda x: x):
            self.assertFalse(self.lookup()[0])
        with patch.object(obj, "finish", lambda x: x):
            self.assertFalse(self.lookup()[0])
        del self.runner.model.experts
        self.assertFalse(self.lookup()[0])

    def test_aliased_launcher_on_an_idle_host_and_on_a_host_using_it(self):
        obj = self.model()
        self.npu.is_initialized = lambda: False
        worker = self.lookup(graphs=True)[1]["process"]
        host = discovery.process("api", self.identity, [])
        self.assertEqual(host["jit_entry"], worker["jit_entry"])
        host["pid"] += 1
        self.assertFalse(definition_plan._foreign_dependency([host, worker], "worker"))
        active = discovery.process("api", self.identity, [("api", obj)])
        self.assertTrue(active.get("operator_user"))
        self.assertTrue(definition_plan._foreign_dependency([active, worker], "worker"))

    def test_signatures_guard_provider_caller_and_receiver_identity(self):
        obj = self.model()
        sites, row = self.lookup(graphs=True)
        self.assertTrue(sites, row)
        keys = tuple(sorted(sites))
        grant = ((self.identity, keys, [row["process"]["guard"]]),)
        grant = types.SimpleNamespace(payload=("__rsi_bindings__ = " + repr(grant)).encode())
        actor = types.SimpleNamespace(runner=self.runner, worker=None, compiled=False,
                                      graphs=types.SimpleNamespace(plan=[1, 2]))

        def resolve():
            return discovery.resolve_signed(grant, actor, keys)

        self.assertEqual(tuple(resolve()), keys)
        copy = types.ModuleType(cases.NAME)
        vars(copy).update(vars(self.module))
        with patch.dict(sys.modules, {cases.NAME: copy}), self.assertRaises(ValueError):
            self.assertFalse(self.lookup(graphs=True)[0])
            resolve()
        with patch.object(self.module, "launch", lambda x: x), self.assertRaises(ValueError):
            resolve()
        method = type(obj).apply_gate
        code = method.__code__
        try:
            method.__code__ = code.replace()
            with self.assertRaises(ValueError):
                resolve()
        finally:
            method.__code__ = code
        with patch.object(self.runner.model, "experts", type(obj)()), self.assertRaises(ValueError):
            resolve()
        self.assertEqual(tuple(resolve()), keys)

    def test_unverified_imports_cannot_create_a_graph_edge(self):
        for text in (CLASS.replace(cases.NAME, "vllm_ascend.unknown"),
                     CLASS.replace("launch as tile", "other as tile"),
                     CLASS.replace("return tile(x)", "return tile"),
                     CLASS.replace("return tile(x)", "tile = other\n            return tile(x)"),
                     CLASS.replace("return tile(x)", "self.cache = tile\n            return tile(x)"),
                     CLASS.replace("def forward", "def unused")):
            with self.subTest(text=text):
                self.model(text)
                self.assertFalse(self.lookup(graphs=True)[0])
                self.assertNotIn("vllm_ascend.unknown", sys.modules)

    def test_initialization_call_cannot_be_excused_by_a_forward(self):
        self.model(CLASS + "\n    def __init__(self):\n        self.value = self.finish(1)\n")
        sites, report = self.lookup(graphs=True)
        self.assertFalse(sites)
        self.assertEqual(report["diagnostics"][0]["reason"], "INITIALIZER_DEPENDENCY")
        self.assertEqual(report["diagnostics"][0]["chain"],
                         ["Experts.__init__", "Experts.finish", "Experts.apply_gate", "launch"])

"""A model method may call optional scratch helpers without an eager forward edge."""

import asyncio
import importlib.util
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from weakref import ref

from vllm_ascend_hotreload.live import discovery, packages
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.managed import definition_plan, restart, source

try:
    import torch
except ImportError:
    torch = None

MODEL = "vllm_ascend.helper_model"
OPS = "vllm_ascend.helper_ops"
LEAF = """\
def project(x):
    return x * 2
"""
UPDATED = """\
def project(x, *, scratch=None):
    return x * 2 if scratch is None else x * 2 + scratch
"""
BEFORE = """\
def combine(x, *, scale=1):
    return project(x) * scale

class Layer:
    def mix(self, x):
        return combine(x)
"""
AFTER = """\
def combine(x, *, scale=1, scratch=None):
    return project(x, scratch=scratch) * scale

class Layer:
    def mix(self, x):
        return combine(x, scratch=3)
"""


class Helpers(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.npu = SimpleNamespace(is_initialized=lambda: False, is_current_stream_capturing=lambda: False)
        modules = patch.dict(sys.modules, torch=SimpleNamespace(npu=self.npu), vllm_ascend=ModuleType("vllm_ascend"))
        modules.start()
        self.addCleanup(modules.stop)
        self.files = []
        self.api = SimpleNamespace()
        self.graphs = True
        self.compiled = False
        self.reports = {}

    def load(self, name, before, after=None):
        relative = name.replace(".", "/") + ".py"
        path = self.root / relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(before.encode())
        spec = importlib.util.spec_from_file_location(name, path)
        mod = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if after is not None:
            self.files.append(restart.File(relative, before.encode(), after.encode()))
        return mod

    def install(self, *, split=False, before=BEFORE, after=AFTER, updated=UPDATED):
        a, b = LEAF, updated
        if split:
            self.ops = self.load(OPS, a, b)
            a = b = f"from {OPS} import project\n"
        self.model = self.load(MODEL, a + before, b + after)
        self.layer = self.model.Layer()
        self.runner = SimpleNamespace(get_model=lambda: SimpleNamespace(
            named_modules=lambda remove_duplicate: [("block", self.layer)]))

    def publish(self, group, site):
        data = group.payload(site)
        self.grant = SimpleNamespace(payload=data, digest=sha256(data).hexdigest())
        return self.grant.digest

    async def lookup(self, request):
        ident = request["identity"]
        _, row = discovery.discover_definition(self.runner, ident, graphs=self.graphs, compiled=self.compiled)
        host = discovery.process("api", ident, [("api", self.api)])
        host["pid"] += 1
        self.reports[ident["module"] + "." + ident["qualname"]] = ident, host, row["process"]
        return source.joined_targets({"matches": [], "processes": [host]},
                                     source.worker_targets([{**row, "rank": 0}]))

    def plan(self, *, target="model.block.mix"):
        frozen = restart.Snapshot("a" * 40, tuple(self.files))
        workspace = SimpleNamespace(base=frozen.base_tree, root=self.root, publish=self.publish)
        result = asyncio.run(definition_plan.resolve(workspace, {"auto_resolve": True}, 0, self.lookup, frozen=frozen))
        self.assertEqual(result["code"], "OK")
        self.assertEqual(result["spec"]["targets"], [target])
        self.targets = tuple(result["spec"]["targets"])
        self.participant = SimpleNamespace(runner=self.runner, worker=None, compiled=self.compiled,
                                           graphs=SimpleNamespace(plan=self.graphs))
        return result

    def build(self, result):
        sites = discovery.resolve_signed(self.grant, self.participant, self.targets)
        spec = result["spec"]
        plan = Plan("python", spec["site"], spec["variant"], ("L0",), (), False, self.targets)
        with patch.object(packages.approved, "resolve", return_value=self.grant):
            return packages.build_family(plan, sites)

    def check_swap(self, split):
        self.install(split=split)
        old_method, old_combine, old_project = self.layer.mix, self.model.combine, self.model.project
        old_code, old_kw = old_project.__code__, old_combine.__kwdefaults__
        result = self.plan()
        expected = {MODEL + ".combine", (OPS if split else MODEL) + ".project"}
        self.assertEqual(set(result["source"]["model_helpers"]), expected)
        for symbol in expected:
            _, host, worker = self.reports[symbol]
            self.assertTrue(host["device_uninitialized"])
            self.assertEqual(host["model_helper"], symbol)
            self.assertEqual(worker["dependencies"]["graph"][0], MODEL + ".Layer.mix")
            self.assertEqual(worker["level"], "L2" if self.graphs else "L0")
        revision = self.build(result)
        revision.install()
        try:
            self.assertEqual(old_method(4), 11)
            self.assertEqual(old_combine(4, scale=2), 16)
            self.assertEqual(old_project(4), 8)
            self.assertIs(self.model.combine, old_combine)
            self.assertIs(self.model.project, old_project)
            if split:
                self.assertIs(self.ops.project, old_project)
            revision.seal()
            self.assertEqual(old_method(4), 11)
        finally:
            revision.restore()
        self.assertIs(old_project.__code__, old_code)
        self.assertIs(old_combine.__kwdefaults__, old_kw)
        self.assertEqual(old_method(4), 8)

    def test_one_file_graph_sensitive(self):
        self.check_swap(False)

    def test_unchanged_direct_import_to_second_file_eager(self):
        self.graphs = False
        self.check_swap(True)

    def single_helper(self):
        self.install(after=BEFORE.replace("project(x) * scale", "scale * project(x)"), updated=LEAF)
        return "runner.function." + MODEL + ".combine"

    def test_body_only_edit_signs_unchanged_caller_without_rewriting_it(self):
        target = self.single_helper()
        original = self.model.combine
        old_body, caller_body = original.__code__, self.layer.mix.__func__.__code__
        result = self.plan(target=target)
        self.assertEqual(result["source"]["strategy"], "swap_definition")
        self.assertEqual([m["qualname"] for m in result["source"]["definitions"]], ["combine"])
        ident, host, worker = self.reports[MODEL + ".combine"]
        self.assertEqual(ident["model_callers"], [MODEL + ".Layer.mix"])
        self.assertTrue(host["device_uninitialized"])
        self.assertEqual(worker["model_callers"], {"Layer.mix": 1})
        self.assertEqual(worker["dependencies"]["graph"], [MODEL + ".Layer.mix", "combine"])
        revision = self.build(result)
        revision.install()
        try:
            self.assertIs(original, self.model.combine)
            self.assertIsNot(original.__code__, old_body)
            self.assertIs(self.layer.mix.__func__.__code__, caller_body)
            self.assertEqual(self.layer.mix(2), 4)
            self.assertEqual(revision.calls, 1)
            revision.seal()
            self.assertEqual(self.layer.mix(2), 4)
        finally:
            revision.restore()
        self.assertIs(original.__code__, old_body)
        self.assertIs(self.layer.mix.__func__.__code__, caller_body)

    def test_unchanged_caller_must_be_live_and_unchanged_before_prepare(self):
        target = self.single_helper()
        revision = self.build(self.plan(target=target))
        discovery.check_owners(self.runner, None, revision.members)
        self.layer = self.model.Layer()
        with self.assertRaisesRegex(ValueError, "model caller changed"):
            discovery.check_owners(self.runner, None, revision.members)
        with self.assertRaisesRegex(ValueError, "changed since discovery"):
            discovery.resolve_signed(self.grant, self.participant, self.targets)
        self.layer.mix = self.model.Layer().mix
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(target=target)
        del self.layer.mix
        self.model.Layer.mix.__code__ = self.model.Layer.mix.__code__.replace(co_consts=(None, 7))
        with self.assertRaises(restart.NeedsRebuild):
            self.plan(target=target)

    def test_unchanged_caller_in_foreign_process_blocks_helper(self):
        target = self.single_helper()
        for api in (SimpleNamespace(callback=self.layer.mix), SimpleNamespace(layer=self.layer)):
            with self.subTest(api=api), self.assertRaises(restart.NeedsRebuild):
                self.api = api
                self.plan(target=target)
            self.assertTrue(self.reports[MODEL + ".combine"][1]["operator_user"])

    def test_body_only_edit_used_at_startup_never_gets_the_model_exemption(self):
        source = BEFORE + "\nclass Init:\n    def __init__(self):\n        self.constant = combine(2)\n"
        self.install(before=source, after=source.replace("project(x) * scale", "scale * project(x)"),
                     updated=LEAF)
        with self.assertRaises(restart.NeedsRebuild) as rejected:
            self.plan()
        self.assertEqual(rejected.exception.report["blockers"][0]["code"], "INITIALIZER_DEPENDENCY")

    @unittest.skipUnless(torch, "CPU torch unavailable")
    def test_new_workspace_reaches_the_imported_helper_and_retires_on_undo(self):
        sys.modules["torch"] = torch
        init = "class Layer:\n    def __init__(self):\n        self.width = 2"
        before = "import torch\n" + BEFORE.replace("class Layer:", init)
        changed = init + "\n        self.work = torch.empty((self.width,), device='cpu')"
        after = "import torch\n" + AFTER.replace("class Layer:", changed).replace("scratch=3", "scratch=self.work")
        updated = ("def project(x, *, scratch=None):\n"
                   "    if scratch is None:\n        return 2 * x\n"
                   "    scratch.fill_(x)\n    return scratch.sum().item()\n")
        with patch.object(torch, "npu", self.npu, create=True):
            self.install(split=True, before=before, after=after, updated=updated)
            revision = self.build(self.plan())
            revision.install()
            try:
                tensor = ref(self.layer.work)
                self.assertEqual(self.layer.mix(4), 8)
                self.assertEqual(self.layer.work.tolist(), [4, 4])
                self.assertEqual(self.layer.mix(7), 14)
                self.assertIs(self.layer.work, tensor())
                self.assertEqual(self.layer.work.tolist(), [7, 7])
                revision.seal()
            finally:
                revision.restore()
            self.assertFalse(hasattr(self.layer, "work"))
            self.assertEqual(self.layer.mix(4), 8)
            receipt = revision.joint.retire_workspace()
            self.assertEqual(receipt["retained_tensor_bytes"], 0)
            self.assertIsNone(tensor())

    def test_live_references_still_block(self):
        self.install()
        self.api.callback = self.model.combine
        with self.assertRaises(restart.NeedsRebuild) as caught:
            self.plan()
        self.assertEqual(caught.exception.report["blockers"][0]["code"], "EXTERNAL_DEPENDENCY")

    def test_indirect_host_user_and_ambiguous_import_still_block(self):
        self.install(split=True)
        alias = self.load("vllm_ascend.host_consumer", f"from {MODEL} import combine as call_projection\n"
                          "class Api:\n    def run(self, x):\n        return call_projection(x)")
        self.api = alias.Api()
        with self.assertRaises(restart.NeedsRebuild):
            self.plan()
        self.assertTrue(self.reports[OPS + ".project"][1]["operator_user"])
        self.api = SimpleNamespace(callbacks=[self.model.combine])
        with self.assertRaises(restart.NeedsRebuild):
            self.plan()
        self.assertTrue(self.reports[OPS + ".project"][1]["operator_user"])
        self.api = SimpleNamespace()
        alias.untracked_projection = self.ops.project
        with self.assertRaises(restart.NeedsRebuild):
            self.plan()

    def test_all_ranks_must_agree_and_cold_host_must_be_a_different_process(self):
        self.install()
        self.plan()
        symbol = MODEL + ".combine"
        ident, host, worker = self.reports[symbol]
        for update in ({"model_helper": None}, {"pid": worker["pid"]}, {"incomplete": True},
                       {"operator_user": True}, {"device_uninitialized": False}):
            with self.subTest(update=update):
                self.assertTrue(definition_plan._foreign_dependency(
                    [{**host, **update}, worker], "worker", model_helper=symbol))
        self.assertTrue(definition_plan._foreign_dependency(
            [host, worker, {**worker, "model_helper": None}], "worker", model_helper=symbol))
        for roots in ([], [MODEL + ".Layer.other"]):
            missing = {**ident, "model_callers": roots}
            sites, _ = discovery.discover_definition(self.runner, missing, graphs=True)
            self.assertFalse(sites)
        sites, _ = discovery.discover_definition(self.runner, ident, compiled=True, graphs=True)
        self.assertFalse(sites)

    def test_other_model_method_using_helper_during_initialization_still_blocks(self):
        self.install()
        self.plan()
        ident, *_ = self.reports[MODEL + ".combine"]
        addon = self.load("vllm_ascend.runtime_cache", f"from {MODEL} import combine\n"
                          "class Cache:\n    def __init__(self):\n        self.seed = combine(2)")
        self.layer.cache = addon.Cache()
        sites, report = discovery.discover_definition(self.runner, ident, graphs=True)
        self.assertFalse(sites)
        self.assertIn("INITIALIZER_DEPENDENCY", {row["reason"] for row in report["diagnostics"]})

    def test_helper_guard_and_import_rechecked_before_prepare(self):
        self.install(split=True)
        self.plan()
        self.model.project = lambda x: x
        with self.assertRaises(ValueError):
            discovery.resolve_signed(self.grant, self.participant, self.targets)
        self.model.project = self.ops.project
        self.runner.callback = self.ops.project
        with self.assertRaisesRegex(ValueError, "model helper"):
            discovery.resolve_signed(self.grant, self.participant, self.targets)

    def test_no_new_permission_when_optional_abi_is_not_preserved(self):
        for replacement in ("scratch", "scratch=None, required", "scratch=None, **kwargs"):
            with self.subTest(replacement=replacement):
                self.files.clear()
                self.install(after=AFTER.replace("scratch=None", replacement, 1))
                with self.assertRaises(restart.NeedsRebuild):
                    self.plan()

    def test_cannot_assume_imported_api_is_inactive(self):
        self.install()
        self.npu.is_initialized = lambda: True
        self.npu.device_count = lambda: 1
        self.npu.memory_allocated = lambda device: 512
        with self.assertRaises(restart.NeedsRebuild):
            self.plan()
        self.npu.memory_allocated = lambda device: 0
        self.plan()
        del self.npu.is_initialized
        with self.assertRaises(restart.NeedsRebuild):
            self.plan()


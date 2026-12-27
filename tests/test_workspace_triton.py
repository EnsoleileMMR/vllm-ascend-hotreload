"""CPU JIT double. Checks owner, ABI, binding and branch evidence, never claims NPU execution."""
import asyncio
import inspect
import linecache
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from vllm_ascend_hotreload import triton_live as live
from vllm_ascend_hotreload.managed import definition_plan, restart
from vllm_ascend_hotreload.managed.controller import _validate
from vllm_ascend_hotreload.managed.source import analyze
from vllm_ascend_hotreload.managed.triton_edit import build_edit, find_kernels
from vllm_ascend_hotreload.triton_variants import Recipe

BASE = """
@triton.jit
def primary(x, TILE):
    return 'first'

@triton.jit
def sibling(x, TILE):
    return 'second'

def dispatch(x, choice):
    if choice:
        return primary[(1,)](x, TILE=4)
    return sibling[(1,)](x, TILE=4)
"""


class Jit:
    def __init__(self, fn):
        self.fn = fn
        self.arg_names = list(inspect.signature(fn).parameters)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        def invoke(*args, **kw):
            return NS(hash=self.fn(*args, **kw))
        return invoke


class TritonWorkspace(unittest.TestCase):
    def setUp(self):
        self.owner = owner = ModuleType("registered_leaf")
        owner.triton = NS(jit=Jit)
        self.enterContext(patch.dict(sys.modules, {owner.__name__: owner}))
        fn = "<test_workspace_triton.py>"
        linecache.cache[fn] = (len(BASE), None, BASE.splitlines(True), fn)
        self.addCleanup(linecache.cache.pop, fn, None)
        exec(compile(BASE, fn, "exec"), vars(owner))
        self.original = owner.primary
        self.sibling = owner.sibling
        self.capture = False
        self.tensor = NS(shape=(1, 4))

        def recipe(variant):
            targets = [live.Launch(owner, name, "dispatch", ("x", "TILE"), lambda: None)
                       for name in ("primary", "sibling")]

            def probe(launchers):
                self.assertEqual(launchers["primary"][(1,)](self.tensor, TILE=4).hash, "new")
                self.assertEqual(launchers["sibling"][(1,)](self.tensor, TILE=4).hash, "second")
                self.assertIs(owner.primary, self.original)
            return targets, probe, lambda: self.capture, [owner]

        self.entry = Recipe(("variant",), recipe, None, owner.__name__, ("primary", "sibling"))
        self.enterContext(patch.object(live, "catalog", return_value={"fixture": self.entry}))
        self.edit = analyze("registered_leaf.py", BASE, BASE.replace("'first'", "'new'"))

    def test_fresh_jit_and_evidence_only_for_edited_symbol(self):
        edit = self.edit
        self.assertEqual(edit.kind, "triton")
        self.assertEqual(find_kernels(edit.identity(), None), ["fixture"])
        proposal = build_edit("fixture", edit.identity(), edit.source)
        candidate = live.prepare_signed("fixture", "f"*64, proposal)
        self.assertEqual(candidate.stats()["calls"], 0)
        candidate.install()
        self.capture = True
        self.assertEqual(self.owner.dispatch(self.tensor, False).hash, "second")
        self.assertEqual((candidate.calls, candidate.capture_calls), (0, 0))
        self.assertEqual(self.owner.dispatch(self.tensor, True).hash, "new")
        self.assertEqual((candidate.calls, candidate.capture_calls), (1, 1))
        self.assertEqual(candidate.stats()["edited_symbol"], "primary")
        self.assertEqual(candidate.stats()["recorded_launches"], {"sibling": 1, "primary": 1})
        candidate.restore()
        self.assertIs(self.owner.primary, self.original)
        self.assertIs(self.owner.sibling, self.sibling)
        self.assertEqual(self.owner.dispatch(self.tensor, True).hash, "first")

    def test_undeclared_inline_caller_blocks_partial_update(self):
        exec("@triton.jit\ndef outer(x, TILE):\n    return primary(x, TILE)", vars(self.owner))
        self.assertEqual(find_kernels(self.edit.identity(), None), [])
        with self.assertRaisesRegex(ValueError, "undeclared"):
            build_edit("fixture", self.edit.identity(), self.edit.source)

    def test_wrong_signature_and_unloaded_owner_refused(self):
        with self.assertRaisesRegex(ValueError, "signature"):
            build_edit("fixture", self.edit.identity(), self.edit.source.replace("TILE", "OTHER"))
        del self.owner.sibling
        self.assertEqual(find_kernels(self.edit.identity(), None), [])

    def inline(self, extra=""):
        helpers = """
@triton.jit
def leaf(x):
    return 'first'

@triton.jit
def middle(x):
    return leaf(x)
"""
        text = helpers + BASE.replace("return 'first'", "return middle(x)") + extra
        fn = "<test_workspace_inline.py>"
        linecache.cache[fn] = (len(text), None, text.splitlines(True), fn)
        self.addCleanup(linecache.cache.pop, fn, None)
        exec(compile(text, fn, "exec"), vars(self.owner))
        self.original, self.sibling = self.owner.primary, self.owner.sibling
        return analyze("registered_leaf.py", text, text.replace("'first'", "'new'"))

    def test_transitive_inline_rebuild_preserves_original_dependencies(self):
        import gc
        gc.collect()
        initial = set(k for k in linecache.cache if k.startswith("<ascend-hr-triton-"))
        edit = self.inline()
        self.assertEqual(find_kernels(edit.identity(), None), ["fixture"])
        proposal = build_edit("fixture", edit.identity(), edit.source)
        active = live.prepare_signed("fixture", "a"*64, proposal)
        self.assertEqual(active.stats()["rebuilt_chain"], ["leaf", "middle", "primary"])
        active.install()
        self.assertEqual(self.owner.dispatch(self.tensor, False).hash, "second")
        self.assertEqual(active.calls, 0)
        self.assertEqual(self.owner.dispatch(self.tensor, True).hash, "new")
        self.assertEqual(self.owner.leaf(self.tensor), "first")
        self.assertEqual(active.calls, 1)
        active.restore()
        self.assertEqual(self.owner.dispatch(self.tensor, True).hash, "first")
        del proposal, active
        gc.collect()
        self.assertEqual(set(k for k in linecache.cache if k.startswith("<ascend-hr-triton-")), initial)

    def test_auto_route_selects_verified_jit_and_no_partial_grant(self):
        msg = {"action": "plan", "worktree": "/edit", "auto_resolve": True}
        self.assertIsNone(_validate(msg))
        for selection in ({"file": "x.py"}, {"site": "fixture"}, {"restart_equivalent": True},
                          {"auto_resolve": False}, {"auto_resolve": 1}):
            self.assertEqual(_validate({**msg, **selection}), "INVALID_FIELDS")
        workspace = NS(root=Path("/edit"), base="a"*40, publish=Mock(return_value="c"*64))
        changed = BASE.replace("'first'", "'new'")
        row = restart.File("registered_leaf.py", BASE.encode(), changed.encode())
        frozen = restart.Snapshot("b"*40, (row,))

        async def lookup(body):
            self.assertEqual(body["identity"], self.edit.identity())
            return {"code": "OK", "matches": find_kernels(body["identity"], body["checkout"])}

        with patch.object(definition_plan, "freeze", return_value=frozen):
            result = asyncio.run(definition_plan.resolve(workspace, msg, 0, lookup))
            self.assertEqual(result["spec"], {"kind": "triton", "variant": "c"*64, "site": "fixture"})
            self.assertEqual(result["source"]["snapshot"], frozen.id)
            self.assertEqual(result["source"]["scope"], "triton_worktree")
            current = {"base_revision": 0, "source": result["source"]}
            again = asyncio.run(definition_plan.resolve(workspace, msg, 1, lookup, current=current))
            self.assertEqual(again["code"], "NOOP")
            with self.assertRaises(restart.NeedsRebuild):
                asyncio.run(definition_plan.resolve(workspace, msg, 0, lookup, approval={"profile": "cold"}))
        workspace.publish.assert_called_once_with(self.edit, "fixture")
        with self.assertRaises(restart.NeedsRebuild):
            restart.analyze(frozen)
        py = restart.File("worker.py", b"def helper(x): return x", b"def helper(x): return x+1")
        with patch.object(definition_plan, "freeze", return_value=restart.Snapshot("b"*40, (row, py))):
            with self.assertRaises(restart.NeedsRebuild) as error:
                asyncio.run(definition_plan.resolve(workspace, msg, 0, lookup))
            self.assertEqual(error.exception.report["blockers"][0]["code"], "MIXED_JIT_SCOPE")
        workspace.publish.assert_called_once()

    def test_inline_fanout_and_caller_drift_are_rejected(self):
        edit = self.inline()
        wrong = edit.identity()
        wrong["jit_baseline"]["middle"] = "0" * 64
        self.assertEqual(find_kernels(wrong, None), [])
        edit = self.inline("\n@triton.jit\ndef another(x):\n    return leaf(x)\n")
        self.assertEqual(find_kernels(edit.identity(), None), [])

    def test_inline_external_alias_is_not_left_stale(self):
        edit = self.inline()
        extra = ModuleType("vllm_ascend.other")
        extra.alias = self.owner.middle
        with patch.dict(sys.modules, {extra.__name__: extra}):
            self.assertEqual(find_kernels(edit.identity(), None), [])

    def test_jit_do_not_specialize_preserved_only_for_unchanged_literal_names(self):
        from vllm_ascend_hotreload.managed.planner import Rejected
        for decorator in ("triton.jit(do_not_specialize=['x'])", "triton.jit(do_not_specialize=('x',))"):
            old = BASE.replace("@triton.jit", "@" + decorator)
            edit = analyze("registered_leaf.py", old, old.replace("'first'", "'new'"))
            self.assertEqual(edit.kind, "triton")
            self.assertIn("do_not_specialize", edit.source)
            with self.assertRaises(Rejected):
                analyze("registered_leaf.py", old, old.replace("'x'", "'TILE'"))
        for setting in ("['absent']", "dynamic()", "[1]"):
            old = BASE.replace("@triton.jit", "@triton.jit(do_not_specialize=" + setting + ")")
            with self.assertRaises(Rejected):
                analyze("registered_leaf.py", old, old.replace("'first'", "'new'"))

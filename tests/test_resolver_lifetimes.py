"""The resolver must not own a completed candidate until the next cyclic GC."""

import ast
from contextlib import contextmanager
import gc
import unittest
import weakref

from vllm_ascend_hotreload.managed import changes, restart, source


@contextmanager
def deferred_collection():
    previous = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if previous:
            gc.enable()


class ResolverLifetimes(unittest.TestCase):
    def test_nested_functions_leave_with_the_result(self):
        raw = "class A:\n    class B:\n        def fn(self):\n            return 17"
        with deferred_collection():
            functions, _ = source._read_functions(raw)
            self.assertEqual(set(functions), {"A.B.fn"})
            node = weakref.ref(functions["A.B.fn"])
            del functions
            self.assertIsNone(node())

    def test_alias_checks_release_temporary_bindings(self):
        class Identifier(str):
            pass
        with deferred_collection():
            node = ast.parse("def f(self):\n    x, (y, z) = self.x, (self.y, self.z)\n    y.zero_()")
            dest = node.body[0].body[0].targets[0].elts[1].elts[0]
            dest.id = Identifier("y")
            name = weakref.ref(dest.id)
            self.assertTrue(restart._borrowed_writes(node))
            del node, dest
            self.assertIsNone(name())

    def test_recursive_launch_choice_does_not_retain_module(self):
        with deferred_collection():
            tree = ast.parse("kernel = f if a else g if b else h\nkernel[grid](x)")
            module = changes.Module("m", tree, {}, {}, [], False, {})
            ref = weakref.ref(module)
            expected = {"m.f", "m.g", "m.h"}
            refs, launches = changes._names(module, "call", tree.body, expected)
            self.assertEqual((refs, launches), (expected, expected))
            del module
            self.assertIsNone(ref())

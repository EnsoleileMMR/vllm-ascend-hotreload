"""Live references are discovered and guarded only on management operations."""
from functools import partial
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.bindings import Slots, references, _MISSING


class Bindings(unittest.TestCase):
    def setUp(self):
        scope = patch.dict(sys.modules)
        scope.start()
        self.addCleanup(scope.stop)
        self.mod = ModuleType("vllm_ascend.bindings_test")
        sys.modules[self.mod.__name__] = self.mod
        exec("""
class Launch:
    def run(self):
        return self
class Box:
    __slots__ = ('entry', 'empty')
    @property
    def poison(self):
        raise AssertionError('lookup ran an arbitrary property')
old, new = Launch(), Launch()
def make(k):
    def read():
        return k
    return read
closed = make(old)
def defaults(kernel=old, *, other=old):
    return kernel, other
box = Box()
box.entry = old
cached = old.run
""", vars(self.mod))
        self.before = self.mod.old
        self.after = self.mod.new
        self.replacements = {id(self.before): (self.before, self.after, "kernel")}

    def test_closure_defaults_bound_launcher_and_slot_are_reversible(self):
        m = self.mod
        cached = m.cached
        root = NS(shared=partial(m.defaults, self.before, other=self.before))
        m.alias = root.shared
        original = root.shared
        plan = references(self.replacements, (root,))
        for toggle, expected in ((True, self.after), (False, self.before)):
            plan.write(toggle)
            self.assertIs(m.closed(), expected)
            self.assertIs(m.cached(), expected)
            self.assertIs(m.box.entry, expected)
            self.assertFalse(hasattr(m.box, "empty"))
            self.assertEqual(m.defaults(), (expected,) * 2)
            self.assertEqual(m.alias(), (expected,) * 2)
            self.assertIs(m.alias, root.shared)
        self.assertIs(m.cached, cached)
        self.assertIs(m.alias, original)

    def test_launcher_globals_and_module_share_one_write_and_undo(self):
        # A dispatch closure can retain the defining namespace itself.
        m = self.mod
        m.dispatch = m.make(vars(m))
        independent = dict(vars(m))
        root = NS(namespace=vars(m), copy=independent)
        plan = references(self.replacements, (root,))
        self.assertIn((id(m), "old"), plan.entries)
        self.assertNotIn((id(vars(m)), "old"), plan.entries)
        for active, expected in ((True, self.after), (False, self.before)):
            plan.write(active)
            self.assertIs(m.dispatch()["old"], expected)
            self.assertIs(independent["old"], expected)

    def test_preplanned_module_entry_is_not_rediscovered_through_its_dict(self):
        m = self.mod
        m.launcher_globals = vars(m)
        for owner in (m, vars(m)):
            slots = Slots()
            slots.add(owner, "old", self.after)
            extra = references(self.replacements, (vars(m),), skip=slots.entries)
            self.assertFalse({(id(m), "old"), (id(vars(m)), "old")} & extra.entries.keys())
            slots.entries.update(extra.entries)
            slots.write(True)
            reverse = {id(self.after): (self.after, self.before, "kernel")}
            late = references(reverse, skip=slots.entries, rollback=True)
            self.assertNotIn((id(vars(m)), "old"), late.entries)
            self.assertNotIn((id(m), "old"), late.entries)
            slots.write(False)
            self.assertIs(m.old, self.before)

    def test_dispatch_override_keeps_original_public_argument_order(self):
        module = sys.modules["vllm.triton_utils.dispatcher"] = ModuleType("vllm.triton_utils.dispatcher")
        exec("class KernelOverride: pass", vars(module))
        wrapper = self.mod.dispatch = module.KernelOverride()
        wrapper._impl = wrapper.func = self.before
        wrapper.arg_names = self.before.arg_names = ("x", "y")
        wrapper._forward_by_name = True
        self.after.arg_names = ("a", "b")
        plan = references(self.replacements)
        plan.write(True)
        self.assertIs(wrapper.func, self.after)
        self.assertIs(wrapper._impl, self.after)
        self.assertEqual(wrapper.arg_names, ("x", "y"))
        self.assertFalse(wrapper._forward_by_name)
        plan.write(False)
        self.assertTrue(wrapper._forward_by_name)
        self.assertIs(wrapper._impl, self.before)

    def test_slotted_warmup_keeps_the_old_executor_only_for_undo(self):
        m = self.mod
        exec("""
class Cached:
    __slots__ = ('_compiled_cache', '_kernel_arg_names')
class Warm(Cached):
    __slots__ = ('kernel',)
warm = Warm()
warm.kernel = old
warm._kernel_arg_names = ('x',)
warm._compiled_cache = {'device': object()}
""", vars(m))
        original = m.warm._compiled_cache
        self.after.arg_names = ["x", "scale"]
        plan = references(self.replacements)
        plan.write(True)
        self.assertIs(m.warm.kernel, self.after)
        self.assertEqual(m.warm._kernel_arg_names, ("x", "scale"))
        self.assertEqual(m.warm._compiled_cache, {})
        m.warm._compiled_cache["trial"] = object()
        plan.write(False)
        self.assertIs(m.warm.kernel, self.before)
        self.assertIs(m.warm._compiled_cache, original)
        self.assertEqual(m.warm._kernel_arg_names, ("x",))
        self.assertEqual(list(original), ["device"])

    def test_tuple_keyed_by_a_kernel_cannot_silently_keep_an_old_executable(self):
        key = ("npu", (self.before, 0))
        self.mod.registry = {key: object()}
        with self.assertRaisesRegex(ValueError, "registry key"):
            references(self.replacements)
        self.assertIs(next(iter(self.mod.registry)), key)

    def test_shared_cache_and_registry_aliases_follow_one_generation(self):
        m = self.mod
        cache = {"device": object()}
        m.registry = {("npu", 0): self.before}
        m.alias = (cache, self.before)
        m.warm = NS(kernel=self.before, _compiled_cache=cache)
        m.second = NS(kernel=self.before, _compiled_cache=cache)
        plan = references(self.replacements)
        plan.write(True)
        self.assertIs(m.registry["npu", 0], self.after)
        self.assertIs(m.alias[0], m.warm._compiled_cache)
        self.assertIs(m.second._compiled_cache, m.alias[0])
        self.assertIs(m.alias[1], self.after)
        self.assertEqual(m.alias[0], {})
        m.alias[0]["candidate"] = object()
        plan.write(False)
        self.assertIs(m.alias[0], cache)
        self.assertIs(m.warm._compiled_cache, cache)
        self.assertIs(m.second._compiled_cache, cache)
        self.assertEqual(list(cache), ["device"])
        self.assertIs(m.registry["npu", 0], self.before)

    def test_stale_owner_blocks_the_entire_write_set(self):
        plan = references(self.replacements)
        self.mod.box.entry = object()
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            plan.write(True)
        self.assertIs(self.mod.old, self.before)
        self.assertFalse(plan.written)

    def test_deleted_kernel_cannot_survive_in_a_closure(self):
        with self.assertRaisesRegex(ValueError, "removed definition"):
            references({id(self.before): (self.before, _MISSING, "kernel")})

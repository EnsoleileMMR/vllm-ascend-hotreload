"""Unit checks for the direct-program path. No compiler or NPU is required."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from vllm_ascend_hotreload.live.bindings import Slots
from vllm_ascend_hotreload.live.definitions import _Member
from vllm_ascend_hotreload.live.saved_programs import SavedPrograms, _rebuild


class Program:
    def __init__(self, fn):
        self.src = NS(fn=fn, signature={"tiles": ("i32", "i32")}, constants={}, attrs={})
        self.function = id(self)
        self._run = lambda *args: 17

    def _init_handles(self):
        pass


class Jit:
    signature = "tiles"
    constexprs = ()
    pre_run_hooks = ()

    def __init__(self):
        self.device_caches = {0: ({}, {}, "device", NS(parse_options=lambda x: x), None)}

    def _do_compile(self, key, signature, device, constants, options, attrs, warmup):
        self.options = options
        program = Program(self)
        self.device_caches[device][0][key] = program
        return program


class Holder:
    def initialize(self):
        pass

    def launch(self):
        return self.slot._run(1, 1, 1, 0, self.slot.function)


class Stored(unittest.TestCase):
    def setUp(self):
        runtime = NS(driver=NS(active=NS(get_current_device=lambda: 0)))
        jit = NS(JITFunction=Jit, compute_cache_key=lambda index, spec, options: "key")
        mods = {"triton.compiler.compiler": NS(CompiledKernel=Program),
                "triton.runtime": runtime, "triton.runtime.jit": jit,
                "torch": NS(npu=NS(is_current_stream_capturing=lambda: True))}
        ctx = patch.dict(sys.modules, mods)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.old, self.new = Jit(), Jit()
        holder = self.holder = Holder()
        holder.slot = holder.alias = Program(self.old)
        cache, keys, *_ = self.old.device_caches[0]
        cache["key"] = holder.slot
        keys[((), "{'debug': False}")] = "key"
        keys["other backend metadata"] = "info"
        self.link = {id(self.old): (self.old, self.new, "op")}
        self.sites = {"receiver": NS(owner=holder, method=holder.initialize)}
        name = Holder.__module__ + ".Holder.initialize"
        self.recipe = dict(launches=["op"], dependencies={name: ["alias"], "alias": ["op"]},
                           changes=[dict(symbol=name, kind="python", operation="observe")])

    def test_direct_launch_count_is_not_a_python_hit(self):
        saved = SavedPrograms(self.recipe, self.sites, self.link)
        self.assertEqual(len(saved.reverse), 1)
        self.assertEqual(self.new.options, {"debug": False})
        observer = _Member(self.sites["receiver"], "receiver")
        observer.direct = saved.counters["receiver"]
        records = []
        joint = NS(probes=Slots(), trace=None, retired_calls=0, unidentified=0,
                   _record_program=lambda *args: records.append(args))
        fresh, old, symbol = next(iter(saved.reverse.values()))
        saved.probe(joint, fresh, old, symbol)
        joint.probes.write(True)
        self.assertEqual(observer.calls, 0)
        self.assertEqual(fresh._run(1, 1, 1, 0, fresh.function), 17)
        self.assertEqual((observer.calls, observer.capture_calls, observer.python_calls), (1, 1, 0))
        old._run(1, 1, 1, 0, old.function)
        fresh._run(1, 1, 1, 0, -1)
        self.assertEqual((joint.retired_calls, joint.unidentified), (1, 1))
        saved.local.jit = True
        fresh._run(1, 1, 1, 0, fresh.function)
        self.assertEqual(len(records), 1)
        joint.probes.write(False)
        old._run()
        self.assertEqual(joint.retired_calls, 1)

    def test_saved_shape_table_preserves_alias_and_direct_launch_on_undo(self):
        from vllm_ascend_hotreload.live.bindings import references
        old = self.holder.slot
        del self.holder.slot, self.holder.alias
        pair = (old, (17, 32))
        table = {(1, "bf16"): pair, (4, "bf16"): pair}
        self.holder.table = table
        self.holder.other = [old, table]
        saved = SavedPrograms(self.recipe, self.sites, self.link)
        self.assertEqual(len(saved.reverse), 1)
        fresh = next(iter(saved.reverse.values()))[0]
        writes = references(self.link, [self.holder])
        writes.write(True)
        self.assertIs(table[1, "bf16"], table[4, "bf16"])
        self.assertIs(table[1, "bf16"][0], fresh)
        self.assertIs(self.holder.other[0], fresh)
        writes.write(False)
        self.assertIs(table[1, "bf16"], pair)
        self.assertIs(self.holder.other[0], old)

    def test_shared_program_is_rebuilt_once_and_only_its_caller_gets_credit(self):
        from vllm_ascend_hotreload.live.bindings import references
        other = Holder()
        other.slot = original = self.holder.slot
        self.sites["other"] = NS(owner=other, method=other.initialize)
        saved = SavedPrograms(self.recipe, self.sites, self.link)
        fresh, old, symbol = next(iter(saved.reverse.values()))
        self.assertEqual(len(saved.reverse), 1)
        writes = references(self.link, [self.holder, other])
        joint = NS(probes=Slots(), trace=None, retired_calls=0, unidentified=0,
                   _record_program=lambda *args: None)
        saved.probe(joint, fresh, old, symbol)
        writes.write(True)
        joint.probes.write(True)
        try:
            self.assertIs(other.slot, fresh)
            self.assertIs(self.holder.slot, fresh)
            self.assertEqual(self.holder.launch(), 17)
            self.assertEqual(saved.counters["other"][0][symbol], 0)
            other.launch()
            other.launch()
            # A free helper cannot borrow the identity of its first argument.
            def indirect(owner):
                owner.slot._run(1, 1, 1, 0, fresh.function)
            indirect(other)
            self.assertEqual(joint.unidentified, 1)
            for label, count in (("receiver", 1), ("other", 2)):
                calls, captures = saved.counters[label]
                self.assertEqual((calls[symbol], captures[symbol]), (count, count))
        finally:
            joint.probes.write(False)
            writes.write(False)
        self.assertIs(other.slot, original)
        self.assertIs(self.holder.slot, original)

    def test_does_not_claim_executor_cache(self):
        self.holder._compiled_cache = {1: (self.holder.slot, ())}
        del self.holder.slot, self.holder.alias
        saved = SavedPrograms(self.recipe, self.sites, self.link)
        self.assertFalse(saved.reverse)

    def test_abi_and_specialization_guards(self):
        self.new.signature = "changed"
        with self.assertRaisesRegex(ValueError, "ABI"):
            _rebuild(self.holder.slot, self.old, self.new)
        self.new.signature = self.old.signature
        self.old.device_caches[0][1].clear()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            _rebuild(self.holder.slot, self.old, self.new)
        self.assertFalse(self.new.device_caches[0][0])

    def test_ambiguous_owner_or_setup_edit_refused(self):
        self.recipe["changes"][0]["operation"] = "modify"
        with self.assertRaisesRegex(ValueError, "setup changed"):
            SavedPrograms(self.recipe, self.sites, self.link)
        self.recipe["changes"][0]["operation"] = "observe"
        self.sites["other"] = self.sites["receiver"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            SavedPrograms(self.recipe, self.sites, self.link)

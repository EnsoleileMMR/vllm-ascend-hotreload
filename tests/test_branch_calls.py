"""Check a short-lived Triton dispatch observation without torch or an NPU."""
from hashlib import sha256
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.branch_calls import consistent, observe_branches, summary


class Tensor:
    ndim = 2

    def __init__(self, rows):
        self.shape = (rows, 256)


class BranchCalls(unittest.TestCase):
    def setUp(self):
        self.calls = set()
        self.module = ModuleType("bench.op")
        chain = NS(add=self.calls.add, remove=self.calls.remove)
        self.runtime = NS(launch_enter_hook=chain)
        self.context = patch.dict(sys.modules, torch=NS(Tensor=Tensor),
                                  triton=NS(knobs=NS(runtime=self.runtime)))
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

        def run(x):
            return self.emit()
        self.module.run = run
        target = NS(owner=self.module, method=run, dispatch="vllm::op(Tensor x) -> Tensor")
        self.patch = NS(members=[NS(target=target)])
        self.programs = {"auto": NS(baseline=NS(hash="base", function=23), candidate=NS(hash="opt", function=24))}
        self.module.kernel = NS(fn=NS(device_caches={0: (self.programs, {})}))

    def emit(self):
        for cb in self.calls:
            cb(NS(data={"name": "kernel", "function": 24}, get=lambda: self.fail("evaluated metadata")))

    def test_unrelated_calls_and_other_shapes_do_not_count(self):
        result = {}
        keep = lambda *_: None
        self.calls.add(keep)
        with observe_branches(self.patch, [16], result):
            self.emit()
            self.module.run(Tensor(32))
            self.module.run(Tensor(16))
        self.assertEqual(self.calls, {keep})
        self.assertEqual(result, {"rows": {"16": {"bench.op.kernel": {sha256(b"opt").hexdigest(): 1}}}})

    def test_program_changes_after_probe_removal_are_not_silent(self):
        first = {"rows": {"16": {"bench.op.kernel": {"x": 1}}}}
        second = {"rows": {"16": {"bench.op.kernel": {"y": 1}}}}
        records = dict(before=[first], after=[second], unwrapped=[second])
        self.assertEqual(summary(records), {"changed_rows": [16], "stable_after_unwrap": True})
        records["unwrapped"] = [first]
        self.assertFalse(consistent(records, "after", "unwrapped"))
        records["unwrapped"] = [{"unresolved": 1}]
        self.assertIsNone(consistent(records, "after", "unwrapped"))
        self.assertEqual(summary(records)["unresolved"], 1)
        self.assertIsNone(consistent({}, "after", "unwrapped"))

    def test_ambiguous_or_missing_cache_never_implies_a_hit(self):
        for programs in ({}, {**self.programs, "other": NS(hash="different", function=24)}):
            result = {}
            with patch.dict(self.programs, programs, clear=True), observe_branches(self.patch, [1], result):
                self.module.run(Tensor(1))
            self.assertEqual(result, {"unresolved": 1})

    def test_exception_restores_listeners_and_does_not_publish_partial_observations(self):
        result = {}
        with self.assertRaises(RuntimeError), observe_branches(self.patch, [8], result):
            self.module.run(Tensor(8))
            raise RuntimeError
        self.assertFalse(result)
        self.assertFalse(self.calls)

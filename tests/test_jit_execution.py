"""A verified terminal may have multiple, mutually exclusive unchanged callers."""
from copy import deepcopy
import unittest

from vllm_ascend_hotreload.live.graph_runtime import _signature
from vllm_ascend_hotreload.live.jit_scope import observers
from vllm_ascend_hotreload.live.transaction import _check_execution, Refused


class TerminalExecution(unittest.TestCase):
    def setUp(self):
        self.symbol = k = "pkg.ops.tiled"
        self.entries = [(f"runner.function.pkg.ops.{name}", dict(
            module="pkg.ops", qualname=name, jit_entry=True, jit_slots={"tiled": "old"}
        )) for name in ("direct", "packed", "alternate")]
        self.targets = [name for name, _ in self.entries]
        self.recipe = dict(
            changes=[dict(symbol=k, kind="triton", operation="modify")] + [
                dict(symbol=s.removeprefix("runner.function."), kind="python", operation="observe")
                for s in self.targets],
            launches=[k], dependencies={s.removeprefix("runner.function."): [k] for s in self.targets})
        self.plan = dict(kind="python", actions=["link_revision"], recapture=False, targets=self.targets)
        self.initial = dict(graph={"rebuilds": 0, "shapes": []})
        self.watched = observers(self.recipe, self.entries)
        self.assertEqual(self.watched, {s: [k] for s in self.targets})
        joint = dict(helpers={}, launches={k: 0}, captures={k: 0}, in_graph=[], recordings={},
                     retired_calls=0, unidentified=0, parameter_misses=0, binaries={})
        stats = dict(member_calls=[0] * 3, calls=0, joint=joint, jit_observers=self.watched)
        self.built = dict(active={"stats": stats})
        self.stats = deepcopy(stats)
        self.joint = self.stats["joint"]
        self.snapshot = dict(graph=deepcopy(self.initial["graph"]), active={"stats": self.stats})

    def verify(self):
        _check_execution([self.initial], [self.built], [self.snapshot], self.plan, False, False)

    def launch(self, position=1):
        self.stats["member_calls"][position] += 2
        self.stats["calls"] += 2
        self.joint.update(launches={self.symbol: 2}, binaries={"b" * 64: 2}, eager_launches={self.symbol: 2})

    def test_no_special_treatment_for_changed_callers_or_indirect_or_partial_identity(self):
        for kind in ("modify", "delete", "add"):
            recipe = deepcopy(self.recipe)
            recipe["changes"][1]["operation"] = kind
            self.assertFalse(observers(recipe, self.entries))
        self.entries[0][1].pop("jit_slots")
        self.assertFalse(observers(self.recipe, self.entries))

    def test_mutually_exclusive_eager_callers_require_real_dispatch(self):
        with self.assertRaises(Refused):
            self.verify()
        self.launch()
        self.verify()
        self.assertEqual(self.stats["member_calls"], [0, 2, 0])
        for key, bad in (("binaries", {}), ("retired_calls", 1), ("unidentified", 1),
                         ("launches", {self.symbol: 0}), ("parameter_misses", 1)):
            with self.subTest(key=key):
                prior, self.joint[key] = self.joint[key], bad
                with self.assertRaises(Refused):
                    self.verify()
                self.joint[key] = prior
        del self.stats["jit_observers"][self.targets[0]]
        with self.assertRaisesRegex(Refused, "group member"):
            self.verify()

    def graph(self):
        self.plan["recapture"] = True
        desc = {"1": dict(num_tokens=1, owner="target", kind="full", fields={"num_tokens": 1})}
        proof = dict(sites=self.targets, inventory=_signature(desc), generation=1, roles={},
                     capture={"1": [0, 0, 0]}, warmup={"1": [0, 0, 0]})
        self.snapshot.update(capture_hits=0, recordings={"1": 0})
        self.snapshot["graph"].update(rebuilds=1, descriptors=desc, shapes=[1], member_stamp=_signature(proof))
        self.stats.update(capture_calls=0, member_captures=[0, 0, 0], member_recordings=proof)
        self.joint.update(in_graph=[self.symbol], recordings={"1": {self.symbol: 0}},
                          paths=dict(generation=1, capture={"1": {}}, warmup={"1": {}}))

    def test_eager_metadata_outside_graph_still_requires_executed_candidate(self):
        self.graph()
        with self.assertRaises(Refused) as ctx:
            self.verify()
        self.assertEqual(ctx.exception.outcome, "NOT_HIT")
        self.launch()
        self.verify()
        for key, bad in (("generation", 2), ("warmup", {}), ("capture", {}),
                         ("warmup", {"1": {self.symbol: {"c" * 64: 1}}})):
            with self.subTest(key=key):
                paths = self.joint["paths"]
                prior, paths[key] = paths[key], bad
                with self.assertRaises(Refused):
                    self.verify()
                paths[key] = prior
        self.snapshot["graph"]["member_stamp"] = ""
        with self.assertRaises(Refused):
            self.verify()

    def test_graph_launch_counts_do_not_transfer_to_other_callers(self):
        self.graph()
        self.launch(0)
        proof = self.stats["member_recordings"]
        proof.update(capture={"1": [1, 0, 0]}, warmup={"1": [1, 0, 0]})
        self.snapshot.update(capture_hits=2, recordings={"1": 1})
        self.snapshot["graph"]["member_stamp"] = _signature(proof)
        self.stats.update(capture_calls=1, member_captures=[1, 0, 0])
        program = {"1": {self.symbol: {"b" * 64: 1}}}
        self.joint.update(captures={self.symbol: 1}, recordings={"1": {self.symbol: 1}}, eager_launches={},
                          paths=dict(generation=1, warmup=program, capture=deepcopy(program)))
        self.verify()
        self.joint["paths"]["capture"]["1"] = {}
        with self.assertRaises(Refused):
            self.verify()

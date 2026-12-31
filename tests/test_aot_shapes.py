"""Only dynamically observed, complementary decisions can route a reload."""
from copy import deepcopy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.aot_shapes import Split, consistent, decisions, valid_routes


class GuardTest(unittest.TestCase):
    def setUp(self):
        class Property:
            pass
        class Local:
            pass
        module = NS(TensorPropertySource=Property, LocalSource=Local, TensorProperty=NS(SIZE=object()))
        ctx = patch.dict(sys.modules, {"torch._dynamo.source": module})
        ctx.start()
        self.addCleanup(ctx.stop)
        src = self.src = Property()
        src.idx, src.prop, src.base = 0, module.TensorProperty.SIZE, Local()
        src.base.is_input, src.base.local_name = True, "input_ids"

    def rule(self, op, size):
        class Symbol:
            is_Symbol = True
        class Integer(int):
            is_Integer = True
        symbol = Symbol()
        item = NS(expr=NS(rel_op=op, lhs=symbol, rhs=Integer(size)))
        env = NS(guards=[None, item], var_to_sources={symbol: [self.src]})
        key, = decisions(env, 1)
        return {key}

    def test_predicate_normalization_and_actual_positions(self):
        root = NS(forward=lambda other, input_ids: None)
        high = self.rule(">=", 16)
        self.assertEqual(high, self.rule(">", 15))
        split = Split(root, high, lambda *args, **kwargs: 1)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            split(root, None, NS(shape=[15]))
        split.add(self.rule("<=", 15), lambda *args, **kwargs: 0)
        self.assertEqual(split(root, None, NS(shape=[15])), 0)
        self.assertEqual(split(root, None, input_ids=NS(shape=[16])), 1)
        with self.assertRaisesRegex(ValueError, "input"):
            split(root, None)

    def test_missing_sources_complex_and_overlapping_guards_fail(self):
        root = NS(forward=lambda input_ids: None)
        split = Split(root, self.rule("<", 8), object())
        for op, size in (("<", 8), ("<=", 7), (">=", 7)):
            with self.assertRaisesRegex(ValueError, "complementary"):
                split.add(self.rule(op, size), object())
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.rule("invalid", 42)
        self.src.idx = 1
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.rule(">", 8)

    def test_sparse_interval_and_equality(self):
        root = NS(forward=lambda input_ids: None)
        split = Split(root, self.rule(">=", 32), object())
        split.add(self.rule(">", 4) | self.rule("<", 32), object())
        self.assertIsNone(split.select(4))
        split.add(self.rule("<=", 4), object())
        self.assertEqual([split.select(n) for n in [1, 4, 5, 31, 32, 1000000]], [2, 2, 1, 1, 0, 0])
        point = Split(root, self.rule("!=", 8), object())
        point.add(self.rule("==", 8), object())
        self.assertEqual(point.cuts, [8, 9])
        self.assertEqual(point.table, [0, 1, 0])

    def test_specialization_is_local_to_the_missing_point_and_transaction(self):
        root = NS(forward=lambda input_ids: None)
        split = Split(root, self.rule("!=", 8), object())
        calls = []
        ids = NS(shape=(8,), _dynamo_weak_dynamic_indices={1})
        def weak(t, dim):
            t._dynamo_weak_dynamic_indices.add(dim)
            t._has_dynamo_dim_marking = True
        hard = lambda t, dim: calls.append(t)
        dynamic = NS(mark_dynamic=hard, maybe_mark_dynamic=weak)
        modules = {"torch": NS(_dynamo=dynamic), "torch._dynamo": dynamic}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "compile"):
                with split.specialize(8, (root, ids), {}):
                    dynamic.mark_dynamic(ids, 0)
                    dynamic.mark_dynamic(root, 0)
                    self.assertEqual(ids._dynamo_weak_dynamic_indices, {0, 1})
                    raise RuntimeError("compile")
            self.assertIs(dynamic.mark_dynamic, hard)
            self.assertEqual(ids._dynamo_weak_dynamic_indices, {1})
            self.assertFalse(hasattr(ids, "_has_dynamo_dim_marking"))
            self.assertEqual(calls, [root])
            with split.specialize(9, (root, ids), {}):
                self.assertIs(dynamic.mark_dynamic, hard)

    def test_receipt_requires_every_partition_and_valid_index(self):
        rows = {"d1": [4, 2], "d2": [8, 1], "d3": [32, 0]}
        proof = dict(split=dict(input="input_ids", cuts=[5, 32], table=[2, 1, 0], observed=rows))
        graph = dict(kind="full", descriptors={k: dict(num_tokens=v[0]) for k, v in rows.items()})
        self.assertTrue(valid_routes(proof, graph, set(rows)))
        for table in ([2, 0, 1], [2, 1, None], [2, 1, False], [2, 1, 3], [2, 1]):
            proof["split"]["table"] = table
            self.assertFalse(valid_routes(proof, graph, set(rows)))

    def test_tail_warmup_does_not_count_as_service_execution(self):
        root = NS(forward=lambda input_ids: None)
        split = Split(root, self.rule("<=", 128), lambda r, t: "small")
        self.assertIsNone(split.missing_tail([8, 128], 64))
        self.assertIsNone(split.missing_tail([128, 129], 256))
        self.assertEqual(split.missing_tail([127, 128, 129], 64), 129)
        program = lambda r, t: "large"
        split.add(self.rule(">", 128), program)
        self.assertEqual(split(root, NS(shape=(129,))), "large")
        split.observe_tail(129)
        self.assertEqual(split.tail, [129, 1, 0])
        split(root, NS(shape=(130,)))
        self.assertEqual(split.tail, [129, 1, 0])
        split(root, NS(shape=(129,)))
        self.assertEqual(split.tail, [129, 1, 1])
        split.detach(verify=True)
        self.assertIs(split.variants[1], program)
        split(root, NS(shape=(129,)))
        self.assertEqual(split.tail, [129, 1, 1])

    def test_tail_cleanup_before_rejection(self):
        root = NS(forward=lambda input_ids: None)
        split = Split(root, self.rule("<", 7), object())
        original = object()
        split.add(self.rule(">=", 7), original)
        split.observe_tail(7)
        with self.assertRaisesRegex(ValueError, "service canary"):
            split.detach(verify=True)
        self.assertIs(split.variants[1], original)

    def test_eager_program_must_be_planned_separate_and_hit(self):
        rows = {"d1": [4, 0], "d2": [8, 0]}
        proof = dict(split=dict(input="input_ids", cuts=[129], table=[0, 1], observed=rows))
        graph = dict(kind="full", descriptors={k: dict(num_tokens=v[0]) for k, v in rows.items()})
        self.assertFalse(valid_routes(proof, graph, set(rows)))
        tail = proof["split"]["tail"] = [129, 1, 1]
        self.assertTrue(valid_routes(proof, graph, set(rows)))
        w = dict(active=dict(stats=dict(aot=proof)))
        self.assertFalse(consistent([w], [128]))
        self.assertTrue(consistent([w], [128, 129]))
        for bad in ([129, 1, 0], [129, 0, 1], [129, 1, True], [128, 1, 2]):
            tail[:] = bad
            self.assertFalse(valid_routes(proof, graph, set(rows)))

    def test_receipt_binds_actual_descriptor_size_guard_and_tp_group(self):
        rows = {"d1": [4, False], "d2": [16, True]}
        proof = dict(split=dict(input="input_ids", pivot=16, observed=rows))
        graph = dict(kind="full", descriptors={k: dict(num_tokens=v[0]) for k, v in rows.items()})
        labels = set(rows)
        self.assertTrue(valid_routes(proof, graph, labels))
        w = dict(active=dict(stats=dict(aot=proof)))
        other = deepcopy(w)
        self.assertTrue(consistent([w, other]))
        other["active"]["stats"]["aot"]["split"]["pivot"] = 8
        self.assertFalse(consistent([w, other]))
        for invalid in ([4, True], [1, False], [4, 0], [4], None):
            rows["d1"] = invalid
            self.assertFalse(valid_routes(proof, graph, labels))
        del rows["d1"]
        self.assertFalse(valid_routes(proof, graph, labels))
        self.assertFalse(valid_routes(proof, graph, {"d2"}))

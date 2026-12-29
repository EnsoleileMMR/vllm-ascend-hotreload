"""Behavioral checks for selective Python coverage. No device or runtime required."""
import ast
import itertools
import unittest

from vllm_ascend_hotreload.live.diff_coverage import Instrument, Limit


def instrument(before, after, budget=96):
    old, new = (ast.parse(text).body[0] for text in (before, after))
    plan = Instrument("_mark", old, new, budget)

    def mark(_, slot, value):
        plan.counts[slot] += 1
        return value

    def results():
        counts = iter(plan.counts)
        return {p["path"]: {k: next(counts) for k in p["events"]} for p in plan.points}

    env = {"_mark": mark}
    exec(compile(ast.Module(body=[new], type_ignores=[]), "<test>", "exec"), env)
    return env["run"], results, plan


class Truth:
    def __init__(self, index, value, log):
        self.index, self.value, self.log = index, value, log

    def __bool__(self):
        self.log.append(self.index)
        if self.value is None:
            raise LookupError(self.index)
        return self.value


class DiffCoverage(unittest.TestCase):
    def test_changed_operand_is_distinct_from_decision(self):
        before = "def run(a, b):\n    if a and b == 0:\n        return 1\n    return 0"
        after = before.replace("== 0", "< 1")
        for a, b, expected in ((False, 0, (0, 0, 0)), (True, 1, (1, 0, 1)), (True, 0, (1, 1, 0))):
            fn, read, plan = instrument(before, after)
            self.assertEqual(fn(a, b), int(a and b < 1))
            points = read()
            self.assertEqual(tuple(points["body[0].test.values[1]"].values()), expected)
            self.assertEqual(points["body[0].test"]["then"], expected[1])
            self.assertEqual([p["role"] for p in plan.points], ["context", "context", "change"])
            self.assertFalse(plan.omitted)

    def test_short_circuit_order_truth_calls_exceptions_and_object_identity(self):
        def invoke(fn, values):
            log = []
            args = [Truth(i, v, log) for i, v in enumerate(values)]
            try:
                result = fn(*args)
                return log, args.index(result) if isinstance(result, Truth) else result
            except LookupError as error:
                return log, error.args

        logic = ("a and b", "a or b", "not a", "not (a and b)", "a and b and c", "a or b or c",
                 "a and (b or c)", "(a and b) or c", "a or b and not c", "not (not a or b) and c",
                 "(a or b) and (not a or c)", "(a and b) or (a and c)", "a and a", "a or a",
                 "not (a or b and c)", "a and (b or (a and c))")
        for body in ("if {}:\n        return True\n    return False", "return {}"):
            source = "def run(a, b, c):\n    " + body
            for expr in logic:
                env = {}
                code = source.format(expr)
                exec(code, env)
                traced, _, _ = instrument(source.format("True"), code)
                for case in itertools.product([False, True, None], repeat=3):
                    self.assertEqual(invoke(traced, case), invoke(env["run"], case), (body, expr, case))

    def test_loops_break_and_body_only_edits(self):
        before = "def run(xs):\n    for x in xs:\n        if x:\n            break\n    return 2"
        after = before.replace("break", "return 2")
        fn, read, plan = instrument(before, after)
        for xs in ([], [0], [0, 1]):
            self.assertEqual(fn(xs), 2)
        hits = read()
        self.assertEqual(hits["body[0]"], dict(loop=3, body=3, exhausted=2))
        self.assertEqual(hits["body[0].body[0].test"], {"test": 3, "then": 1, "else": 2})
        self.assertEqual(hits["body[0].body[0].body[0]"], {"reached": 1})
        self.assertEqual([p["role"] for p in plan.points], ["context", "context", "change"])

    def test_unknowns_are_explicit_and_limits_discard_partial_rewrites(self):
        base = "def run(a):\n    x = 2\n    return 1"
        for text, reason in ((base.replace("    x = 2\n", ""), "OLD_ONLY"),
                             (base.replace("x = 2", "x = 2\n    x = 2"), "AMBIGUOUS_MOVE_OR_REPEAT"),
                             (base.replace("1", "int(1 if a else 0)"), "INNER_EVALUATION"),
                             (base.replace("x = 2", "try:\n        x = 3\n    finally:\n        pass"),
                              "UNSUPPORTED_REGION")):
            _, _, plan = instrument(base, text)
            self.assertIn(reason, [s["reason"] for s in plan.omitted])
        self.assertFalse(instrument(base, base + "  # same")[2].points)
        with self.assertRaises(Limit):
            instrument(base, base.replace("1", "a and 2"), budget=2)

    def test_conditional_return_preserves_the_value_and_attributes_only_the_changed_arm(self):
        before = "def run(a, b, c):\n    return b if a else 0"
        fn, read, plan = instrument(before, before.replace("else 0", "else c"))
        log = []
        b, c = Truth(0, None, log), Truth(1, None, log)
        self.assertIs(fn(True, b, c), b)
        self.assertEqual(read()["body[0].value.orelse"]["start"], 0)
        self.assertIs(fn(False, b, c), c)
        self.assertEqual(read()["body[0].value.orelse"]["start"], 1)
        self.assertEqual(log, [])
        self.assertEqual([p["role"] for p in plan.points], ["context", "context", "change"])

    def test_changed_return_operand_does_not_count_the_enclosing_return_as_a_hit(self):
        before = "def run(a, b):\n    return a and b == 0"
        fn, read, plan = instrument(before, before.replace("== 0", "< 1"))
        self.assertFalse(fn(False, 1))
        changed = [p["path"] for p in plan.points if p["role"] == "change"]
        self.assertEqual(changed, ["body[0].value.values[1]"])
        self.assertEqual(read()[changed[0]], {"start": 0})

    def test_docstring_is_part_of_the_old_index_and_a_pure_deletion_has_no_probe(self):
        old = 'def run(a):\n    "doc"\n    x = 0\n    return a'
        fn, read, plan = instrument(old, old.replace("    x = 0\n", ""))
        self.assertEqual(fn(4), 4)
        self.assertEqual(read(), {})
        self.assertEqual(plan.omitted, [{"path": "body[1:2]", "reason": "OLD_ONLY"}])

    def test_short_circuited_insertion_has_no_changed_hit(self):
        old = "def run(a, b, c):\n    return a and c"
        fn, read, plan = instrument(old, old.replace("a and c", "a and b and c"))
        self.assertFalse(fn(False, True, True))
        self.assertEqual([read()[p["path"]] for p in plan.points if p["role"] == "change"], [{"start": 0}])

    def test_removing_an_operand_cannot_be_observed_on_the_remaining_terms(self):
        original = "def run(a, b, c):\n    return a and b and c"
        for shortened in ("a and c", "a"):
            _, _, plan = instrument(original, original.replace("a and b and c", shortened))
            self.assertEqual([row["reason"] for row in plan.omitted], ["OLD_ONLY"])
            self.assertFalse(any(p["role"] == "change" for p in plan.points))

    def test_same_line_statements_and_docstring_keep_coordinates(self):
        before = 'def run(x):\n    "doc"\n    a = 1; b = 3\n    return a + b'
        after = before.replace("a = 1", "a = x")
        fn, read, plan = instrument(before, after)
        self.assertEqual((fn(2), fn.__doc__), (5, "doc"))
        self.assertEqual(read(), {"body[1]": {"reached": 1}})
        node = list(ast.walk(ast.parse(after).body[0]))[plan.points[0]["node"]]
        self.assertEqual(ast.get_source_segment(after, node), "a = x")

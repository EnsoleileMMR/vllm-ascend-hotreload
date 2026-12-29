"""The expected paths and hit counts below come from inputs, not our AST matcher."""
import ast
from contextlib import nullcontext
from itertools import product
import unittest
from unittest.mock import patch

from tests.test_diff_coverage import instrument
from vllm_ascend_hotreload.live.diff_coverage import Instrument, Limit


def changes(plan):
    return [p for p in plan.points if p["role"] == "change"]


def reasons(plan):
    return [item["reason"] for item in plan.omitted]


class RegionCoverage(unittest.TestCase):
    def test_nested_operator_matrix(self):
        """Six contexts, two outer ops, two inner op changes, with/without not, eight inputs."""
        templates = [
            "if {}:\n        return True\n    return False",
            "while {}:\n        return True\n    return False",
            "return True if {} else False",
            "return {}",
            "value = {}\n    return value",
            "return not ({})",
        ]
        for body, outer, inner, neg in product(templates, ("and", "or"), ("and", "or"), ("", "not ")):
            src = "def run(a, b, c):\n    " + body
            condition = f"a {outer} {neg}(b {{}} c)"
            before = src.format(condition.format("or" if inner == "and" else "and"))
            after = src.format(condition.format(inner))
            with self.subTest(after=after):
                fn, read, plan = instrument(before, after)
                self.assertFalse(plan.omitted)
                point, = changes(plan)
                path = point["path"]
                self.assertEqual(point["edits"], [path + ".op"])
                self.assertEqual(point["precision"], "condition" if body in templates[:3] else "operand")
                for a, b, c in product((False, True), repeat=3):
                    reaches = a if outer == "and" else not a
                    result = (b and c) if inner == "and" else (b or c)
                    chosen = (not result if neg else result) if reaches else a
                    initial = read()[path]
                    self.assertIs(fn(a, b, c), not chosen if body.startswith("return not") else chosen)
                    delta = {k: v - initial[k] for k, v in read()[path].items()}
                    expected = {"start": int(reaches)}
                    if body in templates[:3]:
                        expected.update(truthy=int(reaches and result), falsy=int(reaches and not result))
                    self.assertEqual(delta, expected, (after, a, b, c))

    def test_operator_and_independent_return_have_separate_results(self):
        old = "def run(a, b, c):\n    if a and (b or c()):\n        return 1\n    return 0"
        new = old.replace("or c", "and c").replace("return 1", "return int(1)")
        fn, read, plan = instrument(old, new)
        self.assertFalse(plan.omitted)
        inner, ret = changes(plan)
        calls = []

        def f():
            calls.append(True)
            return False

        self.assertEqual(fn(True, True, f), 0)
        self.assertEqual(calls, [True])
        self.assertEqual(read()[inner["path"]], {"start": 1, "truthy": 0, "falsy": 1})
        self.assertEqual(read()[ret["path"]], {"reached": 0})

    def test_one_missing_probe_is_accounted_for_even_with_other_hits(self):
        old = "def run(x):\n    if x:\n        return 1\n    return 2"
        new = old.replace("return 1", "return 3").replace("return 2", "return 4")
        original = Instrument.point

        def drop_marker(self, path, *args, **kwargs):
            if path == "body[0].body[0]":
                kwargs["supported"] = False
            return original(self, path, *args, **kwargs)

        with patch.object(Instrument, "point", drop_marker):
            fn, read, plan = instrument(old, new)
        self.assertEqual(fn(False), 4)
        self.assertEqual(read()["body[1]"]["reached"], 1)
        item, = plan.omitted
        self.assertEqual((item["path"], item["reason"]), ("body[0].body[0]", "UNMAPPED_CHANGE"))
        self.assertEqual(item["edits"], ["body[0].body[0].value.value"])

    def test_short_circuit_in_loop_and_empty_for_target(self):
        original = "def run(a, b):\n    while a and b == 0:\n        return 1\n    return 0"
        fn, read, plan = instrument(original, original.replace("== 0", "< 1"))
        rhs, = changes(plan)
        self.assertEqual(fn(False, 0), 0)
        self.assertEqual(read()[rhs["path"]]["start"], 0)
        self.assertEqual(fn(True, 1), 0)
        self.assertEqual(read()[rhs["path"]]["falsy"], 1)
        self.assertEqual(fn(True, 0), 1)
        self.assertEqual(read()[rhs["path"]]["truthy"], 1)
        original = "def run(xs):\n    for x in xs:\n        pass\n    return 1"
        fn, read, plan = instrument(original, original.replace("for x", "for y"))
        point, = changes(plan)
        self.assertEqual(point["precision"], "binding")
        self.assertEqual(fn([]), 1)
        self.assertEqual(read()[point["path"]], {"bound": 0})
        self.assertEqual(fn([1, 2]), 1)
        self.assertEqual(read()[point["path"]], {"bound": 2})

    def test_edits_inside_stable_suites(self):
        templates = [
            ("with x:\n        return 1", nullcontext()),
            ("try:\n        return 1\n    finally:\n        pass", None),
            ("try:\n        int(x)\n    except ValueError:\n        return 1", "a"),
            ("try:\n        int(x)\n    except ValueError:\n        pass\n    else:\n        return 1", "0"),
            ("try:\n        pass\n    finally:\n        x = 1\n    return x", None),
            ("match x:\n        case 3:\n            return 1\n        case _:\n            return 0", 3),
        ]
        for body, arg in templates:
            with self.subTest(body=body):
                before = "def run(x):\n    " + body
                fn, read, plan = instrument(before, before.replace(" 1", " 2"))
                self.assertEqual(fn(arg), 2)
                self.assertFalse(plan.omitted)
                p, = changes(plan)
                self.assertEqual(read()[p["path"]], {"reached": 1})

    def test_ambiguity_and_unobservable_regions_are_explicit(self):
        cases = [
            ("if a and b:\n        return 1", "a and b", "a and b and b", "AMBIGUOUS_MOVE_OR_REPEAT"),
            ("return a or b", "a or b", "b or a", "AMBIGUOUS_MOVE_OR_REPEAT"),
            ("return [a for a in b]", "[a ", "[a+1 ", "INNER_EVALUATION"),
            ("return sum(a for a in b)", "sum(a ", "sum(a+1 ", "INNER_EVALUATION"),
            ("if a < b < 9:\n        return 1", "< 9", "< 10", "INNER_EVALUATION"),
            ("return (a, (b if a else 0))", "else 0", "else 1", "INNER_EVALUATION"),
            ("v: int = a\n    return v", ": int", ": str", "NO_EXECUTABLE_VALUE"),
            ("with a:\n        return 1", "with a", "with b", "UNSUPPORTED_REGION"),
            ("try:\n        return a\n    except ValueError:\n        return 0", "ValueError", "TypeError",
             "UNSUPPORTED_REGION"),
            ("match a:\n        case 1:\n            return b", "case 1", "case 2", "UNSUPPORTED_REGION"),
        ]
        for body, old, new, reason in cases:
            with self.subTest(body=body):
                before = "def run(a, b):\n    " + body
                _, _, plan = instrument(before, before.replace(old, new))
                self.assertIn(reason, reasons(plan))
                self.assertFalse(changes(plan))

    def test_generic_fields_across_expression_families(self):
        # No hand-written matcher for each operator, argument, slice or format spec.
        pairs = [("x + 2", f"x {op} 2") for op in "- * / // % ** << >> & | ^".split()]
        pairs += [("x == 2", f"x {op} 2") for op in ("!=", "<", "<=", ">", ">=")]
        pairs += [
            ("+x", "-x"), ("-x", "~x"), ("x in (2,)", "x not in (2,)"),
            ("x is None", "x is not None"), ("max(x, 1)", "min(x, 1)"),
            ("round(x, ndigits=0)", "round(x, ndigits=1)"),
            ("dict(a=x)", "dict(b=x)"), ("str(x).upper()", "str(x).lower()"),
            ("[x, 1][0]", "[x, 1][1]"), ("[x, 1][:1]", "[x, 1][:2]"),
            ("{x: 1}", "{x: 2}"), ("{x, 1}", "{x, 2}"), ("(n := x)", "(n := x + 1)"),
            ('f"{x:02}"', 'f"{x:04}"'), ("x + 0", "x + False"),
        ]
        for old, new in pairs:
            with self.subTest(old=old, new=new):
                prefix = "def run(gate, x):\n    if gate:\n        return "
                fn, read, plan = instrument(prefix + old, prefix + new)
                self.assertFalse(plan.omitted, plan.omitted)
                point, = changes(plan)
                self.assertEqual(point["precision"], "statement")
                self.assertTrue(point["edits"])
                self.assertIsNone(fn(False, 5))
                self.assertEqual(read()[point["path"]], {"reached": 0})
                namespace = {}
                exec(prefix + new, namespace)
                self.assertEqual(fn(True, 5), namespace["run"](True, 5))
                self.assertEqual(read()[point["path"]], {"reached": 1})

    def test_statement_granularity_includes_both_changed_fields(self):
        old = "def run(x):\n    return (x + 1, x + 2)"
        fn, read, plan = instrument(old, old.replace("+ 1", "+ 3").replace("+ 2", "+ 4"))
        self.assertEqual(fn(0), (3, 4))
        p, = changes(plan)
        self.assertEqual(p["precision"], "statement")
        self.assertEqual(p["edits"], [f"body[0].value.elts[{i}].right.value" for i in range(2)])
        self.assertEqual(read()[p["path"]], {"reached": 1})

    def test_count_budget_and_source_layout(self):
        header = 'def run(x):\n    """test"""\n    '
        old = header + "return x"
        new = header + "# spacing\n    " + "x += 1\n    " * 97 + "return x"
        with self.assertRaises(Limit):
            instrument(old, new)
        before = header + "return x"
        after = header + "# spacing\n    return x + 1"
        fn, _, plan = instrument(before, after)
        p, = changes(plan)
        node = list(ast.walk(ast.parse(after).body[0]))[p["node"]]
        self.assertEqual(ast.get_source_segment(after, node), "return x + 1")
        self.assertEqual(fn(1), 2)

    def test_a_new_guard_does_not_claim_the_retained_arm(self):
        before = "def run(x, y):\n    return x"
        for expr, name, gate in (("x if y else 1", "orelse", True), ("1 if y else x", "body", False)):
            with self.subTest(expr=expr):
                fn, read, plan = instrument(before, before[:-1] + expr)
                self.assertFalse(plan.omitted)
                decision, arm = changes(plan)
                self.assertEqual(decision["precision"], "decision")
                self.assertEqual(arm["path"], "body[0].value." + name)
                self.assertEqual(fn(2, gate), 2)
                self.assertEqual(read()[arm["path"]]["start"], 0)
        _, _, plan = instrument(before, before + " if y else x")
        self.assertIn("AMBIGUOUS_MOVE_OR_REPEAT", reasons(plan))

    def test_intact_blocks_under_guards_are_not_reported_as_edited(self):
        head = "def run(x, gate):\n    "
        for stmt in ("return x", "n = x\n    return n", "if x:\n        return 3"):
            old = head + stmt
            block = stmt.replace("\n", "\n    ")
            for wrapper in ("if gate:\n        {}", "if gate:\n        return 0\n    else:\n        {}",
                            "while gate:\n        {}", "for _ in gate:\n        {}"):
                new = head + wrapper.format(block)
                with self.subTest(new=new):
                    _, _, plan = instrument(old, new)
                    self.assertFalse(plan.omitted)
                    self.assertTrue(changes(plan))
                    nested = [p["path"] for p in changes(plan) if ".body[" in p["path"] or ".orelse[" in p["path"]]
                    self.assertEqual(nested, ["body[0].body[0]"] if "return 0" in wrapper else [])
                    _, _, removed = instrument(new, old)
                    self.assertIn("OLD_ONLY", reasons(removed))
                    self.assertFalse(changes(removed))
        old = head + "return x"
        repeated = head + "if gate:\n        return x\n    else:\n        return x"
        _, _, plan = instrument(old, repeated)
        self.assertIn("AMBIGUOUS_MOVE_OR_REPEAT", reasons(plan))
        self.assertEqual([p["path"] for p in changes(plan)], ["body[0].test"])

    def test_nested_expression_wrappers_and_control_kind_changes(self):
        head = "def run(x, y, gate):\n    return "
        for term, wrapper in (("x and y", "gate and ({})"), ("x or y", "gate and ({})"),
                              ("not x", "not ({})"), ("x if y else 3", "({}) if gate else 9")):
            with self.subTest(term=term, wrapper=wrapper):
                old, new = head + term, head + wrapper.format(term)
                _, _, plan = instrument(old, new)
                self.assertFalse(plan.omitted)
                fields = [key for p in changes(plan) for key in p["edits"]]
                self.assertFalse(any(".values[1]" in key or ".body" in key or ".operand" in key for key in fields))
                _, _, removed = instrument(new, old)
                self.assertFalse(changes(removed))
                self.assertIn("OLD_ONLY", reasons(removed))
        old = "def run(x, y):\n    if x and y == 0:\n        return 1"
        new = old.replace("if x", "while x").replace("== 0", "< 1")
        fn, read, plan = instrument(old, new)
        self.assertEqual([p["path"] for p in changes(plan)], ["body[0]", "body[0].test.values[1]"])
        self.assertIsNone(fn(False, 0))
        self.assertEqual(read()["body[0].test.values[1]"]["start"], 0)

    def test_preserved_subtrees_are_distinct_from_deleted_arguments(self):
        before = "def run(x):\n    return list(x)"
        for wrap in ("list(x).copy()", "list(list(x))", "list(x) + []", "list(x)[:]"):
            with self.subTest(wrap=wrap):
                fn, read, plan = instrument(before, before.replace("list(x)", wrap))
                self.assertFalse(plan.omitted)
                p, = changes(plan)
                self.assertEqual(fn([1]), [1])
                self.assertEqual(read()[p["path"]], {"reached": 1})
        for after in ("list()", "x"):
            _, _, plan = instrument(before, before.replace("list(x)", after))
            self.assertIn("OLD_ONLY", reasons(plan))
            self.assertFalse(changes(plan))

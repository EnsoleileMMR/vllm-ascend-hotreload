"""Independent checks for missed edits and inaccurate counters across syntax families."""
import ast
from itertools import product
from textwrap import indent
import unittest

from tests.test_diff_coverage import instrument

# Only parsed and compiled. Deliberately include structures outside L0 admission
# to test the AST layer without implying that the deployment policy accepts them.
SOURCES = [
    "result = f(a, b, mode='arg', key=c[2:5:2])",
    "a[:2] = [b, c, 4]",
    "a.b += c * 4 - (b // 3)",
    "a, *b = c[3:]",
    "return (a + 1, b - 2, c ** 3, -a, ~b)",
    "return {'one': a, 'two': c.b}",
    "return (a << 3) & (b | 2) ^ (c >> 4)",
    "return f'{a:03} {b!r} {c:.2f}'",
    "return bool(a is None or b) + 7",
    "f(a, *b, **c)",
    "del a[b]",
    "if a and not (b or c > 4):\n    raise ValueError(a) from b\nelif c:\n    a = 3\nelse:\n    b = 7",
    "while a and (b or c):\n    a = a - 1\n    if c:\n        break\n    else:\n        continue\nelse:\n    b = 5",
    "for i, j in enumerate(a[1:]):\n    b[i] = j\nelse:\n    c = 7",
    "return (a and (not b or c)) if b != 3 else (c if a else b)",
    "return not ((a or b) and (c or a))",
    "x = a if (b and c) else c + 5",
    "if (n := a[1]) == 3 and b:\n    return n",
    "return 4 if a in (3, 1) else 9",
    "try:\n    result = a[0]\nexcept KeyError as e:\n    b = 1\nelse:\n    c = 2\nfinally:\n    b = 7",
    "with a as u, b as v:\n    c = u[1] + v[2]",
    "match a:\n    case 3 if b:\n        return b + 5\n    case _:\n        c = 9",
    "if a < b <= c:\n    return a + 1",
    "x: int = b + 1",
    "return [(n, n + 1) for n in a if n > 0]",
    "return {x * 2 for x in a}",
    "return {k: v + 1 for k, v in a}",
    "return sum(i ** 2 for i in a if i)",
    "return (a, b if c else 3)",
    "return f(a if b else c)",
    "assert a, b",
    "return (lambda x: x + 1)(a)",
    "def helper(x):\n    return x + 3\nreturn helper(a)",
    "if a:\n    with b:\n        try:\n            c = 5\n        finally:\n            b = 7",
]

OPERATORS = {
    ast.And: ast.Or, ast.Or: ast.And, ast.Add: ast.Sub, ast.Mult: ast.Div, ast.Lt: ast.Gt,
    ast.Eq: ast.NotEq, ast.Sub: ast.Add, ast.Gt: ast.Lt, ast.In: ast.NotIn, ast.Is: ast.IsNot,
}


def mutations(node, path):
    """Mutate one known field at a time and restore it before moving on."""
    for name, value in ast.iter_fields(node):
        key = path + "." + name
        if ((name == "id" and isinstance(node, ast.Name))
                or (name == "attr" and isinstance(node, ast.Attribute))
                or (name == "arg" and isinstance(node, ast.keyword) and value is not None)):
            setattr(node, name, value + "_new")
        elif name == "value" and isinstance(node, ast.Constant) and type(value) is int:
            setattr(node, name, value + 401)
        elif type(value) in OPERATORS:
            setattr(node, name, OPERATORS[type(value)]())
        elif isinstance(value, ast.AST):
            yield from mutations(value, key)
            continue
        elif isinstance(value, list):
            for i, member in enumerate(value):
                item = f"{key}[{i}]"
                if type(member) in OPERATORS:
                    value[i] = OPERATORS[type(member)]()
                    yield item
                    value[i] = member
                elif isinstance(member, ast.AST):
                    yield from mutations(member, item)
            continue
        else:
            continue
        yield key
        setattr(node, name, value)


TEMPLATES = [
    "if {}:\n        return answer(1)\n    return 0",
    "while {}:\n        return answer(1)\n    return 0",
    "return answer(1) if {} else 0",
    "return {}",
    "ret = {}\n    return ret",
    "return not ({})",
    "return {} if switch else 9",
    "return 9 if switch else {}",
]
HEAD = "def run(g, x, y, switch, enter, answer):\n    "


def record(fn, values):
    events = []

    def mark(key, obj):
        events.append(key)
        return obj

    out = fn(*values, lambda v: mark("op", v), lambda v: mark("ret", v))
    return out, events


class DiffMatrix(unittest.TestCase):
    def test_every_mutation_is_mapped_or_explicitly_omitted(self):
        # A second, unrelated change should never hide a lost field. Exercise
        # both versions of every mutation, including unsupported ones.
        located = 0
        for snippet in SOURCES:
            source = "def run(a, b, c):\n" + indent(snippet, "    ")
            source += "\n    return 5107"
            tree = ast.parse(source).body[0]
            sibling = f"body[{len(tree.body) - 1}].value.value"
            for i, node in enumerate(tree.body[:-1]):
                for path in mutations(node, f"body[{i}]"):
                    for extra in (False, True):
                        tree.body[-1].value.value = 5108 if extra else 5107
                        changed = ast.unparse(tree)
                        with self.subTest(source=snippet, path=path, extra=extra):
                            self.assertEqual(ast.dump(ast.parse(changed).body[0]), ast.dump(tree))
                            _, _, plan = instrument(source, changed)
                            fields = [f for p in plan.points if p["role"] == "change" for f in p["edits"]]
                            expected = [sibling] if extra else []
                            if plan.omitted:
                                self.assertTrue(any(path == o["path"] or path.startswith(o["path"] + ".")
                                                    for o in plan.omitted), plan.omitted)
                            else:
                                expected.append(path)
                                located += 1
                            self.assertCountEqual(fields, expected)
        # Reporting every field as unsupported would trivially satisfy the
        # accounting check. Allow increased support but no loss of precision.
        self.assertGreaterEqual(located, 332)

    def test_nested_operator_counts_match_calls_in_uninstrumented_python(self):
        # The first operand calls enter() whenever Python evaluates the edited
        # subexpression. answer() witnesses an independent return in three templates.
        for depth in range(1, 5):
            for guards in product(("and", "or"), repeat=depth):
                for negated, op, template in product((False, True), ("and", "or"), TEMPLATES):
                    expr = ("not " if negated else "") + "(enter(x) @ y)"
                    for i, guard in enumerate(guards):
                        expr = f"(g[{i}] {guard} {expr})"
                    new = HEAD + template.format(expr.replace("@", op))
                    old = HEAD + template.format(expr.replace("@", "or" if op == "and" else "and"))
                    with self.subTest(code=new):
                        self.compare_calls(old.replace("answer(1)", "1"), new, depth, op)

    def compare_calls(self, old, new, depth, op):
        ns = {}
        exec(new, ns)
        active, read, plan = instrument(old, new)
        self.assertFalse(plan.omitted)
        points = [p for p in plan.points if p["role"] == "change"]
        target, = [p for p in points if p["edits"] == [p["path"] + ".op"]]
        events = {"op": (target["path"], "start")}
        if "answer(1)" in new:
            ret, = [p for p in points if p is not target]
            events["ret"] = (ret["path"], ret["events"][0])
        self.assertEqual(len(points), len(events))
        previous = read()
        flags = (False, True)
        switches = flags if "if switch" in new else (False,)
        for values in product(product(flags, repeat=depth), flags, flags, switches):
            expected = record(ns["run"], values)
            self.assertEqual(record(active, values), expected, values)
            observed = read()
            for label, (path, key) in events.items():
                delta = observed[path][key] - previous[path][key]
                self.assertEqual(delta, expected[1].count(label), (values, label))
            if target["precision"] == "condition":
                _, x, y, _ = values
                result = (x and y) if op == "and" else (x or y)
                path = target["path"]
                for key, chosen in (("truthy", result), ("falsy", not result)):
                    delta = observed[path][key] - previous[path][key]
                    self.assertEqual(delta, int(chosen and "op" in expected[1]), (values, key))
            previous = observed

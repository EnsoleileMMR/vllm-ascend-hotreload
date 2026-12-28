"""Bounded instrumentation of already-admitted Python definitions for one trial."""
import ast
from collections import Counter
from copy import copy
from difflib import SequenceMatcher

from ..managed.planner import digest
from ..managed.source import _tree_hash

MAX_SLOTS = 96
_SIMPLE = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return, ast.Raise,
           ast.Break, ast.Continue, ast.Delete)
_NESTED = (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp, ast.IfExp, ast.BoolOp)


class Limit(Exception):
    pass


def _partial(node, direct=None):
    return any((isinstance(n, _NESTED) and n is not direct) or
               (isinstance(n, ast.Compare) and len(n.ops) > 1) for n in ast.walk(node))


def _same_op(old, new):
    return (type(old) is type(new) and type(old.op) is type(new.op)
            and len(old.values) == len(new.values))


def _operands(old, node):
    """Follow unchanged terms across e.g. 'if a' -> 'if a and b'."""
    if _same_op(old, node):
        return old.values
    if old is None:
        return [None] * len(node.values)
    previous = old.values if isinstance(old, ast.BoolOp) else [old]
    by_hash = {_tree_hash(n): n for n in previous}
    return [by_hash.get(_tree_hash(n)) for n in node.values]


def _without_value(node):
    shell = copy(node)
    shell.value = None
    return _tree_hash(shell)


class Instrument:
    """Rewrite a fresh candidate AST. Coordinates always index the unmodified tree."""

    def __init__(self, name, old, new, budget=MAX_SLOTS):
        self.name = name
        self.budget = budget
        self.counts, self.points, self.omitted = [], [], []
        self.index = {n: i for i, n in enumerate(ast.walk(new))}
        self.schema = dict(before=_tree_hash(old), after=_tree_hash(new), points=self.points, omitted=self.omitted)
        if len(self.index) > 4096 or sum(1 for _ in ast.walk(old)) > 4096:
            raise Limit
        a, b = (int(ast.get_docstring(n, clean=False) is not None) for n in (old, new))
        if ast.get_docstring(old, clean=False) != ast.get_docstring(new, clean=False):
            self.skip("body", "DOCSTRING")
        new.body[b:] = self.block(old.body[a:], new.body[b:], "body", b, old_offset=a)
        ast.fix_missing_locations(new)

    def skip(self, path, reason):
        if len(self.omitted) >= MAX_SLOTS or len(path) > 320:
            raise Limit
        self.omitted.append(dict(path=path, reason=reason))

    def point(self, path, node, role, *events):
        start = len(self.counts)
        if start + len(events) > self.budget or len(path) > 320:
            raise Limit
        self.points.append(dict(node=self.index[node], path=path, role=role, events=list(events)))
        self.counts.extend([0] * len(events))

        def mark(i=0, flag=True, *, stmt=False):
            args = [ast.Constant(None), ast.Constant(start + i), ast.Constant(flag)]
            call = ast.Call(func=ast.Name(id=self.name, ctx=ast.Load()), args=args, keywords=[])
            return ast.copy_location(ast.Expr(value=call) if stmt else call, node)

        return mark

    def removed_terms(self, old, node, path):
        if not isinstance(old, ast.BoolOp) or node is None:
            return False
        terms = node.values if isinstance(node, ast.BoolOp) else [node]
        if len(terms) >= len(old.values):
            return False
        subset = Counter(map(_tree_hash, terms)) <= Counter(map(_tree_hash, old.values))
        self.skip(path, "OLD_ONLY" if subset else "UNPAIRED_OLD_REGION")
        return subset and (not isinstance(node, ast.BoolOp) or type(old.op) is type(node.op))

    def condition(self, old, node, path):
        # Only descend through truth contexts. A user object never crosses a
        # probe call boundary and its truth method is invoked just once.
        if isinstance(node, ast.BoolOp):
            previous = _operands(old, node)
            node.values = [self.condition(previous[i], v, f"{path}.values[{i}]")
                           for i, v in enumerate(node.values)]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            same = isinstance(old, ast.UnaryOp) and isinstance(old.op, ast.Not)
            node.operand = self.condition(old.operand if same else None, node.operand, path + ".operand")
        else:
            role = "context" if old is not None and _tree_hash(old) == _tree_hash(node) else "change"
            if _partial(node):
                role = "context"
                self.skip(path, "INNER_EVALUATION")
            mark = self.point(path, node, role, "start", "truthy", "falsy")
            choose = ast.copy_location(ast.IfExp(test=node, body=mark(1), orelse=mark(2, False)), node)
            return ast.copy_location(ast.BoolOp(op=ast.And(), values=[mark(), choose]), node)
        return node

    def decision(self, prev, node, path, role):
        head = node.test
        changed = prev is None or _tree_hash(head) != _tree_hash(prev)
        logical = isinstance(head, ast.BoolOp) or (isinstance(head, ast.UnaryOp) and isinstance(head.op, ast.Not))
        removed = self.removed_terms(prev, head, path)
        if (not changed or removed or (isinstance(head, ast.BoolOp) and isinstance(prev, ast.BoolOp)
                                       and type(prev.op) is type(head.op))):
            role = "context"
        elif not logical and _partial(head):
            role = "context"
            self.skip(path, "INNER_EVALUATION")
        mark = self.point(path, head, role, "test", "then", "else")
        if changed and logical:
            node.test = self.condition(prev, head, path)
        return mark

    def conditional_value(self, previous, value, path):
        prev = previous if isinstance(previous, ast.IfExp) else None
        mark = self.decision(prev.test if prev else None, value, path + ".test", "change")
        value.test = ast.copy_location(ast.BoolOp(op=ast.And(), values=[mark(), value.test]), value.test)
        for i, field in enumerate(("body", "orelse"), 1):
            term = getattr(value, field)
            guards = [mark(i)]
            if not prev or _tree_hash(getattr(prev, field)) != _tree_hash(term):
                if _partial(term):
                    self.skip(path + "." + field, "INNER_EVALUATION")
                else:
                    guards.append(self.point(path + "." + field, term, "change", "start")())
            # Return the original arm's value even if its truth method raises.
            expr = ast.BoolOp(op=ast.And(), values=[*guards, term])
            setattr(value, field, ast.copy_location(expr, term))

    def simple(self, old, node, path, role):
        if ((isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                or (isinstance(node, ast.AnnAssign) and node.value is None)):
            self.skip(path, "NO_EXECUTABLE_VALUE")
            return [node]
        value = getattr(node, "value", None)
        direct = value if isinstance(value, (ast.BoolOp, ast.IfExp)) and isinstance(
            node, (ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign)) else None
        previous = getattr(old, "value", None)
        ternary = isinstance(direct, ast.IfExp)
        if not ternary and _partial(node, direct):
            self.skip(path, "INNER_EVALUATION")
            role = "context"
        same_boolean = (isinstance(direct, ast.BoolOp) and isinstance(previous, ast.BoolOp)
                        and type(previous.op) is type(direct.op))
        removed = self.removed_terms(previous, value, path + ".value")
        if ((ternary or same_boolean or removed) and type(old) is type(node)
                and _without_value(old) == _without_value(node)):
            role = "context"
        mark = self.point(path, node, role, "reached")
        if ternary:
            self.conditional_value(previous, value, path + ".value")
        elif direct:
            # x and True and y / x or False or y: never coerce the returned value.
            operands = _operands(previous, value)
            terms = []
            for i, term in enumerate(value.values):
                prior = operands[i]
                kind = "context" if prior is not None and _tree_hash(prior) == _tree_hash(term) else "change"
                if _partial(term):
                    kind = "context"
                start = self.point(f"{path}.value.values[{i}]", term, kind, "start")
                terms.extend([start(flag=isinstance(value.op, ast.And)), term])
            value.values = terms
        return [mark(stmt=True), node]

    def statement(self, old, node, path, *, context=False):
        if isinstance(node, _SIMPLE):
            return self.simple(old, node, path, "context" if context else "change")
        if not isinstance(node, (ast.If, ast.For, ast.While)):
            self.skip(path, "UNSUPPORTED_REGION")
            return [node]
        paired = type(old) is type(node)
        name = "iter" if isinstance(node, ast.For) else "test"
        head, prev = getattr(node, name), getattr(old, name) if paired else None
        changed = not paired or _tree_hash(head) != _tree_hash(prev)
        if isinstance(node, ast.For) and paired:
            changed |= _tree_hash(node.target) != _tree_hash(old.target)
        role = "change" if changed and not context else "context"
        if isinstance(node, ast.If):
            mark = self.decision(prev, node, path + ".test", role)
        else:
            mark = self.point(path, node, role, "loop", "body", "exhausted")
            if changed and _partial(head):
                self.skip(path + "." + name, "INNER_EVALUATION")
        for i, field in enumerate(("body", "orelse"), 1):
            branch = getattr(node, field)
            if (not paired and old is not None and field == "body" and len(branch) == 1
                    and _tree_hash(branch[0]) == _tree_hash(old)):
                body = self.statement(None, branch[0], path + ".body[0]", context=True)
            else:
                body = self.block(getattr(old, field) if paired else [], branch, path + "." + field)
            setattr(node, field, [mark(i, stmt=True), *body])
        return [mark(stmt=True), node]

    def block(self, old, new, path, offset=0, *, old_offset=0):
        if max(len(old), len(new)) > 512:
            raise Limit
        a, b = list(map(_tree_hash, old)), list(map(_tree_hash, new))
        if a == b:
            return new
        ca, cb = Counter(a), Counter(b)
        common = ca.keys() & cb.keys()
        if ([k for k in a if k in common] != [k for k in b if k in common]
                or any(ca[k] != cb[k] for k in common)):
            self.skip(path, "AMBIGUOUS_MOVE_OR_REPEAT")
            return new
        result = []
        for tag, i, j, k, end in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag == "equal":
                result.extend(new[k:end])
                continue
            one = tag == "replace" and j - i == end - k == 1
            if i < j and not one:
                self.skip(f"{path}[{i + old_offset}:{j + old_offset}]",
                          "OLD_ONLY" if tag == "delete" else "UNPAIRED_OLD_REGION")
            for ix in range(k, end):
                previous = old[i] if one else None
                result.extend(self.statement(previous, new[ix], f"{path}[{ix + offset}]"))
        return result


def collect_points(phases, prepared, *windows):
    """Bind three point samples to the same participants as the entry counters."""
    from .coverage import UNKNOWN, _require, deltas
    try:
        _require(phases["status"] == "COMPLETE")
        maps, rows = {}, []
        for row in phases["rows"]:
            role, rank = row["role"], row["rank"]
            schema = prepared[role][rank]["point_maps"]
            _require(schema and schema == prepared[role][0]["point_maps"])
            if not rank:
                _require(not maps.keys() & schema.keys())
                maps.update(schema)
            copies = [w[role][rank]["point_counts"] for w in windows]
            _require(all(s.keys() == schema.keys() for s in copies))
            cuts = {k: [s[k] for s in copies] for k in schema}
            for k, data in cuts.items():
                size = sum(len(p["events"]) for p in schema[k]["points"])
                deltas(data, size)
            rows.append(dict(role=role, rank=rank, pid=row["pid"], epoch=row["epoch"], counts=cuts))
        return dict(status="COMPLETE", maps=maps, rows=rows,
                    **{k: phases[k] for k in ("request_id", "workload_id", "variant")})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return dict(UNKNOWN)


def locate(engine, source, frozen, parent):
    """Only the controller has file coordinates. Never use lines from ast.unparse."""
    from ..managed.planner import Rejected
    from ..managed.source import _read_functions
    from .coverage import UNKNOWN, _require
    try:
        phases, report = engine["phase_coverage"], engine["diff_coverage"]
        if phases["status"] == "NOT_RUN":
            return {"status": "NOT_RUN"}
        _require(phases["status"] == report["status"] == "COMPLETE" and frozen.id == source["snapshot"])
        previous = {(d["path"], d["qualname"]): d["after"] for d in (parent or {}).get("definitions", [])}
        files = {f.path: f for f in frozen.files}
        functions = {}
        for d in source["definitions"]:
            path, name = d["path"], d["qualname"]
            if path not in functions:
                functions[path] = _read_functions(files[path].after)[0]
            node = functions[path][name]
            schema = report["maps"][d["module"] + "." + name]
            _require(schema["before"] == previous.get((path, name), d["before"])
                     and schema["after"] == _tree_hash(node) == d["after"])
            nodes = list(ast.walk(node))
            for p in schema["points"]:
                index = p["node"]
                _require(type(index) is int and 0 <= index < len(nodes))
                n = nodes[index]
                p["span"] = [n.lineno, n.col_offset, n.end_lineno, n.end_col_offset]
        report["map_id"] = digest(report["maps"])
        return report
    except (Rejected, AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return dict(UNKNOWN)


def summary(engine, plan, phases):
    """Sum across ranks per definition. Missing or unusable evidence is never a miss."""
    from .coverage import UNKNOWN, _require, deltas
    try:
        data = engine["diff_coverage"]
        if phases["status"] == data["status"] == "NOT_RUN":
            return {"status": "NOT_RUN"}
        _require(phases["status"] == data["status"] == "COMPLETE"
                 and all(data[k] == phases[k] for k in ("request_id", "workload_id", "variant")))
        definitions = {d["module"] + "." + d["qualname"]: d for d in plan["source"]["definitions"]}
        _require(definitions and data["maps"].keys() == definitions.keys() and data["map_id"] == digest(data["maps"]))
        _require(len(phases["rows"]) == len(data["rows"]))
        points, omitted, totals = [], [], {}
        for entries, row in zip(phases["rows"], data["rows"]):
            _require(all(row[k] == entries[k] for k in ("role", "rank", "pid", "epoch")))
            _require(row["counts"].keys() == {k for k, d in definitions.items() if d["role"] == row["role"]})
            calls = deltas(entries["counts"], len(entries["receivers"]))
            for symbol, cuts in row["counts"].items():
                d, info = definitions[symbol], data["maps"][symbol]
                size = sum(len(p["events"]) for p in info["points"])
                _require(info["after"] == d["after"] and size <= MAX_SLOTS)
                counts = deltas(cuts, size)
                total = totals.setdefault(symbol, [[0] * size, [0] * size])
                for increments, hits, dest in zip(counts, calls, total):
                    _require(not any(increments) or any(hits[entries["receivers"].index(k)] for k in d["receivers"]))
                    for i, n in enumerate(increments):
                        dest[i] += n
        for symbol, d in definitions.items():
            info = data["maps"][symbol]
            where = dict(symbol=symbol, file=d["path"])
            omitted.extend({**where, **item} for item in info["omitted"])
            pos = 0
            for p in info["points"]:
                events = p["events"]
                canary, workload = [dict(zip(events, a[pos:pos + len(events)])) for a in totals[symbol]]
                pos += len(events)
                _require(len(p["span"]) == 4 and len(events) == len(workload) and events)
                if len(events) == 3 and events[0] != "loop":
                    for counts in (canary, workload):
                        _require(counts[events[0]] >= counts[events[1]] + counts[events[2]])
                points.append(dict(**where, role=p["role"], path=p["path"], span=p["span"],
                                   canary=canary, workload=workload,
                                   status="HIT" if workload[events[0]] else "MISS"))
        _require(points or omitted)
        return dict(status="PARTIAL" if omitted else "COMPLETE", scope="instrumented",
                    points=points, omitted=omitted)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return dict(UNKNOWN)

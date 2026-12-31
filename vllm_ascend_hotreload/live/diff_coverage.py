"""Bounded instrumentation of already-admitted Python definitions for one trial."""
import ast

from ..managed.planner import digest
from ..managed.source import _tree_hash
from .diff_regions import MAX_PATH, MAX_SLOTS, Limit, Regions, suites

_SIMPLE = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return, ast.Raise,
           ast.Break, ast.Continue, ast.Delete)
_NESTED = (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp, ast.IfExp, ast.BoolOp)


def _partial(node):
    return any(isinstance(n, _NESTED) or (isinstance(n, ast.Compare) and len(n.ops) > 1) for n in ast.walk(node))


def _negation(node):
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)


class Instrument:
    """Apply temporary counters to the candidate, then reconcile against the original diff."""

    def __init__(self, name, old, new, budget=MAX_SLOTS):
        self.name = name
        self.budget = budget
        self.counts, self.points = [], []
        self.index = {}
        for i, node in enumerate(ast.walk(new)):
            if i >= 4096:
                raise Limit
            self.index[node] = i
        if sum(1 for _ in ast.walk(old)) > 4096:
            raise Limit
        self.regions = Regions(old, new)
        self.omitted = self.regions.omitted
        self.schema = dict(before=_tree_hash(old), after=_tree_hash(new), points=self.points, omitted=self.omitted,
                           edit_id=digest(sorted(p for group in self.regions.edits.values() for p in group)))
        new.body = self.block(new.body)
        self.regions.reconcile(self.points)
        ast.fix_missing_locations(new)

    def point(self, path, node, precision, *events, supported=True):
        start = len(self.counts)
        if start + len(events) > self.budget or len(path) > MAX_PATH:
            raise Limit
        role = "change" if supported and path in self.regions.edits else "context"
        self.points.append(dict(node=self.index[node], path=path, role=role, precision=precision, events=list(events)))
        self.counts.extend([0] * len(events))

        def mark(i=0, flag=True, *, stmt=False):
            args = [ast.Constant(None), ast.Constant(start + i), ast.Constant(flag)]
            call = ast.Call(func=ast.Name(id=self.name, ctx=ast.Load()), args=args, keywords=[])
            return ast.copy_location(ast.Expr(value=call) if stmt else call, node)

        return mark

    def condition(self, node, path, *, decision=False):
        """Only coerce a result in a truth context. Never evaluate the operand twice."""
        if isinstance(node, ast.BoolOp):
            node.values = [self.condition(v, f"{path}.values[{i}]") for i, v in enumerate(node.values)]
        elif _negation(node):
            node.operand = self.condition(node.operand, path + ".operand")
        elif _partial(node):
            if path in self.regions.changed:
                self.regions.skip(path, "INNER_EVALUATION")
            return node
        elif not decision:
            return self.truth(node, path)
        # The enclosing if already records its decision. A changed *nested*
        # connective needs its own event, even when all its terms are unchanged.
        if not decision and path in self.regions.edits:
            return self.truth(node, path)
        return node

    def truth(self, node, path):
        mark = self.point(path, node, "condition", "start", "truthy", "falsy")
        choose = ast.copy_location(ast.IfExp(test=node, body=mark(1), orelse=mark(2, False)), node)
        return ast.copy_location(ast.BoolOp(op=ast.And(), values=[mark(), choose]), node)

    def decision(self, node, path):
        head = node.test
        logical = isinstance(head, ast.BoolOp) or _negation(head)
        supported = logical or not _partial(head)
        mark = self.point(path, head, "decision", "test", "then", "else", supported=supported)
        if path in self.regions.changed:
            node.test = self.condition(head, path, decision=True)
        return mark

    def value(self, node, path):
        """Use neutral guards in value contexts, preserving identity and short circuiting."""
        if isinstance(node, ast.IfExp):
            mark = self.decision(node, path + ".test")
            node.test = ast.copy_location(ast.BoolOp(op=ast.And(), values=[mark(), node.test]), node.test)
            for i, field in enumerate(("body", "orelse"), 1):
                term = getattr(node, field)
                key = path + "." + field
                guards = [mark(i)]
                if key in self.regions.edits:
                    guards.append(self.point(key, term, "operand", "start")())
                expr = ast.BoolOp(op=ast.And(), values=[*guards, self.value(term, key)])
                setattr(node, field, ast.copy_location(expr, term))
        elif isinstance(node, ast.BoolOp):
            terms = []
            for i, term in enumerate(node.values):
                key = f"{path}.values[{i}]"
                start = self.point(key, term, "operand", "start")
                terms.extend([start(flag=isinstance(node.op, ast.And)), self.value(term, key)])
            node.values = terms
        elif _negation(node):
            # A value-producing "not" may test the object returned by an
            # inner short circuit again. Do not replace that object by a bool.
            operand = node.operand
            key = path + ".operand"
            value = self.value(operand, key)
            if key in self.regions.edits:
                start = self.point(key, operand, "operand", "start")
                value = ast.copy_location(ast.BoolOp(op=ast.And(), values=[start(), value]), operand)
            node.operand = value
        elif path in self.regions.changed and _partial(node):
            self.regions.skip(path, "INNER_EVALUATION")
        return node

    def simple(self, node, path):
        if ((isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                or (isinstance(node, ast.AnnAssign) and node.value is None)):
            self.regions.skip(path, "NO_EXECUTABLE_VALUE")
            return [node]
        direct = (isinstance(node, (ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign))
                  and (isinstance(node.value, (ast.BoolOp, ast.IfExp)) or _negation(node.value)))
        supported = direct or not _partial(node)
        mark = self.point(path, node, "statement", "reached", supported=supported)
        if direct:
            node.value = self.value(node.value, path + ".value")
        elif not supported:
            self.regions.skip(path, "INNER_EVALUATION")
        return [mark(stmt=True), node]

    def statement(self, node, path):
        if isinstance(node, _SIMPLE):
            return self.simple(node, path)
        if node in self.regions.compound:
            for owner, field, _ in suites(node):
                setattr(owner, field, self.block(getattr(owner, field)))
            return [node]
        if not isinstance(node, (ast.If, ast.For, ast.While)):
            self.regions.skip(path, "UNSUPPORTED_REGION")
            return [node]
        before, first = [], []
        if isinstance(node, ast.If):
            mark = self.decision(node, path + ".test")
        else:
            mark = self.point(path, node, "loop", "loop", "body", "exhausted")
            if isinstance(node, ast.While) and path + ".test" in self.regions.changed:
                node.test = self.condition(node.test, path + ".test")
            if isinstance(node, ast.For):
                if path + ".iter" in self.regions.changed:
                    if _partial(node.iter):
                        self.regions.skip(path + ".iter", "INNER_EVALUATION")
                    else:
                        before.append(self.point(path + ".iter", node.iter, "operand", "start")(stmt=True))
                if path + ".target" in self.regions.changed:
                    first.append(self.point(path + ".target", node.target, "binding", "bound")(stmt=True))
        node.body = [mark(1, stmt=True), *first, *self.block(node.body)]
        node.orelse = [mark(2, stmt=True), *self.block(node.orelse)]
        return [*before, mark(stmt=True), node]

    def block(self, body):
        result = []
        for stmt in body:
            path = self.regions.statements.get(stmt)
            if path is None:
                result.append(stmt)
            else:
                result.extend(self.statement(stmt, path))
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
            # Recheck the pre-instrumentation inventory for each definition,
            # even when other definitions or other sites already have hits.
            fields = [field for item in info["points"] + info["omitted"] for field in item.get("edits", [])]
            _require(len(set(fields)) == len(fields) and digest(sorted(fields)) == info["edit_id"])
            _require(info["before"] == info["after"] or fields or info["omitted"])
            omitted.extend({**where, **item} for item in info["omitted"])
            pos = 0
            for p in info["points"]:
                _require(p["role"] in ("change", "context") and (p["role"] == "change") == bool(p.get("edits")))
                events = p["events"]
                canary, workload = [dict(zip(events, a[pos:pos + len(events)])) for a in totals[symbol]]
                pos += len(events)
                _require(len(p["span"]) == 4 and len(events) == len(workload) and events)
                if len(events) == 3 and events[0] != "loop":
                    for counts in (canary, workload):
                        _require(counts[events[0]] >= counts[events[1]] + counts[events[2]])
                points.append(dict(**where, role=p["role"], path=p["path"], span=p["span"],
                                   precision=p["precision"], edits=p.get("edits", []), canary=canary, workload=workload,
                                   status="HIT" if workload[events[0]] else "MISS"))
        _require(points or omitted)
        return dict(status="PARTIAL" if omitted else "COMPLETE", scope="instrumented",
                    points=points, omitted=omitted)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return dict(UNKNOWN)

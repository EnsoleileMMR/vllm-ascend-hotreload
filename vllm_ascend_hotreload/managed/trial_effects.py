"""Attach a bounded set of trial effects to the signed definition inventory.

Only compare the old and new bodies. This is an incremental guard for existing
runtime state, not a purity test for Python or an alternative to restart.analyze.
"""
import ast
import copy
import hashlib
from collections import Counter


def _field(node):
    path = []
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "self" and path:
        return ".".join(reversed(path))


class _LiteralBranches(ast.NodeTransformer):
    """Only fold literal booleans. Never evaluate application code."""

    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return node.body if node.test.value else node.orelse
        return node


def _digest(value):
    # Bound the size of joins and self-referential updates such as i = i + i.
    return hashlib.sha256(repr(value).encode()).digest()


def _names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.List, ast.Tuple)):
        for element in target.elts:
            yield from _names(element)
    elif isinstance(target, ast.Starred):
        yield from _names(target.value)


class _Inputs:
    """Track reaching local definitions, not every edit above a write."""

    def __init__(self):
        self.values = {}

    def signature(self, node):
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        return ast.dump(node), tuple((k, self.values[k]) for k in sorted(names & self.values.keys()))

    def bind(self, node, guards):
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            return
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [name for target in targets for name in _names(target)]
        if names and node.value is not None:
            value = self.signature(node)
            for name in names:
                prior = self.values.get(name) if isinstance(node, ast.AugAssign) else None
                self.values[name] = _digest((guards, value, prior))

    def join(self, yes, no):
        # The next statement can see either branch, including an old binding
        # when only one branch assigned. Avoid tainting unrelated locals.
        self.values = {k: yes.get(k) if yes.get(k) == no.get(k) else _digest((yes.get(k), no.get(k)))
                       for k in yes.keys() | no.keys()}


def _effects(fn, scratch=()):
    # A single binding at function scope can also name an array, including a
    # CPU tensor's NumPy view. Never resolve properties on the planning side.
    protected = set()
    if scratch:
        from .owned_state import scratch_aliases, _scratch_write
        protected.update(scratch_aliases(fn, scratch))
        protected.update(n for n in ast.walk(fn) if _scratch_write(n, scratch))
    aliases = {}
    unknown = "<dynamic>"

    def source(node):
        if isinstance(node, ast.Subscript):
            return source(node.value)
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            if field := _field(node):
                return field
            base = source(node.value)
            if base:
                return unknown if base == unknown else base + "." + node.attr
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "numpy"
                    and not node.args and not node.keywords):
                return source(node.func.value)
            if (isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"):
                key = node.args[1]
                if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                        and key.value.isidentifier() and len(node.args) == 2):
                    return key.value
                return unknown

    stores = Counter(n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    for stmt in ast.walk(fn):
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for dest in targets:
                if isinstance(dest, ast.Name) and (field := source(stmt.value)):
                    aliases[dest.id] = field if stores[dest.id] == 1 and stmt in fn.body else unknown

    result = Counter()

    def block(body, guards):
        exits = []
        for stmt in body:
            path = visit(stmt, guards)
            if path:
                guards += (("prior_exit", path),)
                exits.append(path)
        return tuple(exits)

    def visit(node, guards=(), statement=None):
        if isinstance(node, ast.stmt):
            statement = node

        def record(kind, field):
            # Exclude only the exact direct writes proven to belong to this
            # signed workspace. Nested mutations remain separate AST nodes.
            if node in protected or kind == "array" and statement in protected and node in statement.targets:
                return
            if field:
                if field == unknown:
                    kind = "unresolved"
                result[kind, field, guards, inputs.signature(statement)] += 1

        if isinstance(node, ast.If):
            visit(node.test, guards, node)
            condition = inputs.signature(node.test)
            initial = inputs.values.copy()
            yes = block(node.body, guards + (("if", condition),))
            branch, inputs.values = inputs.values, initial
            no = block(node.orelse, guards + (("else", condition),))
            inputs.join(branch, inputs.values)
            if yes or no:
                return ("if", condition, yes, no)
            return

        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            record("array", source(node))
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            record("unresolved", source(node))
        if isinstance(node, ast.Call):
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if attr in {
                    "add", "append", "clear", "discard", "extend", "insert", "pop", "remove",
                    "setdefault", "update", "__setitem__", "__delitem__"}:
                record("container", source(node.func.value))
            elif attr == "zero_":
                record("zero", source(node.func.value))
            elif attr and ast.unparse(node.func.value) in ("np.random", "numpy.random", "random", "torch.random"):
                record("process_rng", ast.unparse(node.func))
            elif attr.endswith("_"):
                record("unresolved", source(node.func.value))
            elif isinstance(node.func, ast.Name) and node.func.id in ("setattr", "delattr"):
                if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "self":
                    record("unresolved", unknown)
            elif attr == "copyto" and ast.unparse(node.func.value) in ("np", "numpy") and node.args:
                record("array", source(node.args[0]))
            elif (isinstance(statement, ast.Expr) and statement.value is node
                  and isinstance(node.func, ast.Name) and not any(kw.arg == "out" for kw in node.keywords)):
                # An opaque, standalone helper may retain or mutate a field.
                # Compare the call site and its guards. Do not infer writes to
                # every argument from unrelated changes in other inputs.
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    if field := source(arg):
                        result["unresolved", field, guards, ast.dump(node)] += 1
            for kw in node.keywords:
                if kw.arg == "out":
                    outputs = kw.value.elts if isinstance(kw.value, (ast.Tuple, ast.List)) else [kw.value]
                    for output in outputs:
                        record("array", source(output))

        for key, value in ast.iter_fields(node):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                context = guards
                if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
                    condition = node.test if isinstance(node, ast.While) else node.iter
                    context += ((type(node).__name__, key, inputs.signature(condition)),)
                initial = inputs.values.copy()
                block(value, context)
                # A loop can have zero iterations. A nested definition has
                # its own scope, even when it captures an outer variable.
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inputs.values = initial
                else:
                    inputs.join(inputs.values, initial)
                continue
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, ast.AST):
                    visit(child, guards, statement)
        inputs.bind(node, guards)
        if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return type(node).__name__
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)):
            if any(isinstance(n, (ast.Return, ast.Raise, ast.Break, ast.Continue)) for n in ast.walk(node)):
                return ("flow", inputs.signature(node))

    inputs = _Inputs()
    block(fn.body, ())
    return result


def _index(raw):
    module = _LiteralBranches().visit(ast.parse(raw))
    methods = {}
    for item in module.body:
        if isinstance(item, ast.FunctionDef):
            methods[item.name] = item
        if isinstance(item, ast.ClassDef):
            for method in item.body:
                if isinstance(method, ast.FunctionDef):
                    methods[item.name + "." + method.name] = method
    return methods


def _redundant_zero(before, after, field):
    """Different UVA submissions are beyond a checkpoint of the staging vector."""
    candidate = copy.deepcopy(after)
    for n in ast.walk(candidate):
        if not isinstance(n, ast.If) or n.orelse or len(n.body) != 1:
            continue
        stmt, test = n.body[0], n.test
        if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                or not isinstance(stmt.value, ast.Constant) or type(stmt.value.value) is not int
                or stmt.value.value != 0 or not isinstance(test, ast.Compare) or len(test.ops) != 1
                or not isinstance(test.ops[0], ast.NotEq) or ast.dump(test.comparators[0]) != ast.dump(stmt.value)):
            continue
        target = stmt.targets[0]
        if (not isinstance(target, ast.Subscript) or not isinstance(target.slice, ast.Name)
                or _field(target.value) != field):
            continue
        read = copy.deepcopy(target)
        read.ctx = ast.Load()
        if ast.dump(read) != ast.dump(test.left):
            continue
        # Normalize this one edit, preserving all other conditions and calls.
        class UndoGuard(ast.NodeTransformer):
            def visit_If(self, node):
                return stmt if node is n else self.generic_visit(node)
        return ast.dump(UndoGuard().visit(candidate)) == ast.dump(before)
    return False


def trial_effects(snapshot, members, owned=None):
    """Generate only from the immutable snapshot and the resolved sites."""
    targets = set()
    selected = [m for m in members if m["role"] in ("worker", "engine") and m["kind"] == "python"]
    for file in snapshot.files:
        rows = [m for m in selected if m["path"] == file.path]
        if not rows:
            continue
        before, after = _index(file.before), _index(file.after)
        for row in rows:
            name = row["qualname"]
            if name not in before or name not in after:
                continue  # insertions/deletions have a separate module lifecycle
            scratch = {symbol.rpartition(".")[2] for symbol, proof in (owned or {}).items()
                       if row["module"] + "." + name in proof["callers"]
                       and {r.rpartition(".")[0] for r in row["receivers"]} == set(proof["owners"])}
            a, b = _effects(before[name], scratch), _effects(after[name], scratch)
            for kind, path, _, _ in (a - b) + (b - a):
                if kind == "array" and path.endswith(".np") and _redundant_zero(before[name], after[name], path):
                    kind = "staged_zero"
                for receiver in row["receivers"]:
                    targets.add((receiver, kind, path))
    return sorted(targets)

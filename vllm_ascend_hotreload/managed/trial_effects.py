"""Attach a bounded set of trial effects to the signed definition inventory.

Only compare the old and new bodies. This is an incremental guard for existing
runtime state, not a purity test for Python or an alternative to restart.analyze.
"""
import ast
import copy
from collections import Counter


def _field(node):
    path = []
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "self" and path:
        return ".".join(reversed(path))


def _exits(stmt):
    """Earlier exits also guard a later write, even if the write itself is untouched."""
    if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return type(stmt).__name__  # Changing the return value alone does not change reachability.
    if isinstance(stmt, ast.If):
        def paths(branch):
            return tuple(v for child in branch if (v := _exits(child)))
        yes, no = paths(stmt.body), paths(stmt.orelse)
        if yes or no:
            return ("If", ast.dump(stmt.test), yes, no)
    elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)):
        # For compound statements retain the whole conditional region conservatively.
        if any(isinstance(n, (ast.Return, ast.Raise, ast.Break, ast.Continue)) for n in ast.walk(stmt)):
            return ("flow", ast.dump(stmt))


def _effects(fn):
    # A single binding at function scope can also name an array, including a
    # CPU tensor's NumPy view. Never resolve properties on the planning side.
    stores = Counter(n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    aliases = {}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            value = stmt.value
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "numpy" and not value.args and not value.keywords):
                value = value.func.value
            if stores[name] == 1:
                aliases[name] = _field(value)

    def source(node):
        while isinstance(node, ast.Subscript):
            node = node.value
        return aliases.get(node.id) if isinstance(node, ast.Name) else _field(node)

    result = Counter()

    def visit(node, guards=(), statement=None):
        if isinstance(node, ast.stmt):
            statement = node

        def record(kind, field):
            if field:
                result[kind, field, guards, ast.dump(statement)] += 1

        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            record("array", source(node))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "add", "append", "clear", "discard", "extend", "insert", "pop", "remove",
                    "setdefault", "update", "__setitem__", "__delitem__"}:
                record("container", source(node.func.value))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "zero_":
                record("zero", source(node.func.value))
            if isinstance(node.func, ast.Attribute) and ast.unparse(node.func.value) in (
                    "np.random", "numpy.random", "random", "torch.random"):
                record("process_rng", ast.unparse(node.func))
            for kw in node.keywords:
                if kw.arg == "out":
                    record("array", source(kw.value))
        for key, value in ast.iter_fields(node):
            context = guards
            if isinstance(node, (ast.If, ast.While, ast.For)) and key in ("body", "orelse"):
                condition = node.iter if isinstance(node, ast.For) else node.test
                context += ((type(node).__name__, key, ast.dump(condition)),)
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, ast.AST):
                    visit(child, context, statement)
                    if isinstance(child, ast.stmt) and (exit_path := _exits(child)):
                        context += (("prior_exit", exit_path),)

    visit(fn)
    return result


def _index(raw):
    module = ast.parse(raw)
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


def trial_effects(snapshot, members):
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
            a, b = _effects(before[name]), _effects(after[name])
            for kind, path, _, _ in (a - b) + (b - a):
                if kind == "array" and path.endswith(".np") and _redundant_zero(before[name], after[name], path):
                    kind = "staged_zero"
                for receiver in row["receivers"]:
                    targets.add((receiver, kind, path))
    return sorted(targets)

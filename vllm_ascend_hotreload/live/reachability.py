"""Relate live Python call sites to lifecycle boundaries across class/module files."""
import ast
import types

from ..managed.restart import _GRAPH, _STARTUP, _STEP, call_paths
from ..managed.source import _installed_node
from .discovery import _descriptor, _function, _mapping, _symbol


def _methods(cls):
    """Include inherited implementations called by super(), even when overridden."""
    for base in cls.__mro__:
        if base is object or base.__module__.startswith(("torch.", "builtins")):
            continue
        for name, attr in vars(base).items():
            fn = _function(attr)
            if fn is None:
                continue
            seen = set()
            while fn not in seen:
                seen.add(fn)
                wrapped = _function(vars(fn).get("__wrapped__"))
                if wrapped is None:
                    break
                fn = wrapped
            yield name, fn


def _capture_calls(node, runner):
    """Prune only inactive capture setup branches on the actual runner.

    A capture entry may also profile a feature via dummy execute_model calls.
    Never erase edges inside a forward, a capture stream or an initializer.
    """
    storage = _mapping(runner)
    for stmt in ast.walk(node):
        if not isinstance(stmt, ast.If):
            continue
        guard = stmt.test
        tests = guard.values if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else (guard,)
        for expr in tests:
            if (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.IsNot)
                    and isinstance(expr.comparators[0], ast.Constant) and expr.comparators[0].value is None
                    and isinstance(expr.left, ast.Attribute) and isinstance(expr.left.value, ast.Name)
                    and expr.left.value.id == "self" and expr.left.attr in storage
                    and storage[expr.left.attr] is None and _descriptor(type(runner), expr.left.attr) is None):
                stmt.body = []
                break


def _calls(fn, possible, *, direct, capture_runner=None):
    """Check actual call expressions. Merely storing a bound method is not a call."""
    try:
        node = _installed_node(fn)
    except (OSError, TypeError, SyntaxError, IndexError, ValueError):
        # Unavailable source can only add dependencies, never discharge them.
        return possible
    if capture_runner is not None:
        _capture_calls(node, capture_runner)
    names = set()
    for item in ast.walk(node):
        if not isinstance(item, ast.Call):
            continue
        callee = item.func
        if isinstance(callee, ast.Name):
            names.add(callee.id)
        elif isinstance(callee, ast.Attribute):
            root = callee.value
            if (not direct or (isinstance(root, ast.Name) and root.id in ("self", "cls"))
                    or (isinstance(root, ast.Call) and isinstance(root.func, ast.Name) and root.func.id == "super")):
                names.add(callee.attr)
        elif (isinstance(callee, ast.Call) and isinstance(callee.func, ast.Name)
              and callee.func.id == "getattr" and len(callee.args) >= 2 and isinstance(callee.args[1], ast.Constant)):
            names.add(callee.args[1].value)
    return possible & names


def _live_edges(cls, symbol, aliases, direct, *, module_function=False, runner=None):
    """Trace callers back to lifecycle roots, avoiding a full scan of imported files."""
    methods = list(_methods(cls))
    owner, name = symbol[1].rsplit(".", 1) if "." in symbol[1] else ("", symbol[1])
    target = owner + "." + name if owner else name
    edges = {target: set()}
    pending = {alias: target for alias in aliases}
    if not module_function:
        pending[name] = target
    live = cls.__qualname__ + "."
    while pending or module_function:
        extra = {}
        for method, fn in methods:
            caller = live + method
            if caller == target:
                continue
            possible = set(fn.__code__.co_names)
            possible.update(c for c in fn.__code__.co_consts if type(c) is str and c.isidentifier())
            refs = {n: pending[n] for n in possible & pending.keys()}
            if module_function:
                for n in possible:
                    value = fn.__globals__.get(n)
                    if _symbol(_function(value)) == symbol:
                        refs[n] = target
                    elif type(value) is types.ModuleType and vars(value).get("__name__") == symbol[0]:
                        refs[name] = target
            if not refs:
                continue
            called = _calls(fn, refs.keys(), direct=direct and not module_function,
                            capture_runner=runner if method == "capture_model" else None)
            if called:
                if caller not in edges:
                    extra[method] = caller
                edges.setdefault(caller, set()).update(refs[k] for k in called)
        pending = extra
        module_function = False
    return {k: sorted(values) for k, values in edges.items()}


def dependencies(index, identity, sites, references):
    """Merge controller evidence for old/new code with live MRO, helper and import edges."""
    impact = dict(identity.get("dependencies", {}))
    symbol = identity["module"], identity["qualname"]
    standalone = "." not in symbol[1]
    classes = {}
    for key, target in sites.items():
        if not standalone:
            classes.setdefault(type(target.owner), (set(), True))
    # Check owning classes and parents of nested helpers and stored callbacks.
    for path in list(sites) + list(references):
        prefix, _, alias = path.rpartition(".")
        local = True
        while prefix:
            obj = index.owners.get(prefix)
            if obj is not None:
                names, direct = classes.setdefault(type(obj), (set(), False))
                if local and path in references:
                    names.add(alias)
            prefix = prefix.rpartition(".")[0]
            local = False
    if standalone:
        for obj in index.owners.values():
            classes.setdefault(type(obj), (set(), False))
    runner = index.owners.get("runner")
    if runner is not None and (_descriptor(type(runner), "__getattribute__") is not object.__getattribute__
                               or sum(type(o) is type(runner) for o in index.owners.values()) > 1):
        runner = None
    for cls, (aliases, direct) in classes.items():
        edges = _live_edges(cls, symbol, aliases, direct, module_function=standalone,
                            runner=runner if cls is type(runner) else None)
        for kind, roots in (("startup", _STARTUP), ("graph", _GRAPH), ("step", _STEP)):
            chain = call_paths(edges, roots).get(symbol[1])
            if chain and (kind not in impact or len(chain) < len(impact[kind])):
                impact[kind] = chain
    for ref in references:
        if ref.startswith("model.") and "graph" not in impact:
            impact["graph"] = [ref, symbol[1]]
    return impact

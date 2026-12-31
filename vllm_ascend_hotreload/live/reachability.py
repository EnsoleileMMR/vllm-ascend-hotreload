"""Relate live Python call sites to lifecycle boundaries across class/module files."""
import ast
import dis
import sys
import types

from ..managed.restart import _GRAPH, _STARTUP, _STEP, call_paths
from ..managed.source import _installed_node
from .discovery import ClassBody, _descriptor, _function, _mapping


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


def _inactive_profile(node, runner):
    """The V2 runner can run dummy steps *after* capturing the decoder.

    A temporary field may have been live during capture and cleared since.
    Only discharge the profiling call for disabled speculative decoding.
    Keep every other edge, including other calls in the same branch.
    """
    storage = _mapping(runner)
    for name in ("speculative_config", "speculator", "adaptive_verification"):
        if name not in storage or storage[name] is not None or _descriptor(type(runner), name) is not None:
            return None
    def attribute(expr, name):
        return (isinstance(expr, ast.Attribute) and expr.attr == name
                and isinstance(expr.value, ast.Name) and expr.value.id == "self")

    def disabled(test):
        terms = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
        return any(isinstance(t, ast.Compare) and attribute(t.left, "adaptive_verification")
                   and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
                   and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None
                   for t in terms)

    # Track simple local aliases in the same block, with exactly one assignment.
    # Never infer an inactive branch from fields that may have been written here.
    from collections import Counter
    writes = Counter(n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    if any(attribute(n, "adaptive_verification") and not isinstance(n.ctx, ast.Load) for n in ast.walk(node)):
        return None
    for block in ast.walk(node):
        if not isinstance(block, (ast.With, ast.FunctionDef, ast.If)):
            continue
        aliases, recorded = set(), False
        for stmt in block.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                    and writes[stmt.targets[0].id] == 1 and attribute(stmt.value, "cudagraph_manager")):
                aliases.add(stmt.targets[0].id)
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                fn = stmt.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "capture":
                    recorded |= (attribute(fn.value, "cudagraph_manager")
                                 or isinstance(fn.value, ast.Name) and fn.value.id in aliases)
            if recorded and isinstance(stmt, ast.If) and disabled(stmt.test):
                first = stmt.body[0]
                if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
                        and attribute(first.value.func, "profile_adaptive_verification")):
                    return first.value
    return None


def _calls(fn, possible, *, direct, capture_runner=None):
    from .dependencies import index
    try:
        if capture_runner is not None:
            # This exception depends on mutable runner state, never cache it.
            names = _call_names(fn, direct, capture_runner)
        else:
            names = index.names(fn.__code__, "direct_calls" if direct else "calls",
                                lambda _: _call_names(fn, direct, None))
    except (OSError, TypeError, SyntaxError, IndexError, ValueError):
        # Source unavailable: retain the conservative bytecode edges.
        return possible
    return possible & names


def _call_names(fn, direct, capture_runner):
    """Check actual call expressions. Merely storing a bound method is not a call."""
    node = _installed_node(fn)
    inactive = _inactive_profile(node, capture_runner) if capture_runner is not None else None
    names = set()
    for item in ast.walk(node):
        if not isinstance(item, ast.Call) or item is inactive:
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
    return names


def _implementation(value):
    """Follow vLLM's actual platform dispatcher, never arbitrary callable proxies."""
    dispatcher = sys.modules.get("vllm.triton_utils.dispatcher")
    if type(dispatcher) is types.ModuleType and type(value) is vars(dispatcher).get("KernelOverride"):
        fields = _mapping(value)
        if fields.get("_impl") is fields.get("func"):
            value = fields.get("_impl")
    return _function(value)


def _live_imports(module):
    """Build the reverse live import index once per local module inventory."""
    imports = {}
    dispatcher = sys.modules.get("vllm.triton_utils.dispatcher")
    wrapper = vars(dispatcher).get("KernelOverride") if type(dispatcher) is types.ModuleType else None
    for key, mod in tuple(sys.modules.items()):
        if (type(key) is not str or type(mod) is not types.ModuleType
                or key != module and key.partition(".")[0] not in ("vllm", "vllm_ascend")):
            continue
        namespace = vars(mod)
        for attr, value in tuple(namespace.items()):
            fn = _implementation(value) if type(value) is wrapper else value
            if type(fn) is types.FunctionType and type(attr) is str:
                imports.setdefault(fn, []).append((namespace, attr))
    return imports


def _module_callers(symbol, index):
    """Follow live from-imports backwards, parsing only potential callers."""
    module, name = symbol
    if index.call_imports is None:
        index.call_imports = _live_imports(module)
    imports = index.call_imports
    found = {_function(vars(sys.modules[module])[name]): name}
    edges = {name: set()}
    pending = list(found)
    for target in pending:
        for namespace, attr in imports.get(target, ()):
            for fn in tuple(namespace.values()):
                if (type(fn) is not types.FunctionType or fn.__globals__ is not namespace
                        or fn.__qualname__ != fn.__name__ or attr not in fn.__code__.co_names
                        or not _calls(fn, {attr}, direct=True)):
                    continue
                if fn not in found:
                    found[fn] = fn.__name__ if fn.__module__ == module else fn.__module__ + "." + fn.__name__
                    pending.append(fn)
                edges.setdefault(found[fn], set()).add(found[target])
    return found, edges


def _live_edges(cls, symbol, aliases, direct, *, functions=None, runner=None, field_only=False):
    """Trace callers back to lifecycle roots, avoiding a full scan of imported files."""
    methods = list(_methods(cls))
    owner, name = symbol[1].rsplit(".", 1) if "." in symbol[1] else ("", symbol[1])
    target = owner + "." + name if owner else name
    edges = {target: set()}
    pending = {alias: target for alias in aliases}
    module_function = functions is not None
    if not module_function and not field_only:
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
                    impl = _implementation(value)
                    if impl in functions:
                        refs[n] = functions[impl]
                    elif type(value) is types.ModuleType and vars(value).get("__name__") == symbol[0]:
                        for attr in possible:
                            impl = _implementation(vars(value).get(attr))
                            if impl in functions:
                                refs[attr] = functions[impl]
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


def _loop_calls(fn, fields, methods):
    """Recognize direct calls on members of an observed list (e.g. logits processors)."""
    if not fields.intersection(fn.__code__.co_names) or not methods.keys() & set(fn.__code__.co_names):
        return set()
    try:
        node = _installed_node(fn)
    except (OSError, TypeError, SyntaxError, IndexError, ValueError):
        return set()
    calls = set()
    for loop in ast.walk(node):
        if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and isinstance(loop.iter, ast.Attribute) and loop.iter.attr in fields
                and isinstance(loop.iter.value, ast.Name) and loop.iter.value.id == "self"):
            continue
        name = loop.target.id
        body = [t for stmt in loop.body for t in ast.walk(stmt)]
        if any(isinstance(t, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef))
               or isinstance(t, ast.Name) and t.id == name and not isinstance(t.ctx, ast.Load) for t in body):
            continue
        for item in body:
            if (isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                    and isinstance(item.func.value, ast.Name) and item.func.value.id == name
                    and item.func.attr in methods):
                calls.add(methods[item.func.attr])
    return calls


def _pipeline(index, cls, edges):
    """Connect a processor back to its live container and the runner's callable field."""
    methods = {key.rsplit(".", 1)[1]: key for key in edges if key.rpartition(".")[0] == cls.__qualname__}
    if not methods or _descriptor(cls, "__getattribute__") is not object.__getattribute__:
        return set()
    parents = set()
    for path, obj in index.owners.items():
        if not path.startswith("runner.") or path.count(".") != 1:
            continue
        parent = type(obj)
        if _descriptor(parent, "__getattribute__") is not object.__getattribute__:
            continue
        fields = {key for key, seq in _mapping(obj).items()
                  if type(key) is str and type(seq) in (tuple, list) and _descriptor(parent, key) is None
                  and any(type(item) is cls for item in seq)}
        if not fields:
            continue
        for name, fn in _methods(parent):
            calls = _loop_calls(fn, fields, methods)
            if calls:
                caller = parent.__qualname__ + "." + name
                edges.setdefault(caller, []).extend(sorted(calls))
                for label, refs in _live_edges(parent, ("", caller), (), True).items():
                    edges.setdefault(label, []).extend(refs)
                parents.add(parent)
    return parents


def _local_launch(fn, module, name, *, grid=False):
    """Prove a function-local from-import from the installed method, without importing anything."""
    code = fn.__code__
    if module not in code.co_names or name not in code.co_names:
        return
    instructions = tuple(dis.get_instructions(code))
    aliases = []
    for i, op in enumerate(instructions):
        if op.opname != "IMPORT_NAME" or op.argval != module or i < 2:
            continue
        level, names = instructions[i - 2:i]
        if level.opname != "LOAD_CONST" or level.argval != 0 or names.opname != "LOAD_CONST":
            continue
        for j in range(i + 1, len(instructions) - 1, 2):
            field, store = instructions[j:j + 2]
            if field.opname != "IMPORT_FROM" or store.opname != "STORE_FAST":
                break
            if field.argval == name:
                aliases.append(store.argval)
    if len(aliases) != 1:
        return
    alias, = aliases
    if (alias in code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
            or sum(op.argval == alias and op.opname in ("STORE_FAST", "DELETE_FAST") for op in instructions) != 1):
        return
    try:
        node = _installed_node(fn)
    except (IndexError, OSError, SyntaxError, TypeError, ValueError):
        return
    body = [part for stmt in node.body for part in ast.walk(stmt)]
    calls = set()
    for n in body:
        if not isinstance(n, ast.Call):
            continue
        if grid and not isinstance(n.func, ast.Subscript):
            continue
        entry = n.func.value if grid else n.func
        if isinstance(entry, ast.Name) and entry.id == alias:
            calls.add(entry)
    if (calls and not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
                          for n in body)
            and all(n in calls for n in body if isinstance(n, ast.Name) and n.id == alias)):
        return alias


def _local_callers(index, symbol, cls, impact, guards):
    """Anchor a lazy launcher at concrete model owners and their current method chain."""
    module, name = symbol
    for method, fn in _methods(cls):
        alias = _local_launch(fn, module, name)
        if not alias:
            continue
        entry = cls.__qualname__ + "." + method
        edges = _live_edges(cls, ("", entry), (), True)
        startup = call_paths(edges, _STARTUP).get(entry)
        if startup:
            impact["startup"] = [*startup, name]
            continue
        chain = call_paths(edges, _GRAPH).get(entry)
        if not chain or _function(_descriptor(cls, method)) is not fn:
            continue
        methods = {key.rpartition(".")[2]: _function(_descriptor(cls, key.rpartition(".")[2])) for key in chain}
        owners = [(path, id(obj)) for path, obj in index.owners.items() if type(obj) is cls
                  and (path == "model" or path.startswith("model.")) and not methods.keys() & _mapping(obj).keys()]
        if not owners or None in methods.values():
            continue
        guards.append((alias, owners, [(k, id(f), id(f.__code__)) for k, f in methods.items()]))
        impact.setdefault("graph", [*chain, name])


def dependencies(index, identity, sites, references, *, local_imports=None):
    """Merge controller evidence for old/new code with live MRO, helper and import edges."""
    impact = dict(identity.get("dependencies", {}))
    symbol = identity["module"], identity["qualname"]
    standalone = "." not in symbol[1]
    classes = {}
    for key, target in sites.items():
        if not standalone:
            classes.setdefault(target.owner if isinstance(target, ClassBody) else type(target.owner), (set(), True))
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
    optional = impact.pop("optional_profile", None)
    if (optional and runner is not None and type(runner) in classes
            and optional == type(runner).__qualname__ + ".capture_model"
            and "capture_model" not in _mapping(runner)):
        capture = _function(_descriptor(type(runner), "capture_model"))
        if capture and capture.__module__ == symbol[0]:
            # The signed source graph has no other path. Re-check the live
            # optional edge; all other runtime paths are still merged below.
            if not _calls(capture, {"profile_adaptive_verification"}, direct=True, capture_runner=runner):
                impact.pop("graph", None)
    functions, helpers = _module_callers(symbol, index) if standalone else (None, {})
    callers = set(identity.get("model_callers", ())) if standalone else set()
    models = ({type(obj) for path, obj in index.owners.items() if path == "model" or path.startswith("model.")}
              if callers else set())
    for cls, (aliases, direct) in classes.items():
        if standalone and local_imports is not None:
            _local_callers(index, symbol, cls, impact, local_imports)
        edges = _live_edges(cls, symbol, aliases, direct, functions=functions,
                            runner=runner if cls is type(runner) else None)
        for caller, callees in helpers.items():
            edges[caller] = sorted(callees)
        if cls in models:
            # A model need not name every execution method "forward". Only
            # extend a joint edit via a matching live method and call chain.
            for method, fn in _methods(cls):
                root = f"{fn.__module__}.{fn.__qualname__}"
                if root in callers:
                    path = call_paths(edges, {method}).get(symbol[1])
                    if path and path[0] == cls.__qualname__ + "." + method:
                        impact["model_helper"] = [root, *path[1:]]
        # A sampler, for example, can be invoked via runner.sampler(...).
        # __call__ alone is not evidence of step execution.
        stages = _pipeline(index, cls, edges) if runner is not None else set()
        for stage in stages | {cls}:
            entry = stage.__qualname__ + ".__call__"
            if runner is None or entry not in edges:
                continue
            attrs = {n for n, value in _mapping(runner).items() if type(n) is str and type(value) is stage
                     and _descriptor(type(runner), n) is None}
            if attrs:
                parent = _live_edges(type(runner), ("", entry), attrs, True, runner=runner, field_only=True)
                for caller, callees in parent.items():
                    edges.setdefault(caller, []).extend(callees)
        for kind, roots in (("startup", _STARTUP), ("graph", _GRAPH), ("step", _STEP)):
            chain = call_paths(edges, roots).get(symbol[1])
            if chain and (kind not in impact or len(chain) < len(impact[kind])):
                impact[kind] = chain
    for ref in references:
        if ref.startswith("model.") and "graph" not in impact:
            impact["graph"] = [ref, symbol[1]]
    return impact

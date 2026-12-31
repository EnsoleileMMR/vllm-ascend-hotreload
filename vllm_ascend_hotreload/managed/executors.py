"""Match direct, worker-owned Triton executor calls without executing a constructor."""
import ast


def _attr(node, attr):
    return isinstance(node, ast.Attribute) and node.attr == attr


def _self(node, attr):
    return _attr(node, attr) and isinstance(node.value, ast.Name) and node.value.id == "self"


def _holder(methods):
    # Do not infer a cache protocol from the name of a model or a file.
    if not {"__init__", "compile", "executor"} <= methods.keys():
        return False
    init = methods["__init__"]
    if len(init.args.args) < 2:
        return False
    param = init.args.args[1].arg
    uses = [n for n in ast.walk(init) if isinstance(n, ast.Name) and n.id == param]
    if any(_self(n, "kernel") and isinstance(n.ctx, ast.Load) for n in ast.walk(init)):
        return False  # the constructor derives persistent state from the old kernel
    if len(uses) != 1 or not any(
        isinstance(s, ast.Assign) and len(s.targets) == 1 and _self(s.targets[0], "kernel")
        and s.value is uses[0] for s in init.body
    ):
        return False
    body = list(ast.walk(methods["compile"]))
    return (any(isinstance(n, ast.Call) and _attr(n.func, "warmup")
                and _self(n.func.value, "kernel") for n in body)
            and any(isinstance(n, ast.Subscript) and _self(n.value, "_compiled_cache")
                    and isinstance(n.ctx, ast.Store) for n in body)
            and any(isinstance(n, ast.Call) and _self(n.func, "_get_or_compile")
                    for n in ast.walk(methods["executor"])))


def executor_method(definitions, key):
    """A method name alone is not evidence of a compiled executor."""
    cls, sep, method = key.rpartition(".")
    if not sep or method not in ("compile", "executor"):
        return False
    names = ("__init__", "compile", "executor")
    return _holder({m: definitions[cls + "." + m] for m in names if cls + "." + m in definitions})


def _edits(before, after):
    from .source import _tree_hash
    return [key for key, fn in before.defs.items()
            if executor_method(before.defs, key) and key in after.defs
            and _tree_hash(fn) != _tree_hash(after.defs[key])]


def method_kernels(before, after):
    """A change to the cache builder also needs the installed JIT provider."""
    holders = {key.rpartition(".")[0] for key in _edits(before, after)}
    if holders:
        for kernel, _, holder, _, _ in routes(before):
            if holder in holders:
                module, field = before.imports.get(kernel, (before.name, kernel))
                if field:
                    yield module + "." + field


def _persistent_writes(fn):
    """Only the constants in a private compiled pair can change independently."""
    from .restart import _state_writes

    writes = _state_writes(fn)
    if fn.name != "compile":
        return writes
    isolated = {}
    for stmt in fn.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript) and _self(stmt.targets[0].value, "_compiled_cache")
                and isinstance(stmt.value, ast.Tuple) and len(stmt.value.elts) == 2):
            continue
        program, constants = stmt.value.elts
        if (isinstance(program, ast.Name) and
                (isinstance(constants, ast.Name) or isinstance(constants, ast.Tuple)
                 and all(isinstance(item, (ast.Name, ast.Constant)) for item in constants.elts))):
            isolated[ast.dump(stmt)] = (ast.dump(stmt.targets[0]), program.id)
    return [isolated.get(write, write) for write in writes]


def rebuild_methods(old, new, changes):
    """Rebuild every verified launcher sharing an edited compile/dispatch method."""
    from .changes import _header
    from .planner import Rejected
    from .source import _validate_method

    methods = set()
    for module, before in old.items():
        after = new[module]
        for key in _edits(before, after):
            name = module + "." + key
            a, b = before.defs[key], after.defs[key]
            if (not executor_method(after.defs, key) or b.decorator_list or _header(a) != _header(b)
                    or ast.get_docstring(a, clean=False) != ast.get_docstring(b, clean=False)):
                raise Rejected("EXECUTOR_ABI_CHANGED", name)
            _validate_method(b, module, key)
            if _persistent_writes(a) != _persistent_writes(b):
                raise Rejected("PERSISTENT_WRITE", name)
            holder = name.rpartition(".")[0]
            sites = [k for k, route in before.executors.items() if route["holder"] == holder]
            if not sites:
                raise Rejected("EXECUTOR_OWNER_CHANGED", name)
            for launcher in sites:
                route = after.executors.get(launcher)
                if not route or route["holder"] != holder:
                    raise Rejected("EXECUTOR_OWNER_CHANGED", launcher)
                changes.setdefault(route["kernel"], "rebuild")
                route.setdefault("methods", []).append(name)
            methods.add(name)
    return methods


def _launch_slot(method):
    # The executable must be consumed locally as compiled[grid](...). An
    # executor that escapes to a third party needs a separate observation path.
    nodes = list(ast.walk(method))
    for stmt in nodes:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Tuple) and len(stmt.targets[0].elts) == 2
                and isinstance(stmt.targets[0].elts[0], ast.Name) and isinstance(stmt.value, ast.Call)
                and _attr(stmt.value.func, "executor") and len(stmt.value.args) == 1):
            continue
        slot = stmt.value.func.value
        if not (isinstance(slot, ast.Attribute) and _self(slot, slot.attr)):
            continue
        name = stmt.targets[0].elts[0].id
        reads = {n for n in nodes if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)}
        launches = {n.func.value for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)}
        if reads and reads <= launches:
            yield slot.attr


def rebuild_abi(kernel):
    """Return the expected JIT interface for a fresh, directly launched executor.

    ABI constants belong to the holder, not to the edit planner. Its real
    compile(key) must produce a complete program for every existing key.
    """
    args = kernel.args
    if args.vararg or args.kwarg or args.kwonlyargs:
        return None
    parameters = [*args.posonlyargs, *args.args]
    return {"names": [arg.arg for arg in parameters],
            "constants": [arg.arg for arg in parameters if _attr(arg.annotation, "constexpr")]}


def _simple_factory(mod, init, route):
    """Only a direct holder(kernel) store, with no registration or derived state."""
    fn, slot = mod.defs.get(init), route["slot"]
    if not fn:
        return
    uses = [n for n in ast.walk(fn) if _self(n, slot)]
    if len(uses) != 1:
        return
    holder = route["holder"].rpartition(".")[2]
    ctor = mod.defs[holder + ".__init__"]
    if (ctor.decorator_list or len(ctor.args.args) != 2 or ctor.args.posonlyargs
            or ctor.args.kwonlyargs or ctor.args.vararg or ctor.args.kwarg or ctor.args.defaults
            or ctor.args.args[0].arg != "self" or len(ctor.body) != 2
            or not all(isinstance(s, ast.Assign) and len(s.targets) == 1 for s in ctor.body)):
        return
    fields = {s.targets[0].attr: s.value for s in ctor.body if isinstance(s.targets[0], ast.Attribute)
              and _self(s.targets[0], s.targets[0].attr)}
    if (not isinstance(fields.get("kernel"), ast.Name) or fields["kernel"].id != ctor.args.args[1].arg
            or not isinstance(fields.get("_compiled_cache"), ast.Dict) or fields["_compiled_cache"].keys):
        return
    for stmt in fn.body:
        if (isinstance(stmt, ast.Assign) and stmt.targets == uses and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == holder
                and len(stmt.value.args) == 1 and isinstance(stmt.value.args[0], ast.Name)
                and not stmt.value.keywords):
            return stmt.value.args[0].id


def factory_fields(old, new, changes):
    """A known holder change widens to a fresh executor and all of its callers."""
    from .source import _tree_hash
    fields = {}
    for module, mod in new.items():
        base = old[module]
        for name, route in mod.executors.items():
            previous = base.executors.get(name)
            if (not previous or previous == route
                    or {**previous, "holder": route["holder"], "kernel": route["kernel"]} != route):
                continue
            init = name.rpartition(".")[0] + ".__init__"
            local = init.removeprefix(module + ".")
            if (init not in route["metadata"] or not _simple_factory(base, local, previous)
                    or not _simple_factory(mod, local, route)):
                continue
            holder = route["holder"].rpartition(".")[2]
            methods = [holder + "." + m for m in ("__init__", "compile", "executor")]
            if any(m not in base.defs or _tree_hash(base.defs[m]) != _tree_hash(mod.defs[m]) for m in methods):
                continue
            fields.setdefault(init, set()).add(route["slot"])
            changes.setdefault(route["kernel"], "rebuild")
            route["factory"] = {"previous": previous["holder"], "previous_kernel": previous["kernel"],
                                "initializer": local,
                                "before": _tree_hash(base.defs[local]), "source": ast.unparse(mod.defs[local]),
                                "methods": {m: _tree_hash(base.defs[m]) for m in methods}}
    return fields


def routes(mod):
    """Yield proven owner/launcher pairs and the passive names of the same kernel."""
    if not any(key.endswith(".executor") for key in mod.defs):
        return
    classes = {}
    for key, fn in mod.defs.items():
        cls, sep, name = key.partition(".")
        if sep:
            classes.setdefault(cls, {})[name] = fn
    holders = {cls for cls, methods in classes.items() if _holder(methods)}
    if not holders:
        return
    for cls, methods in classes.items():
        factory = methods.get("prepare") or methods.get("__init__")
        if not factory:
            continue
        for stmt in factory.body:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Attribute) and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in holders
                    and stmt.value.args and isinstance(stmt.value.args[0], ast.Name)):
                continue
            kernel = stmt.value.args[0]
            slot = stmt.targets[0].attr
            launchers = [cls + "." + name for name, method in methods.items() if slot in _launch_slot(method)]
            if not launchers:
                continue
            passive = []
            for name, method in methods.items():
                uses = {n for n in ast.walk(method) if isinstance(n, ast.Name) and n.id == kernel.id}
                checks = {n.value for n in ast.walk(method) if _attr(n, "pre_run_hooks")}
                if uses and uses <= checks | {kernel}:
                    passive.append(cls + "." + name)
            yield kernel.id, slot, stmt.value.func.id, launchers, passive

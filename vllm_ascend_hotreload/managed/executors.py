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

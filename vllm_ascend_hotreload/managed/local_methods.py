"""Private method changes whose complete callers and scratch buffers can be checked."""
import ast
from collections import Counter

from .planner import Rejected
from .restart import _state_writes
from .source import _tree_hash


def _buffer(node):
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name) and node.value.value.id == "self"
            and node.value.attr in ("input_buffers", "req_states") and node.attr.endswith(("_np", "_cpu"))):
        return node.value.attr + "." + node.attr


def _destinations(fn):
    """Account for tensor writes and local zero-copy NumPy writes, with no alias chains."""
    # Only direct assignments to a single local at function scope can define a
    # mirror. A name also assigned in a loop or branch is ambiguous.
    stores = Counter(x.id for x in ast.walk(fn) if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Load))
    local = {}
    for stmt in fn.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "numpy" and not stmt.value.args and not stmt.value.keywords):
            key = stmt.targets[0].id
            path = _buffer(stmt.value.func.value)
            if path and path.endswith("_cpu") and stores[key] == 1:
                local[key] = path, ast.dump(stmt)
    direct = Counter(_state_writes(fn))
    writes = {}
    for stmt in ast.walk(fn):
        if (isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.Delete))
                or isinstance(stmt, ast.Assign) and len(stmt.targets) != 1):
            if any(isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load)
                   for n in ast.walk(stmt)):
                return None
        if isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute) and (
                stmt.func.attr.endswith("_") or stmt.func.attr in ("fill", "resize", "put", "sort")):
            return None
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript)):
            continue
        value = stmt.targets[0].value
        path = _buffer(value)
        if path:
            direct[ast.dump(stmt)] -= 1
        elif isinstance(value, ast.Name) and value.id in local:
            # Account only for the single checked .numpy() alias. All other
            # storage escapes must still remain in the counter and refuse.
            path, origin = local[value.id]
            proof = ("alias", tuple(sorted(("self", origin))), ast.dump(stmt))
            if direct[proof] != 1:
                return None
            direct[proof] -= 1
        if not path:
            return None
        tensor = path.removesuffix("_np") + "_cpu" if path.endswith("_np") else path
        if tensor in writes:
            return None
        writes[tensor] = path
    return writes if not any(direct.values()) else None


def _views(before, after, symbol):
    a, b = _destinations(before), _destinations(after)
    if a is None or b is None or a.keys() != b.keys():
        raise Rejected("PERSISTENT_WRITE", symbol)
    return [{"tensor": key, "array": next((s for s in (a[key], b[key]) if s != key), None)}
            for key in sorted(a)]


def _calls(module, key):
    """Find direct class-local calls. Reject methods escaping as attributes."""
    cls, _, method = key.partition(".")
    callers = set()
    recognized = set()
    for name, node in module.defs.items():
        if not name.startswith(cls + ".") or node.decorator_list:
            continue
        for op in ast.walk(node):
            if not (isinstance(op, ast.Call) and isinstance(op.func, ast.Attribute)
                    and isinstance(op.func.value, ast.Name) and op.func.value.id == "self"
                    and op.func.attr == method):
                continue
            if op.keywords or any(isinstance(v, ast.Starred) for v in op.args):
                raise Rejected("METHOD_ABI_CHANGED", key + " needs a positional caller")
            if len(op.args) + 1 != len(module.defs[key].args.args):
                raise Rejected("METHOD_ABI_CHANGED", key + " call does not bind the new parameters")
            callers.add(name)
            recognized.add(op.func)
    if not callers or key in callers or any(
            isinstance(n, ast.Attribute) and n.attr == method and n not in recognized
            or isinstance(n, ast.Constant) and n.value == method for n in ast.walk(module.tree)):
        raise Rejected("METHOD_ABI_CHANGED", "unresolved caller of " + key)
    return callers


def analyze(old, new, key):
    symbol = old.name + "." + key
    f, g = old.defs[key], new.defs[key]
    views = _views(f, g, symbol)
    for fn in (f, g):
        args = fn.args
        if (key.count(".") != 1 or not fn.name.startswith("_") or fn.name.startswith("__")
                or fn.decorator_list or not args.args or args.args[0].arg != "self"
                or args.defaults or args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs):
            raise Rejected("METHOD_ABI_CHANGED", symbol)
    callers = _calls(old, key)
    if callers != _calls(new, key) or any(_tree_hash(old.defs[k]) == _tree_hash(new.defs[k]) for k in callers):
        raise Rejected("METHOD_ABI_CHANGED", "update every direct caller of " + symbol)
    return {"callers": sorted(old.name + "." + k for k in callers), "views": views}

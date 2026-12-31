"""Extract independent scratch allocations, never a runnable constructor."""
import ast
from math import prod

from .planner import Rejected
from .restart import _state_writes
from .source import _tree_hash


def _field(expr):
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
        return expr.attr


def _target(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return _field(stmt.targets[0])
    if isinstance(stmt, ast.AnnAssign):
        return _field(stmt.target)


def _factory(fn, stmt, fields, prior):
    """Only shape, dtype and device metadata may cross from the existing owner."""
    def reject():
        raise Rejected("INITIALIZER_DEPENDENCY", "unresolved scratch allocation for self." + _target(stmt))

    def source(expr):
        name = _field(expr)
        if isinstance(expr, ast.Name):
            # A constructor parameter is usable only through its unchanged
            # direct store on this exact instance. Never replay its producer.
            names = [_target(s) for s in fn.body[:fn.body.index(stmt)] if _target(s)
                     and isinstance(s.value, ast.Name) and s.value.id == expr.id]
            if len(names) == 1 and not any(
                    isinstance(n, ast.Name) and n.id == expr.id and not isinstance(n.ctx, ast.Load)
                    for n in ast.walk(fn)):
                name, = names
        if not name or name.startswith("__") or name in fields:
            reject()
        return name

    def dim(expr):
        if isinstance(expr, ast.Constant) and type(expr.value) is int and expr.value > 0:
            return expr.value
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mult)):
            right = expr.right
            scalar = (right.value if isinstance(right, ast.Constant) and type(right.value) is int
                      and right.value > 0 else source(right))
            return ("+" if isinstance(expr.op, ast.Add) else "*", source(expr.left), scalar)
        if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
                and expr.value.attr == "shape" and isinstance(expr.slice, ast.Constant)
                and type(expr.slice.value) is int):
            return (source(expr.value.value), expr.slice.value)
        return source(expr)

    def metadata(expr, key):
        if key == "device" and isinstance(expr, ast.Constant) and type(expr.value) is str:
            return ("device", expr.value)
        if isinstance(expr, ast.Attribute):
            if key == "dtype" and isinstance(expr.value, ast.Name) and expr.value.id == "torch":
                return ("torch", expr.attr)
            if expr.attr == key and _field(expr.value):
                return ("tensor", source(expr.value))
        return ("field", source(expr))

    call = stmt.value
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
            or not isinstance(call.func.value, ast.Name) or call.func.value.id != "torch"
            or call.func.attr not in {"empty", "zeros", "empty_like", "zeros_like"}
            or any(k.arg not in {"device", "dtype"} for k in call.keywords) or not call.args):
        reject()
    spec = {"factory": call.func.attr, **{k.arg: metadata(k.value, k.arg) for k in call.keywords}}
    if call.func.attr.endswith("_like"):
        if len(call.args) != 1:
            reject()
        sibling = prior.get(_field(call.args[0]))
        if sibling:
            # A second dense buffer may use the first as a metadata template.
            # Expand its shape without reading or aliasing either live tensor.
            spec = {**sibling, **spec}
            if "like" not in spec:
                spec["factory"] = call.func.attr.removesuffix("_like")
        else:
            spec["like"] = source(call.args[0])
    else:
        shape = call.args
        if len(shape) == 1 and isinstance(shape[0], (ast.Tuple, ast.List)):
            shape = shape[0].elts
        if not 1 <= len(shape) <= 8 or "device" not in spec:
            reject()
        spec["shape"] = [dim(x) for x in shape]
    return spec


def _initializer(mod, key, fields, factories):
    fn = mod.defs[key]
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    if (fields and mod.imports.get("torch") != ("torch", None) or not isinstance(fn, ast.FunctionDef)
            or fn.decorator_list or not args or args[0].arg != "self"
            or any(a.arg == "torch" for a in args)
            or any(isinstance(n, ast.Name) and n.id in {"torch", "self"} and not isinstance(n.ctx, ast.Load)
                   or isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) in {"torch", "self"}
                   for n in ast.walk(fn))):
        raise Rejected("INITIALIZER_DEPENDENCY", key)
    allocations, rest, seen = {}, [], set()
    for stmt in fn.body:
        name = _target(stmt)
        if name in factories:
            if name in seen or any(_field(n) in fields for n in ast.walk(stmt)):
                raise Rejected("INITIALIZER_DEPENDENCY", "ambiguous scratch dependency in " + key)
            seen.add(name)
        elif name not in fields:
            rest.append(ast.dump(stmt))
            if any(_field(n) in fields or isinstance(n, ast.Constant) and type(n.value) is str
                   and n.value in fields for n in ast.walk(stmt)):
                raise Rejected("INITIALIZER_DEPENDENCY", "scratch also used during initialization")
        elif name in allocations or name.startswith("__"):
            raise Rejected("INITIALIZER_DEPENDENCY", "ambiguous assignment in " + key)
        else:
            allocations[name] = _factory(fn, stmt, fields, allocations)
    if seen != factories:
        raise Rejected("INITIALIZER_DEPENDENCY", "missing executor fields in " + key)
    return allocations, rest


def _base(node):
    while isinstance(node, ast.Subscript):
        node = node.value
    return _field(node)


def _scratch_write(node, fields):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _base(node.func.value) in fields:
        if node.func.attr in {"copy_", "zero_", "fill_", "add_", "mul_"}:
            return True
        if node.func.attr.endswith("_"):
            raise Rejected("PERSISTENT_WRITE", "unsafe scratch operation " + node.func.attr)
    return (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript) and _base(node.targets[0]) in fields)


def scratch_aliases(fn, fields):
    # A local slice can be mutated only when a single direct assignment
    # dominates the call in the same block. Reassignment, other origins,
    # aliased parameters and indirect writes retain the persistent veto.
    aliases = {}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name = node.targets[0]
        if (not isinstance(name, ast.Name) or not isinstance(node.value, ast.Subscript)
                or _base(node.value) not in fields):
            continue
        if sum(isinstance(t, ast.Name) and t.id == name.id and not isinstance(t.ctx, ast.Load)
               for t in ast.walk(fn)) != 1:
            continue
        for parent in ast.walk(fn):
            block = getattr(parent, "body", None)
            if not isinstance(block, list) or node not in block:
                continue
            for stmt in block[block.index(node)+1:]:
                call = stmt.value if isinstance(stmt, ast.Expr) else None
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name) and call.func.value.id == name.id
                        and call.func.attr in {"copy_", "zero_", "fill_", "add_", "mul_"}
                        and not call.keywords):
                    aliases[call] = ("alias", tuple(sorted(("self", ast.dump(node)))), ast.dump(call))
    return aliases


def writes(fn, fields):
    """Preserve the ordinary persistent-state check for every non-scratch write."""
    writes = _state_writes(fn)
    if not fields or not writes:
        return writes
    allowed = {ast.dump(n) for n in ast.walk(fn) if _scratch_write(n, fields)}
    # The alias guard also records copy_(self.other_scratch) as a
    # potential write to its first argument. Both operands must be private.
    copies = {ast.dump(n) for n in ast.walk(fn) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "copy_"
              and len(n.args) == 1 and not n.keywords and _base(n.args[0]) in fields
              and _base(n.func.value) in fields}
    aliases = set(scratch_aliases(fn, fields).values())
    return [w for w in writes if w not in allowed and w not in aliases and not (
        isinstance(w, tuple) and w[:2] == ("alias", ("self",)) and w[2] in copies)]


def _overwritten(fn, field):
    """An existing tensor read before its first overwrite may be live request state."""
    for stmt in fn.body:
        reads = [n for n in ast.walk(stmt) if _field(n) == field]
        if not reads:
            continue
        if len(reads) != 1:
            return False
        target, = reads
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            return (isinstance(call.func, ast.Attribute) and call.func.value is target
                    and call.func.attr in {"copy_", "zero_", "fill_"}
                    or isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "torch" and any(k.arg == "out" and k.value is target for k in call.keywords))
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            dest = stmt.targets[0]
            return (isinstance(dest, ast.Subscript) and dest.value is target
                    and isinstance(dest.slice, ast.Slice) and not any(ast.iter_child_nodes(dest.slice)))
        return False
    return False


def _users(mod, cls, field, *, existing=False):
    users = set()
    for key, fn in mod.defs.items():
        if not key.startswith(cls + ".") or key.endswith(".__init__"):
            continue
        for node in ast.walk(fn):
            if _field(node) == field:
                if not isinstance(node.ctx, ast.Load):
                    raise Rejected("PERSISTENT_WRITE", key + " replaces a scratch binding")
                users.add(key)
            if (isinstance(node, ast.Return) and _base(node.value) == field
                    or isinstance(node, ast.Constant) and node.value == field):
                raise Rejected("INITIALIZER_DEPENDENCY", key + " may export a scratch binding")
        if existing and key in users and not _overwritten(fn, field):
            raise Rejected("PERSISTENT_WRITE", key + " reads existing state before overwriting it")
    return users


def _changed_writers(a, b, cls, init):
    """A writer-only edit also needs fresh storage during verification."""
    candidates = {_target(s) for s in init.body if _target(s) and isinstance(s.value, ast.Call)
                  and isinstance(s.value.func, ast.Attribute) and isinstance(s.value.func.value, ast.Name)
                  and s.value.func.value.id == "torch"
                  and s.value.func.attr in {"empty", "zeros", "empty_like", "zeros_like"}}
    changed = set()
    if not candidates:
        return changed

    def mutations(fn):
        rows = {}
        for n in ast.walk(fn):
            if _scratch_write(n, candidates):
                dest = n.func.value if isinstance(n, ast.Call) else n.targets[0]
                rows.setdefault(_base(dest), []).append(ast.dump(n))
        return rows

    for method in a.defs.keys() & b.defs.keys():
        if not method.startswith(cls + ".") or method.endswith(".__init__"):
            continue
        first, last = a.defs[method], b.defs[method]
        if _tree_hash(first) == _tree_hash(last):
            continue
        x, y = mutations(first), mutations(last)
        changed.update(f for f in x.keys() | y.keys() if x.get(f) != y.get(f))
    return changed


def analyze(old, new, allowed=None):
    """All non-allocation statements, signatures and startup dependencies stay pinned."""
    from .changes import _header
    state, readers = {}, {}
    for module, a in old.items():
        b = new[module]
        for key in a.defs.keys() & b.defs.keys():
            if not key.endswith(".__init__"):
                continue
            first, last = a.defs[key], b.defs[key]
            cls = key.rpartition(".")[0]
            isolated = _changed_writers(a, b, cls, first)
            if not isolated and _tree_hash(first) == _tree_hash(last):
                continue
            assignments = [{_target(s): ast.dump(s) for s in fn.body if _target(s)} for fn in (first, last)]
            x, y = assignments
            fields = isolated | {f for f in x.keys() | y.keys() if x.get(f) != y.get(f)}
            if not fields or _header(first) != _header(last):
                raise Rejected("INITIALIZER_DEPENDENCY", key)
            factories = (allowed or {}).get(module + "." + key, set())
            fields -= factories
            before, original = _initializer(a, key, fields, factories)
            after, updated = _initializer(b, key, fields, factories)
            if original != updated:
                raise Rejected("INITIALIZER_DEPENDENCY", key)
            for field in sorted(fields):
                prior = _users(a, cls, field, existing=True)
                next_ = _users(b, cls, field, existing=field in before)
                users = prior | next_
                if (bool(prior) != (field in before) or bool(next_) != (field in after)
                        or not users <= a.defs.keys() & b.defs.keys()):
                    raise Rejected("WORKSPACE_CONSUMER_UNVERIFIED", cls + "." + field)
                for name in users:
                    readers.setdefault(module + "." + name, set()).add(field)
                state[module + "." + cls + "." + field] = {
                    "init": _tree_hash(first), "before": before.get(field), "after": after.get(field),
                    "callers": [module + "." + name for name in sorted(users)],
                    "operation": "delete" if field not in after else "add" if field not in before else "modify",
                }
    return state, readers


def bind(state, members):
    """Every signed method that reads a field must cover exactly the same Worker instances."""
    definitions = {m["module"] + "." + m["qualname"]: m for m in members}
    for symbol, row in state.items():
        paths = None
        for caller in row["callers"]:
            member = definitions.get(caller)
            if not member or member["role"] != "worker":
                raise Rejected("WORKSPACE_OWNER_UNVERIFIED", symbol)
            owners = {path.rpartition(".")[0] for path in member["receivers"]}
            if not owners or paths is not None and paths != owners:
                raise Rejected("WORKSPACE_OWNER_UNVERIFIED", symbol)
            paths = owners
        row["owners"] = sorted(paths)


def verified(state, evidence):
    """Compare each worker's installed scratch to the signed owner inventory."""
    expected = [(name, path, spec["operation"]) for name, spec in sorted(state.items())
                for path in spec["owners"]]
    if (type(evidence) is not list or len(evidence) != len(expected)
            or any(type(row) is not dict for row in evidence)):
        return False
    for row, identity in zip(evidence, expected):
        if tuple(row.get(key) for key in ("symbol", "owner", "operation")) != identity:
            return False
        _, _, op = identity
        old, fresh = row.get("previous_bytes"), row.get("candidate_bytes")
        shape, device, dtype = row.get("shape"), row.get("device"), row.get("dtype")
        itemsize = row.get("itemsize")
        if (op not in {"add", "modify", "delete"}
                or type(old) is not int or type(fresh) is not int or min(old, fresh) < 0
                or (old == 0) != (op == "add") or (fresh == 0) != (op == "delete")
                or type(shape) is not list or not 1 <= len(shape) <= 8
                or any(type(n) is not int or n <= 0 for n in shape)
                or type(dtype) is not str or not dtype.startswith("torch.")
                or type(itemsize) is not int or itemsize <= 0
                or type(device) is not str or device != "cpu"
                and not (device.startswith("npu:") and device[4:].isdigit())):
            return False
        if prod(shape) * itemsize != (fresh or old):
            return False
    return True


def retired(state, evidence, receipt):
    """Validate detached tensor ownership without claiming allocator or HBM release."""
    if not verified(state, evidence) or type(receipt) is not dict or receipt.get("measurement") != "tensor_weakrefs":
        return False
    sizes = [row["candidate_bytes"] for row in evidence if row["candidate_bytes"]]
    left, retained = receipt.get("retained_tensors"), receipt.get("retained_tensor_bytes")
    return (type(receipt.get("bindings")) is int and receipt["bindings"] == len(evidence)
            and type(receipt.get("candidate_bytes")) is int and receipt["candidate_bytes"] == sum(sizes)
            and type(left) is int and 0 <= left <= len(sizes)
            and type(retained) is int and sum(sorted(sizes)[:left]) <= retained <= sum(sorted(sizes, reverse=True)[:left]))

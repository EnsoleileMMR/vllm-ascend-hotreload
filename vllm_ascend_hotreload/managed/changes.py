"""One revision for changes to launchers, helpers, imports and JIT definitions.

The structural comparison never executes the worktree. Only existing Python
entry points become live receivers. Everything they need is signed together.
"""

import ast
from dataclasses import dataclass, field
from functools import cache, cached_property
from importlib.util import resolve_name
import math

from .planner import Rejected
from .restart import (NeedsRebuild, _GRAPH, _STARTUP, _STEP, _methods,
                      _startup_edges, _state_writes, call_paths)
from .source import _definition_edit, _tree_hash, _validate_method, conditional_jit, dispatch_declarations, joint_jit


@dataclass
class Module:
    name: str
    tree: ast.Module
    defs: dict
    imports: dict
    skeleton: list
    future: bool
    constants: dict
    warmup: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    executors: dict = field(default_factory=dict)
    stores: list = field(default_factory=list)
    properties: dict = field(default_factory=dict)

    @cached_property
    def startup_edges(self):
        return _startup_edges(self.tree)


def _warmup_classes(tree):
    """Locate the kernel input of simple launch wrappers without running them."""
    result = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        methods = {s.name: s for s in cls.body if isinstance(s, ast.FunctionDef)}
        launch = methods.get("__call__")
        if launch is None:
            continue
        if not (any(isinstance(d, ast.Name) and d.id == "kernel_launcher" for d in launch.decorator_list)
                or any(isinstance(s, ast.Subscript) and ast.unparse(s.value) == "self.kernel"
                       or isinstance(s, ast.Call) and ast.unparse(s.func) == "self.launch"
                       for s in ast.walk(launch))):
            continue
        slots = [s.value for s in cls.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                 and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "kernel"
                 and isinstance(s.value, ast.Name)]
        init = methods.get("__init__")
        if len(slots) == 1 and init is None:
            result[cls.name] = slots[0]
        elif not slots and init is not None and len(init.args.args) >= 2:
            # Some warmup owners receive a JITFunction as the first argument.
            # Only accept a plain store. A constructor computing derived state
            # from the kernel must still go through initialization analysis.
            arg = init.args.args[1].arg
            uses = [node for node in ast.walk(init) if isinstance(node, ast.Name) and node.id == arg]
            if (len(uses) == 1 and any(isinstance(s, ast.Assign) and len(s.targets) == 1
                                       and ast.unparse(s.targets[0]) == "self.kernel" and s.value is uses[0]
                                       for s in init.body)
                    and not any(isinstance(s, ast.Attribute) and s.attr == "kernel"
                                and isinstance(s.ctx, ast.Load) for s in ast.walk(init))):
                result[cls.name] = None
    return result


def _constructors(tree):
    for stmt in tree.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        values = stmt.value.elts if isinstance(stmt.value, (ast.List, ast.Tuple)) else [stmt.value]
        for call in values:
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                yield stmt.targets[0].id if call is stmt.value else None, call


def warmup_sources(mod, kernels):
    """Read a constructor's source only if it stores an affected kernel."""
    for _, call in _constructors(mod.tree):
        if call.func.id not in mod.imports or not call.args or not isinstance(call.args[0], ast.Name):
            continue
        name = call.args[0].id
        parent, field = mod.imports.get(name, (mod.name, name))
        if field and parent + "." + field in kernels:
            yield mod.imports[call.func.id][0]


def _warmup_owners(tree, classes):
    """Distinguish stored references from calls, including fixed warmup tuples."""
    owners, saved = {}, set()
    for name, call in _constructors(tree):
        if call.func.id not in classes:
            continue
        slot = classes[call.func.id]
        if slot is None:
            if not call.args or not isinstance(call.args[0], ast.Name):
                continue
            slot = call.args[0]
        elif call.args or call.keywords:
            continue
        saved.add(slot)
        if name:
            owners[name] = slot.id
    return owners, saved


def _warmup_moves(old, new, target, path):
    """Separate a changed JIT binding from arbitrary class initialization.

    Use the existing warmup declarations as the only anchors. A removed
    definition and an added one are paired by the same persistent field,
    never by source order, spelling similarity or matching argument count.
    The rest of the class and the construction site must be unchanged.
    """
    def declaration(node):
        return ast.dump(ast.Assign(targets=[ast.Name(id="kernel", ctx=ast.Store())], value=node))

    previous, current = _warmup_classes(old.tree), _warmup_classes(new.tree)
    moves, normalized = {}, []
    for member in target:
        if type(member) is tuple and len(member) == 3:
            name, bases, fields = member
            a, b = previous.get(name), current.get(name)
            if (a and b and a.id != b.id and a.id not in new.defs and b.id not in old.defs
                    and joint_jit(old.defs.get(a.id)) and joint_jit(new.defs.get(b.id))):
                before, after = declaration(a), declaration(b)
                if fields.count(after) == 1:
                    member = (name, bases, tuple(before if f == after else f for f in fields))
                    moves[name] = [a.id, b.id]
        normalized.append(member)
    pairs = {tuple(pair) for pair in moves.values()}
    if (not moves or old.skeleton != normalized or len({x for x, _ in pairs}) != len(pairs)
            or len({y for _, y in pairs}) != len(pairs)):
        raise Rejected("STRUCTURAL_CHANGE", "module or class initialization changed in " + path)
    return moves


def _launch_inputs(call, assignments):
    """Compare launch inputs, ignoring whether an unchanged call moved under a guard."""
    seen, todo = set(), [call]
    for node in todo:
        for ref in ast.walk(node):
            if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load) and ref.id not in seen:
                seen.add(ref.id)
                todo.extend(assignments.get(ref.id, ()))
    return tuple(map(_tree_hash, todo))


def _launch_specializations(tree, methods, changed):
    """A launcher-only edit can add programs to the baseline JIT cache.

    Include the kernels called directly in a changed function, including
    vLLM's stored warmup objects. The joint linker still checks identity,
    discovers other consumers and requires live launch evidence.
    """
    kernels = {key for key, fn in methods.items() if "." not in key and joint_jit(fn)}
    if not kernels:
        return {}
    slots = {}
    if any(key.endswith(".__call__") for key in changed):
        classes = _warmup_classes(tree)
        for name, call in _constructors(tree):
            slot = classes.get(call.func.id)
            if name and not call.args and not call.keywords and slot is not None:
                slots[call.func.id + ".__call__"] = slot.id
    result = {}
    for key in (changed & methods.keys()) - kernels:
        nodes = list(ast.walk(methods[key]))
        assignments = {}
        for stmt in nodes:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    for ref in ast.walk(target):
                        if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Store):
                            assignments.setdefault(ref.id, []).append(stmt)
        for node in nodes:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
                continue
            target = node.func.value
            if isinstance(target, ast.Name):
                name = target.id
            elif key in slots and ast.unparse(target) == "self.kernel":
                name = slots[key]
            else:
                continue
            if name in kernels:
                result.setdefault((key, name), set()).add(_launch_inputs(node, assignments))
    return result


def changed_launches(before, old, after, new, changed):
    previous = _launch_specializations(before, old, changed)
    if not previous:
        return set()
    current = _launch_specializations(after, new, changed)
    return {pair for pair in previous.keys() & current.keys() if current[pair] - previous[pair]}


def _retiled_kernels(old, new):
    if not any(joint_jit(fn) for fn in old.defs.values()):
        return set()
    changed = {key for key in old.defs.keys() & new.defs.keys()
               if _tree_hash(old.defs[key]) != _tree_hash(new.defs[key])}
    launches = changed_launches(old.tree, old.defs, new.tree, new.defs, changed)
    return {old.name + "." + name for _, name in launches}


def _tile(expr):
    """Read bounded positive tile literals such as 15 * 1024 without executing source."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int and 0 < expr.value < 2**31:
        return expr.value
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        a, b = _tile(expr.left), _tile(expr.right)
        if a and b and a * b < 2**31:
            return a * b
    return None


def _scalar(expr):
    tile = _tile(expr)
    if tile is not None:
        return tile
    if not isinstance(expr, (ast.Constant, ast.UnaryOp)):
        return None
    try:
        value = ast.literal_eval(expr)
    except (ValueError, TypeError):
        return None
    if (type(value) is bool or type(value) is int and abs(value) < 2**63
            or type(value) is float and math.isfinite(value)):
        return value


def _guard_operands(test):
    """Direct Python comparison operands only, never a grid or kernel argument."""
    if isinstance(test, ast.BoolOp):
        for item in test.values:
            yield from _guard_operands(item)
    elif isinstance(test, ast.Compare):
        yield test.left
        yield from test.comparators


def _constant_uses(module, key, *, thresholds=None):
    """Separate ordinary LOAD_GLOBAL reads from specialization/launch parameters."""
    reads = set()
    writes = 0
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Name) and node.id == key:
            if isinstance(node.ctx, ast.Load):
                reads.add(node)
            else:
                writes += 1
        if isinstance(node, ast.arg) and node.arg == key:
            raise Rejected("CONSTANT_DEPENDENCY", "shadowed runtime constant " + key)
    if writes != 1 or not reads:
        raise Rejected("CONSTANT_DEPENDENCY", "ambiguous or unused runtime constant " + key)
    for fn in module.defs.values():
        body = {node for stmt in fn.body for node in ast.walk(stmt)}
        if not reads.intersection(body):
            continue
        if joint_jit(fn) or any(isinstance(n, ast.Call) and (
                isinstance(n.func, ast.Subscript) or isinstance(n.func, ast.Attribute) and
                (n.func.attr == "run" or isinstance(n.func.value, ast.Name) and n.func.value.id == "triton"))
                for n in body):
            if type(module.constants[key]) is not int or not 0 < module.constants[key] < 2**31:
                raise Rejected("CONSTANT_DEPENDENCY", "invalid specialization " + key)
            # A launcher may select between kernels without passing this
            # scalar to either of them. The module slot is the live resource.
            if not joint_jit(fn) and reads.intersection(body) <= {
                    op for stmt in body if isinstance(stmt, (ast.If, ast.IfExp))
                    for op in _guard_operands(stmt.test)}:
                if thresholds is not None:
                    thresholds.add(module.constants[key])
                reads.difference_update(body)
                continue
            return _tile_arguments(module, key)
        reads.difference_update(body)
    if reads:
        raise Rejected("CONSTANT_DEPENDENCY", "runtime constant also used during initialization: " + key)
    return set()


def _compatible_tile_uses(old, new, key, uses, thresholds=None):
    previous = _constant_uses(old, key, thresholds=thresholds)
    if previous == uses:
        return True
    # A fusion or split can replace a whole set of local kernels. Keep
    # surviving bindings exact and require the same tile keyword throughout
    # the replaced group. Each new launch still needs its own runtime proof.
    retired, added = previous - uses, uses - previous
    if not retired or not added or len({(arg, bound) for _, arg, bound in retired | added}) != 1:
        return False

    def absent(module, name):
        return name not in module.defs and name not in module.imports and name not in module.constants

    return (all(absent(new, name) for name, _, _ in retired)
            and all(absent(old, name) for name, _, _ in added))


def _bounded_tile(expr, uses):
    """Recognize a cap on a rounded dimension without evaluating the launcher."""
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "min"
            and len(expr.args) == 2 and not expr.keywords):
        return
    cap, rounded = expr.args if expr.args[0] in uses else reversed(expr.args)
    if not (cap in uses and isinstance(rounded, ast.Call) and len(rounded.args) == 1 and not rounded.keywords
            and isinstance(rounded.func, ast.Attribute) and rounded.func.attr == "next_power_of_2"
            and isinstance(rounded.func.value, ast.Name) and rounded.func.value.id == "triton"):
        return
    dimension, floor = rounded.args[0], 1
    if (isinstance(dimension, ast.Call) and isinstance(dimension.func, ast.Name) and dimension.func.id == "max"
            and len(dimension.args) == 2 and not dimension.keywords):
        dimension, floor = dimension.args[0], _tile(dimension.args[1])
    if isinstance(dimension, ast.Name) and floor:
        return cap, dimension.id, floor


def _launch_args(call, fn):
    """Match explicit launch arguments against the signed JIT function."""
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return {}
    names = fn.args.posonlyargs + fn.args.args
    if len(names) < len(call.args):
        return {}
    bound = {a.arg: node for a, node in zip(names, call.args)}
    for kw in call.keywords:
        if kw.arg in bound:
            return {}
        bound[kw.arg] = kw.value
    return bound


def tile_sample(declaration, size):
    """Derive the expected launch from the actual dimension argument."""
    if type(size) is not int or not 0 < size < 2**63:
        return None
    rounded = 1 << (max(size, declaration["floor"]) - 1).bit_length()
    cap, prior = declaration["cap"], declaration["previous"]
    value = min(cap, rounded)
    changed = None if prior == cap else value != min(prior or rounded, rounded)
    return {"size": size, "value": value, "changed": changed}


def verified_parameters(expected, observed):
    """Recompute each bounded tile from the widest validated launch in the receipt."""
    if type(observed) is not dict or expected.keys() != observed.keys():
        return False
    for kernel, args in expected.items():
        row = observed[kernel]
        if type(row) is not dict or args.keys() != row.keys():
            return False
        for key, declaration in args.items():
            actual = row[key]
            if type(declaration) is int:
                if type(actual) is not int or actual != declaration:
                    return False
            elif (type(actual) is not dict or type(actual.get("value")) is not int
                  or (actual.get("changed") is not None and type(actual["changed"]) is not bool)
                  or tile_sample(declaration, actual.get("size")) != actual):
                return False
    return True


def _tile_arguments(module, key):
    """Follow a module tile through direct launches and single-assignment locals."""
    uses = {n for n in ast.walk(module.tree) if isinstance(n, ast.Name)
            and n.id == key and isinstance(n.ctx, ast.Load)}
    args = set()
    triton = module.imports.get("triton") in {("triton", None), ("vllm.triton_utils", "triton")}
    for fn in module.defs.values():
        body = {n for stmt in fn.body for n in ast.walk(stmt)}
        if not uses.intersection(body) or joint_jit(fn):
            continue
        flat = not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
                       for n in body)
        names = {key: (None, None, None)}
        if flat:
            # Wrappers can guard an empty batch before assigning a tile.
            # Require one writer across the entire function, including all
            # branches, and verify every read at the same launch boundary.
            for stmt in body:
                if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)):
                    continue
                binding = ((stmt.value, None, None) if stmt.value in uses else
                           _bounded_tile(stmt.value, uses) if triton else None)
                if not binding:
                    continue
                target = stmt.targets[0]
                if any(isinstance(n, (ast.Global, ast.Nonlocal)) and target.id in n.names for n in body):
                    continue
                if any(isinstance(n, ast.Name) and n.id == target.id and n is not target
                       and not isinstance(n.ctx, ast.Load) for n in body):
                    continue
                if any(isinstance(n, ast.arg) and n.arg == target.id for n in ast.walk(fn.args)):
                    continue
                names[target.id] = binding
        for name, (alias, dimension, floor) in names.items():
            reads = {n for n in body if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)}
            direct, grid = set(), set()
            for call in (n for n in body if isinstance(n, ast.Call)):
                func = call.func
                if (flat and triton and isinstance(func, ast.Attribute) and func.attr == "cdiv"
                        and isinstance(func.value, ast.Name) and func.value.id == "triton"
                        and len(call.args) == 2 and not call.keywords and call.args[1] in reads):
                    grid.add(call.args[1])
                if (isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name)
                        and func.value.id in module.defs and joint_jit(module.defs[func.value.id])):
                    actual = _launch_args(call, module.defs[func.value.id])
                    bound = ()
                    if dimension:
                        operands = [arg for arg, node in actual.items()
                                    if isinstance(node, ast.Name) and node.id == dimension]
                        if len(operands) != 1:
                            continue
                        bound = (operands[0], floor)
                    for arg, value in actual.items():
                        if value in reads:
                            args.add((func.value.id, arg, bound))
                            direct.add(value)
            if direct and reads == direct | grid:
                uses.difference_update(reads if alias is None else {alias})
    if uses or not args:
        raise Rejected("CONSTANT_DEPENDENCY", f"unverified use of {module.name}.{key}")
    return args


def _property_pairs(cls):
    """Recognize only an adjacent, ordinary getter and setter on the same name."""
    def plain(fn, count):
        if not isinstance(fn, ast.FunctionDef) or len(fn.decorator_list) != 1:
            return False
        args = fn.args
        return (len(args.args) == count and args.args[0].arg == "self"
                and not (args.posonlyargs or args.defaults or args.kwonlyargs or args.vararg or args.kwarg))

    for getter, setter in zip(cls.body, cls.body[1:]):
        if (not plain(getter, 1) or not plain(setter, 2) or getter.name != setter.name
                or any(isinstance(n, ast.Name) and n.id == getter.name and not isinstance(n.ctx, ast.Load)
                       for stmt in cls.body if not isinstance(stmt, ast.FunctionDef) for n in ast.walk(stmt))):
            continue
        first, second = getter.decorator_list[0], setter.decorator_list[0]
        if (isinstance(first, ast.Name) and first.id == "property"
                and isinstance(second, ast.Attribute) and second.attr == "setter"
                and isinstance(second.value, ast.Name) and second.value.id == getter.name):
            yield cls.name + "." + getter.name, (getter, setter)


def _parse(row, source):
    name = row.path.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
    package = name if row.path.endswith("/__init__.py") else name.rpartition(".")[0]
    tree = ast.parse(source)
    defs = _methods(tree)
    imports, skeleton, constants, properties = {}, [], {}, {}
    future = False
    count = 0
    for node in tree.body:
        if (row.operation == "modify" and isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper()
                and (value := _scalar(node.value)) is not None):
            key = node.targets[0].id
            if key in constants:
                raise Rejected("AMBIGUOUS_SOURCE", "duplicate module constant " + key)
            constants[key] = value
            skeleton.append(("scalar", key))
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count += 1
            continue
        if conditional_jit(node):
            count += len(node.body)
            skeleton.append(("conditional_jit", node.test.id, tuple(fn.name for fn in node.body)))
            continue
        if isinstance(node, ast.ClassDef):
            pairs = dict(_property_pairs(node)) if row.operation == "modify" else {}
            protected = {fn for pair in pairs.values() for fn in pair}
            # Both bodies stay in the immutable class skeleton. _methods has
            # just the last accessor, so explicitly retain both reference sets.
            members = [child for child in node.body if child in protected
                       or not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))]
            count += len(node.body) - len(members) + len(pairs)
            properties.update(pairs)
            skeleton.append((node.name, tuple(map(ast.dump, node.bases + node.keywords + node.decorator_list)),
                             tuple(map(ast.dump, members))))
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if [a.name for a in node.names] == ["annotations"]:
                future = True
                continue
        elif isinstance(node, (ast.ImportFrom, ast.Import)) and all(
                a.name != "*" and (not isinstance(node, ast.Import) or a.asname or "." not in a.name)
                for a in node.names):
            parent = None
            if isinstance(node, ast.ImportFrom):
                parent = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                key = item.asname or item.name
                value = (parent, item.name) if parent else (item.name, None)
                if key in imports and imports[key] != value:
                    raise Rejected("AMBIGUOUS_IMPORT", name + "." + key)
                imports[key] = value
            continue
        if (row.operation == "add" and node is tree.body[0] and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant) and type(node.value.value) is str):
            continue
        skeleton.append(ast.dump(node))
    if (count != len(defs) or imports.keys() & defs.keys() or constants.keys() & (imports.keys() | defs.keys())
            or properties and any((isinstance(n, ast.Name) and n.id == "property" and not isinstance(n.ctx, ast.Load))
                                  or isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "property"
                                  or isinstance(n, ast.alias) and (n.asname or n.name) == "property"
                                  for n in ast.walk(tree))):
        raise Rejected("AMBIGUOUS_SOURCE", "ambiguous module binding in " + name)
    return Module(name, tree, defs, imports, skeleton, future, constants, properties=properties)


def _kind(fn):
    if joint_jit(fn):
        return "triton"
    return "python"


def _branch_refs(expr, target, universe):
    if isinstance(expr, ast.IfExp):
        yield from _branch_refs(expr.body, target, universe)
        yield from _branch_refs(expr.orelse, target, universe)
    else:
        ref = target(expr)
        if ref in universe:
            yield ref


def _names(module, key, statements, universe, *, saved=()):
    """Resolve direct globals, imported helpers, self methods and launch syntax."""
    refs, launches = set(), set()
    statements = list(statements)
    local = {a.asname or a.name: node.module + "." + a.name
             for stmt in statements for node in ast.walk(stmt)
             if isinstance(node, ast.ImportFrom) and node.module and not node.level for a in node.names}

    def target(expr):
        if isinstance(expr, ast.Name):
            return local.get(expr.id, module.name + "." + module.aliases.get(expr.id, expr.id))
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            obj = expr.value.id
            if obj in ("self", "cls") and "." in key:
                return module.name + "." + key.split(".")[0] + "." + expr.attr
            parent, field = module.imports.get(obj, (None, None))
            if parent:
                return ".".join(x for x in (parent, field, expr.attr) if x)

    parts = [child for stmt in statements for child in ast.walk(stmt)]
    selected = {}
    for part in parts:
        if isinstance(part, ast.Assign) and len(part.targets) == 1 and isinstance(part.targets[0], ast.Name):
            selected.setdefault(part.targets[0].id, set()).update(_branch_refs(part.value, target, universe))
    for part in parts:
        if part in saved:
            continue
        if isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, ast.Load):
            ref = target(part)
            if ref in universe:
                refs.add(ref)
        if isinstance(part, ast.Call):
            f = part.func
            if isinstance(f, ast.Subscript) or isinstance(f, ast.Attribute) and f.attr == "run":
                launches.update(_branch_refs(f.value, target, universe))
                if isinstance(f.value, ast.Name):
                    launches.update(selected.get(f.value.id, ()))
            elif isinstance(f, ast.Name) and f.id in module.warmup:
                ref = module.name + "." + module.warmup[f.id]
                if ref in universe:
                    refs.add(ref)
                    launches.add(ref)
            elif (isinstance(f, ast.Name) and f.id in ("launch", "_launch_kernel")
                  and len(part.args) >= 2 and key):
                # A device launch passed through an injected (kernel, grid, ...)
                # dispatcher still needs positive evidence from the inner run().
                launches.update(_branch_refs(part.args[0], target, universe))
                if isinstance(part.args[0], ast.Name):
                    launches.update(selected.get(part.args[0].id, ()))
    return refs, launches


def _passive_kernels(mod, modules, eager):
    """Separate stored references from work performed once at module import.

    A literal registry or framework module attribute only stores an identity.
    The normal binding walk handles it. A read during startup, computed
    registration, or downstream use still needs independent launch evidence.
    """
    def kernel(node):
        if not isinstance(node, ast.Name):
            return False
        parent, field = mod.imports.get(node.id, (mod.name, node.id))
        origin = modules.get(parent)
        return origin is not None and field in origin.defs and joint_jit(origin.defs[field])

    reads, attrs = set(), set()
    for expr in eager:
        for node in ast.walk(expr):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                reads.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                attrs.add(node.attr)

    def assignments(body):
        for stmt in body:
            if isinstance(stmt, ast.If):
                yield from assignments(stmt.body)
                yield from assignments(stmt.orelse)
            elif isinstance(stmt, ast.AnnAssign):
                yield stmt.target, stmt.value
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                yield stmt.targets[0], stmt.value

    for target, value in assignments(mod.tree.body):
        if isinstance(target, ast.Name) and target.id not in reads and isinstance(value, ast.Dict):
            # A version-dependent key elsewhere in TRITON_KERNEL_OVERRIDES
            # does not turn this entry into a call. Keep all key expressions,
            # computed values and subsequent startup reads in the guard.
            for key, item in zip(value.keys, value.values):
                if isinstance(key, ast.Constant) and type(key.value) is str and kernel(item):
                    yield item
        elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
              and target.attr not in attrs and isinstance(value, ast.Name)
              and (kernel(value) or value.id in mod.defs and not mod.defs[value.id].decorator_list)):
            alias = target.value.id
            parent, field = mod.imports.get(alias, ("", None))
            if parent.partition(".")[0] in ("vllm", "vllm_ascend"):
                # A framework import can also denote a class or an instance.
                # Only a live plain module can prove this is passive storage.
                mod.stores.append([mod.name, alias, parent + "." + field if field else parent,
                                   target.attr, value.id])
                yield value


def _edges(modules, universe):
    from .executors import routes
    refs, launches, early, registered = {}, set(), set(), {}
    owners = {name: _warmup_classes(mod.tree) for name, mod in modules.items()}
    for mod in modules.values():
        classes = dict(owners[mod.name])
        for alias, (parent, member) in mod.imports.items():
            if member in owners.get(parent, {}) and owners[parent][member] is None:
                classes[alias] = None
        mod.warmup, saved_kernels = _warmup_owners(mod.tree, classes)
        # A plain module-level alias retains the same Python function identity.
        # A later alias(...) executed at startup still counts as a real call.
        aliases = {s.targets[0].id: s.value for s in mod.tree.body
                   if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                   and isinstance(s.value, ast.Name) and s.value.id in mod.defs and not joint_jit(mod.defs[s.value.id])
                   and s.targets[0].id not in mod.defs and s.targets[0].id not in mod.imports}
        mod.aliases = {key: node.id for key, node in aliases.items()}
        for key, (parent, member) in mod.imports.items():
            origin = parent + "." + member if member else parent
            name = mod.name + "." + key
            if origin in universe and origin != name:
                refs[name] = {origin}
        for key, fn in mod.defs.items():
            name = mod.name + "." + key
            refs[name] = set()
            for method in mod.properties.get(key, (fn,)):
                deps, calls = _names(mod, key, method.body, universe)
                refs[name].update(deps)
                launches.update(calls)
        for kernel, slot, holder, methods, metadata in routes(mod):
            parent, member = mod.imports.get(kernel, (mod.name, kernel))
            if parent not in modules or member not in modules[parent].defs or not joint_jit(modules[parent].defs[member]):
                continue
            alias = mod.name + "." + kernel
            for key in metadata:
                refs[mod.name + "." + key].discard(alias)
            for key in methods:
                launcher = mod.name + "." + key
                refs[launcher].add(alias)
                launches.add(alias)
                mod.executors[launcher] = {
                    "kernel": parent + "." + member, "slot": slot, "holder": mod.name + "." + holder,
                    "metadata": [mod.name + "." + k for k in metadata if k not in methods],
                }
        from .restart import _eager_expressions
        eager = [stmt for stmt in mod.tree.body if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))]
        saved = dispatch_declarations(mod.tree)
        registered.update((mod.name + "." + node.id, op) for node, op in saved.items())
        # An extra alias of a dispatcher implementation can bypass the schema
        # boundary. Require exclusive dispatcher ownership in that case.
        stored = {node for node in aliases.values() if mod.name + "." + node.id not in registered}
        for slot in saved_kernels:
            parent, field = mod.imports.get(slot.id, (mod.name, slot.id))
            if parent in modules and field in modules[parent].defs and joint_jit(modules[parent].defs[field]):
                stored.add(slot)
        expressions = list(_eager_expressions(eager))
        stored.update(_passive_kernels(mod, modules, expressions))
        startup, _ = _names(mod, "", expressions, universe, saved=saved.keys() | stored)
        early.update(startup)
        early.update(mod.name + "." + k for k in call_paths(mod.startup_edges, _STARTUP))
    return refs, launches, early, registered


def _closure(edges, keys):
    found = set(keys)
    todo = list(keys)
    for key in todo:
        for dep in edges.get(key, ()):
            if dep not in found:
                found.add(dep)
                todo.append(dep)
    return found


def _guard_properties(modules, owners, edges, changed):
    """A property can run implicitly. Never assume its consumers are all observed."""
    roots = {m.name + "." + k for m in modules.values() for k in m.properties}
    if not roots:
        return
    # Include inherited attributes, static getattr targets and scratch fields
    # even when there is no directly visible call to the accessor.
    attrs = {}
    for symbol in owners.keys() | changed:
        attrs.setdefault(symbol.rsplit(".", 1)[-1], set()).add(symbol)
    seen, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in changed:
            raise Rejected("PROPERTY_DEPENDENCY", name)
        pending.extend(edges.get(name, ()))
        if name not in owners:
            continue
        module, key = owners[name]
        mod = modules[module]
        if key not in mod.defs:
            continue
        for fn in mod.properties.get(key, (mod.defs[key],)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute):
                    pending.extend(attrs.get(node.attr, ()))
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                      and node.func.id in {"getattr", "hasattr", "setattr", "delattr"}):
                    if len(node.args) < 2 or not isinstance(field := node.args[1], ast.Constant):
                        raise Rejected("PROPERTY_DEPENDENCY", "dynamic attribute in " + name)
                    pending.extend(attrs.get(field.value, ()))


def _launch_frontier(edges, roots, kernels):
    """Find outer JIT objects handed to Python, even through a launch utility.

    Stop at the first device function on each path. Inlined callees are
    dependencies of that compilation, not independent program launches.
    This is a probe set only. Every inferred terminal must return a real
    compiled program during verification, just like an explicit grid call.
    """
    pending, seen, result = list(roots), set(), set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in kernels:
            result.add(name)
        else:
            pending.extend(edges.get(name, ()))
    return result


def driver_helpers(edges, roots, drivers, helpers):
    """Pure Python reached only by the capture driver runs once per rebuild.

    A helper shared with a model entry keeps the stronger per-graph checks.
    """
    if not drivers:
        return set()
    return (_closure(edges, drivers) - _closure(edges, set(roots) - drivers)) & set(helpers)


def _owners(modules):
    return {m.name + "." + k: (m.name, k) for m in modules.values()
            for k in m.defs.keys() | m.imports.keys() | m.constants.keys()}


def _header(fn):
    node = ast.parse(ast.unparse(fn)).body[0]
    node.body = [ast.Pass()]
    return ast.dump(node)


def _optional_keywords(before, after):
    """Allow an old caller to omit new keyword-only parameters without rebinding it."""
    if (not isinstance(before, ast.FunctionDef) or not isinstance(after, ast.FunctionDef)
            or before.decorator_list or after.decorator_list or before.args.kwarg or after.args.kwarg):
        return False
    known = {p.arg for p in before.args.kwonlyargs}
    extra = [i for i, arg in enumerate(after.args.kwonlyargs) if arg.arg not in known]
    if not extra or any(after.args.kw_defaults[i] is None for i in extra):
        return False
    original = ast.parse(ast.unparse(after)).body[0]
    for i in reversed(extra):
        del original.args.kwonlyargs[i], original.args.kw_defaults[i]
    return _header(before) == _header(original)


def _check_new(fn, module, symbol, *, checked_views=False):
    from .jit_config import named_default
    jit = joint_jit(fn)
    if not jit:
        _validate_method(fn, module, symbol)
        if not checked_views and _state_writes(fn):
            raise Rejected("PERSISTENT_WRITE", symbol)
    defaults = [x for x in fn.args.defaults + fn.args.kw_defaults if x is not None]
    for node in defaults:
        if jit and named_default(node):
            continue
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError) as exc:
            raise Rejected("INITIALIZER_DEPENDENCY", "nonliteral default in " + symbol) from exc
        if not isinstance(value, (int, float, str, bool, type(None))):
            raise Rejected("INITIALIZER_DEPENDENCY", "mutable default in " + symbol)
    for child in ast.walk(fn):
        if isinstance(child, (ast.arg, ast.FunctionDef)):
            ann = child.annotation if isinstance(child, ast.arg) else child.returns
            if ann and any(isinstance(part, ast.Call) for part in ast.walk(ann)):
                raise Rejected("INITIALIZER_DEPENDENCY", "annotation call in " + symbol)


def _pair(row):
    return _parse(row, row.before), _parse(row, row.after)


def analyze_group(snapshot, *, aliases=None, _parse_pair=_pair, tables=(), restore=frozenset()):
    try:
        return _group(snapshot, aliases or {}, _parse_pair, tables=tables, restore=restore)
    except (Rejected, ImportError, SyntaxError, RecursionError, ValueError) as exc:
        raise NeedsRebuild(snapshot, [{"code": getattr(exc, "code", "UNRESOLVED_DEPENDENCY"),
                                       "reason": str(exc)}]) from exc


async def resolve_group(snapshot, workspace, lookup, *, restore=frozenset()):
    """Include unchanged consumers in preparation without adding files to the source diff."""
    import asyncio
    from .restart import File, Snapshot

    # Scope mutable candidate ASTs to this one resolution. No global cache
    # may reuse live overrides from a different rank, checkout or revision.
    parse_pair = cache(_pair)

    def seeds():
        from .executors import method_kernels
        symbols = set()
        for row in snapshot.files:
            if row.role != "python" or row.operation == "add":
                continue
            old, new = parse_pair(row)
            symbols.update(method_kernels(old, new))
            symbols.update(_retiled_kernels(old, new))
            for key, fn in old.defs.items():
                if joint_jit(fn) and (old.name + "." + key in restore or key not in new.defs
                                      or _tree_hash(new.defs[key]) != _tree_hash(fn)):
                    symbols.add(old.name + "." + key)
            # A specialization-only edit also replaces the kernel object.
            for key, value in new.constants.items():
                if new.name + "." + key in restore or repr(old.constants.get(key)) != repr(value):
                    for kernel, _, _ in _constant_uses(new, key):
                        if kernel in old.defs:
                            symbols.add(old.name + "." + kernel)
        return sorted(symbols)

    try:
        changed = await asyncio.to_thread(seeds)
    except (Rejected, ImportError, SyntaxError, RecursionError, ValueError) as exc:
        raise NeedsRebuild(snapshot, [{"code": getattr(exc, "code", "UNRESOLVED_DEPENDENCY"),
                                       "reason": str(exc)}]) from exc
    callers, aliases, tables = [], {}, []
    if changed:
        request = {"kind": "jit_consumers", "symbols": changed}
        result = await lookup({"identity": request, "checkout": str(workspace.root)})
        if result.get("code") != "OK":
            raise NeedsRebuild(snapshot, [{"code": result.get("code", "OWNER_MISMATCH")}])
        callers = result["matches"]
        aliases = result.get("jit_aliases", {})

    def collect():
        rows = list(snapshot.files)
        seen = {row.path.removeprefix("src/") for row in rows}

        installed = {}

        def include(module, *, optional=False, external=False):
            if not all(x.isidentifier() for x in module.split(".")):
                raise NeedsRebuild(snapshot, [{"code": "INVALID_MODULE", "module": module}])
            leaf = module.replace(".", "/")
            names = (leaf + ".py", leaf + "/__init__.py")
            if seen.intersection(names):
                return True
            from .checkout import companion_source
            paths = [p for n in names for p in (n, "src/" + n) if (workspace.root / p).is_file()]
            try:
                installed_file = companion_source(workspace.root, names, installed) if external and not paths else None
            except (ValueError, OSError, ImportError) as exc:
                raise NeedsRebuild(snapshot, [{"code": "EXTERNAL_JIT_CALLER", "module": module}]) from exc
            if optional and not paths and not installed_file:
                return False
            if len(rows) >= 128 or (not installed_file and len(paths) != 1):
                raise NeedsRebuild(snapshot, [{"code": "EXTERNAL_JIT_CALLER", "module": module}])
            if installed_file:
                path, data = installed_file
            else:
                path, = paths
                data = workspace._git("show", workspace.base + ":" + path)
            if sum(len(r.before) for r in rows) + len(data) > 32 * 1024**2:
                raise NeedsRebuild(snapshot, [{"code": "DEPENDENCY_BUDGET", "module": module}])
            rows.append(File(path, data, data))
            seen.add(path.removeprefix("src/"))
            return True

        for module in sorted({name.rpartition(".")[0] for name in (*callers, *aliases, *changed)}):
            # Class methods have one additional component. The complete
            # qualified name still has to match a parsed definition below.
            parent = module.rpartition(".")[0]
            if not include(module, optional=bool(parent), external=True):
                include(parent, external=True)
        if changed:
            affected = set(changed).union(callers)
            for row in tuple(rows):
                if row.role != "python":
                    continue
                try:
                    _, mod = parse_pair(row)
                except (Rejected, ImportError, SyntaxError, ValueError):
                    continue  # The full resolver below reports the exact blocker.
                for parent in warmup_sources(mod, affected):
                    include(parent, optional=True)
        expanded = Snapshot(snapshot.base_tree, tuple(rows))
        try:
            entries, bundle = analyze_group(expanded, aliases=aliases, _parse_pair=parse_pair, tables=tables, restore=restore)
        except NeedsRebuild as exc:
            raise NeedsRebuild(snapshot, exc.report["blockers"]) from exc
        bundled = {item["symbol"] for item in bundle["changes"]}
        missing = sorted(set(callers) - bundled - executor_metadata(bundle))
        if missing:
            raise NeedsRebuild(snapshot, [{"code": "UNRESOLVED_JIT_CALLER", "symbols": missing}])
        return entries, bundle
    try:
        return await asyncio.to_thread(collect)
    except NeedsRebuild as exc:
        # A Python table may be populated by the platform long after import.
        # Ask the workers only when the normal JIT closure has no complete
        # entry. Never retry a failed ownership check or a structural change.
        widen = {"NO_LAUNCHER", "UNOBSERVABLE_JIT", "UNRESOLVED_JIT_CALLER", "UNREACHED_DEFINITION"}
        if not changed or any(b["code"] not in widen for b in exc.report["blockers"]):
            raise
        extra = await lookup({"identity": {**request, "include_tables": True},
                              "checkout": str(workspace.root)})
        if (extra.get("code") != "OK" or extra["matches"] != callers
                or extra.get("jit_aliases", {}) != aliases):
            raise NeedsRebuild(snapshot, [{"code": "OWNER_MISMATCH"}]) from exc
        tables = extra.get("jit_tables", [])
        if not tables:
            raise
        callers = sorted(set(callers) | {row[0] for row in tables})
        parse_pair.cache_clear()  # Linking may have resolved overrides in the old ASTs.
        return await asyncio.to_thread(collect)


def withdrawn_additions(previous, candidate):
    """Names added after startup and now absent from the entire new snapshot.

    A missing edit to an existing startup binding is ambiguous. Only consider
    additions in an existing module still covered by this complete change.
    The Worker verifies the actual empty startup slots and external references.
    """
    present = {row["symbol"] for row in candidate["changes"]}
    result = {}
    for row in previous["changes"]:
        module, _, key = row["symbol"].rpartition(".")
        if (row["operation"] == "add" and row["kind"] in ("native", "python", "triton", "import")
                and "previous_kind" not in row and row["symbol"] not in present
                and candidate["modules"].get(module, {}).get("base")):
            result.setdefault(module, []).append(key)
    return result


def executor_metadata(bundle):
    """Only direct, unchanged constructor storage and pre-run hook reads are passive."""
    return {key for row in bundle.get("executors", {}).values() for key in row["metadata"]}


def _link_overrides(aliases, old, new):
    """Model a proven platform substitution as an import of its live provider.

    Use the normal import checks, topological build, slot guards and undo.
    Never execute the platform's initialization code or modify a source file.
    """
    overrides = {}
    for symbol, provider in sorted(aliases.items()):
        module, _, key = symbol.rpartition(".")
        origin, _, field = provider.rpartition(".")
        if module not in old or origin not in old or module == origin:
            continue
        src = old[origin].defs.get(field)
        if src is None or not joint_jit(src):
            continue
        a, b = old[module], new[module]
        if a.imports.get(key) == (origin, field):
            continue  # ordinary explicit import, potentially edited
        if key in a.constants or key in b.constants or a.imports.get(key) != b.imports.get(key):
            raise Rejected("OVERRIDE_CONFLICT", symbol)
        first, last = a.defs.get(key), b.defs.get(key)
        if first or last:
            if not (first and last and joint_jit(first) and _tree_hash(first) == _tree_hash(last)):
                raise Rejected("OVERRIDE_CONFLICT", symbol)
            del a.defs[key], b.defs[key]
        a.imports[key] = b.imports[key] = (origin, field)
        overrides[symbol] = provider
    return overrides


def _retire_leaf(row, before, after):
    """Withdraw a loaded operator leaf. Its private imports stay with the undo image."""
    if (row.path.endswith("/__init__.py") or not before.defs or after.tree.body
            or not before.name.startswith(("vllm.", "vllm_ascend."))):
        raise Rejected("REMOVE_MODULE", "not an independent operator module: " + row.path)
    providers = {"triton", "triton.language", "torch", "torch_npu", "vllm.triton_utils",
                 "typing", "math", "collections.abc"}
    for stmt in before.tree.body:
        if (stmt is before.tree.body[0] and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant) and type(stmt.value.value) is str):
            continue
        if isinstance(stmt, ast.Import) and all(a.name in providers for a in stmt.names):
            continue
        if (isinstance(stmt, ast.ImportFrom) and not stmt.level
                and (stmt.module in providers or stmt.module == "__future__" and before.future)
                and all(a.name != "*" for a in stmt.names)):
            continue
        if isinstance(stmt, ast.FunctionDef) and (not stmt.decorator_list or joint_jit(stmt)):
            _check_new(stmt, before.name, stmt.name)
            continue
        raise Rejected("REMOVE_MODULE", "unverified import-time behavior in " + row.path)
    # The existing caller/linker checks still see each removed definition.
    # Nothing in the old module is executed or removed from its namespace.
    after.imports.update(before.imports)
    after.future, after.skeleton = before.future, before.skeleton


def _check_retired_imports(files, new, retired):
    for name, mod in new.items():
        package = name if files[name].path.endswith("/__init__.py") else name.rpartition(".")[0]
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.ImportFrom):
                parent = resolve_name("." * node.level + (node.module or ""), package)
                paths = {parent, *(parent + "." + a.name for a in node.names)}
            elif isinstance(node, ast.Import):
                paths = {a.name for a in node.names}
            elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                  and type(node.args[0].value) is str
                  and (isinstance(node.func, ast.Name) and node.func.id in ("__import__", "import_module")
                       or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")):
                paths = {resolve_name(node.args[0].value, package)}
            else:
                continue
            if paths & retired:
                raise Rejected("REMOVED_DEPENDENCY", name + " still imports " + min(paths & retired))


def _group(snapshot, aliases=None, parse_pair=_pair, *, tables=(), restore=frozenset()):
    files, old, new = {}, {}, {}
    moves = {}
    retired = set()
    for row in snapshot.files:
        if row.role in ("support", "extension", "native"):
            continue
        if row.role != "python":
            raise Rejected("BUILD_REQUIRED", row.path)
        a, b = parse_pair(row)
        if row.operation == "delete":
            _retire_leaf(row, a, b)
            retired.add(a.name)
        added = b.constants.keys() - a.constants.keys()
        new_tiles = {("scalar", key) for key in added}
        if a.name in files or a.future != b.future and row.operation != "add":
            raise Rejected("STRUCTURAL_CHANGE", "module or class initialization changed in " + row.path)
        target = [item for item in b.skeleton if item not in new_tiles]
        if a.skeleton != target:
            moves[a.name] = _warmup_moves(a, b, target, row.path)
        if added and (added & (a.defs.keys() | a.imports.keys())
                      or any(isinstance(n, ast.Name) and n.id in added for n in ast.walk(a.tree))):
            raise Rejected("CONSTANT_DEPENDENCY", "existing binding or use of a new tile in " + row.path)
        files[a.name], old[a.name], new[a.name] = row, a, b
    if retired:
        _check_retired_imports(files, new, retired)
    overrides = _link_overrides(aliases or {}, old, new)
    owners = {**_owners(old), **_owners(new)}
    before, _, init_a, registered = _edges(old, owners)
    after, launches, init_b, new_registrations = _edges(new, owners)
    for caller, table, _, provider in tables:
        # A live edge describes the current implementation. It remains a
        # valid dependency only for an unchanged table reader and a known
        # provider on both sides. The actual choice is made by the workload.
        namespace, _, field = table.rpartition(".")
        module, name = owners.get(caller, (None, None))
        owner, kernel = owners.get(provider, (None, None))
        if (module != namespace or caller not in before or caller not in after
                or name not in old[module].defs or name not in new[module].defs
                or _tree_hash(old[module].defs[name]) != _tree_hash(new[module].defs[name])
                or field in old[module].imports and old[module].imports[field] != new[module].imports.get(field)
                or owner is None or kernel not in old[owner].defs or kernel not in new[owner].defs
                or not joint_jit(old[owner].defs[kernel]) or not joint_jit(new[owner].defs[kernel])):
            raise Rejected("UNRESOLVED_JIT_CALLER", caller)
        before[caller].add(provider)
        after[caller].add(provider)
    if registered != new_registrations:
        raise Rejected("DISPATCHER_DEPENDENCY", "custom operator registrations changed")
    startup = _closure(before, init_a) | _closure(after, init_b)
    changes, binds, roots, kinds, parameters = {}, {}, set(), {}, {}
    from .executors import factory_fields, rebuild_methods
    from .owned_state import analyze as scratch_fields, writes
    factories = factory_fields(old, new, changes)
    executor_methods = rebuild_methods(old, new, changes)
    for module in old.keys() & new.keys():
        for kernel in _retiled_kernels(old[module], new[module]):
            changes.setdefault(kernel, "rebuild")
    state, readers = scratch_fields(old, new, factories)
    initializers = {name.rpartition(".")[0] + ".__init__" for name in state} | factories.keys()
    roots.update(readers)
    thresholds = set()
    private, displaced, parent_parameters = {}, {}, {}
    for full, (module, key) in sorted(owners.items()):
        a, b = old[module], new[module]
        f, g = a.defs.get(key), b.defs.get(key)
        if key in b.constants:
            if full in restore or repr(a.constants.get(key)) != repr(b.constants[key]):
                uses = _constant_uses(b, key, thresholds=thresholds)
                if full in startup or key in a.constants and not _compatible_tile_uses(a, b, key, uses, thresholds):
                    raise Rejected("CONSTANT_DEPENDENCY", full)
                kinds[full] = "constant"
                changes[full] = "modify" if key in a.constants else "add"
                for name, arg, bound in sorted(uses):
                    kernel = module + "." + name
                    expected = parameters.setdefault(kernel, {})
                    value = b.constants[key]
                    if bound:
                        value = {"dimension": bound[0], "floor": bound[1], "cap": value,
                                 "constant": full, "previous": a.constants.get(key)}
                    if arg in expected and expected[arg] != value:
                        raise Rejected("CONSTANT_DEPENDENCY", f"inconsistent values for {kernel}.{arg}")
                    expected[arg] = value
                    if key in a.constants:
                        original = parent_parameters.setdefault(kernel, {})
                        previous = a.constants[key]
                        if bound:
                            previous = dict(value, cap=previous, previous=previous)
                        if original.setdefault(arg, previous) != previous:
                            raise Rejected("CONSTANT_DEPENDENCY", f"ambiguous old value for {kernel}.{arg}")
                    changes.setdefault(kernel, "rebuild")
            continue
        if key in a.imports or key in b.imports:
            if f:
                # The old local implementation is displaced by the reviewed
                # extension under the same spelling. Authenticate it at prepare.
                displaced[full] = {"kind": _kind(f), "before": _tree_hash(f), "operation": "delete"}
                binds[full] = "modify"
                continue
            if g:
                # Only the local import binding changes. The provider module
                # may have other users and must keep its original object.
                kinds[full] = _kind(g)
                changes[full] = "modify"
                continue
            if a.imports.get(key) != b.imports.get(key):
                binds[full] = "add" if key not in a.imports else "delete" if key not in b.imports else "modify"
            continue
        kinds[full] = _kind(g or f)
        if f and g and full not in restore and _tree_hash(f) == _tree_hash(g):
            continue
        if full in initializers:
            continue  # Only the isolated allocations, never __init__, will run.
        if full in executor_methods:
            continue  # The owner-wide rebuild below observes the actual cached launch.
        if key.endswith(".__call__") and (not f or not g or _header(f) != _header(g)):
            raise Rejected("METHOD_ABI_CHANGED", "cannot add, remove or change an instance call protocol")
        if key.rsplit(".", 1)[-1] in _STARTUP or full in startup:
            raise Rejected("INITIALIZER_DEPENDENCY", full)
        if f and g and kinds[full] == _kind(f) == "python":
            from .restart import _probe_thresholds
            thresholds.update(_probe_thresholds(a.tree, f, g))
            same_header = _header(f) == _header(g)
            fields = readers.get(full)
            changed_writes = writes(f, fields) != writes(g, fields)
            if "." in key and not same_header:
                if fields:
                    raise Rejected("WORKSPACE_CONSUMER_UNVERIFIED", full)
                from .local_methods import analyze
                private[full] = analyze(a, b, key)
            elif changed_writes:
                raise Rejected("PERSISTENT_WRITE", full)
            elif same_header:
                roots.add(full)
        if f and not g and not joint_jit(f):
            _validate_method(f, module, key)
        changes[full] = "delete" if not g else "add" if not f else "modify"

    # A registered launcher is one comparison boundary, even in a larger
    # revision. Preserve explicit edits and never expand across modules.
    edited = {k for k, op in changes.items() if op == "modify" and kinds[k] == "triton"}
    # A changed launcher can bypass an unchanged JIT call (e.g. a tensor
    # fast path). Include its direct local launch in joint verification even
    # when the grid and arguments did not change. Keep all binding checks.
    for entry in roots - registered.keys():
        module, name = owners[entry]
        if "." not in name and changes.get(entry) == "modify" and kinds.get(entry) == "python":
            for kernel in sorted(after[entry] & before[entry] & launches):
                if owners[kernel][0] == module and kinds.get(kernel) == "triton":
                    changes.setdefault(kernel, "rebuild")
    for entry in registered:
        family = after[entry] & launches
        if (family & edited and family <= before[entry]
                and all(owners[k][0] == owners[entry][0] and kinds.get(k) == "triton" for k in family)):
            for sibling in sorted(family):
                changes.setdefault(sibling, "rebuild")
    removed = {k for k, op in {**changes, **binds}.items() if op == "delete"}
    for key, refs in after.items():
        if refs & removed:
            raise Rejected("REMOVED_DEPENDENCY", key + " still uses " + sorted(refs & removed)[0])
    # Follow JIT callers and from-import edges back to an actual Python entry.
    # A common helper can feed multiple launch kernels, all rebuilt in one step.
    touched = set(changes).difference(roots) | binds.keys()
    while True:
        extra = set()
        for full, refs in after.items():
            if full in touched or not refs & touched:
                continue
            if full in kinds:
                if kinds[full] == "python":
                    roots.add(full)
                    continue
                changes[full] = "rebuild"
            else:
                binds[full] = "rebind"
            extra.add(full)
        if not extra:
            break
        touched.update(extra)
    if any(m.properties for m in old.values()):
        protected_changes = touched | roots | executor_methods | initializers | state.keys()
        _guard_properties(old, owners, before, protected_changes)
        _guard_properties(new, owners, after, protected_changes)
    # A dispatcher can delegate a launch to a local Python function that
    # has no independent receiver. Keep the bridge unchanged, authenticate
    # its loaded body, and verify the actual dispatcher and terminal kernel.
    bridges = set()
    for leaf in sorted(roots - registered.keys() - changes.keys() - startup):
        if "." in owners[leaf][1] or not after[leaf].intersection(launches, touched):
            continue
        parents = {k for k, deps in after.items() if leaf in deps}
        if (not parents or not parents <= registered.keys()
                or parents != {k for k, deps in before.items() if leaf in deps}
                or any(owners[p][0] != owners[leaf][0] for p in parents)):
            continue
        roots.remove(leaf)
        roots.update(parents)
        bridges.add(leaf)
        touched.add(leaf)
        for p in parents:
            module, key = owners[p]
            # Input hints only. The changed terminal still has to execute.
            for node in ast.walk(new[module].defs[key]):
                if isinstance(node, ast.Name) and node.id.endswith("_MIN_ROWS"):
                    bound = new[module].constants.get(node.id)
                    if type(bound) is int and 1 < bound <= 2048:
                        thresholds.add(bound)
    # Each entry must ultimately bind at least one distinct signed target.
    # The definition-site inventory bounds the complete receiver set, not
    # the number of operators called by a layer.
    from ..live.family import MAX_DEFINITION_RECEIVERS
    if not roots or len(roots) > MAX_DEFINITION_RECEIVERS:
        raise Rejected("NO_LAUNCHER" if not roots else "RECEIVER_BUDGET", "no complete Python entry scope")
    for symbol, method in private.items():
        if not roots.issuperset(method["callers"]) or any(
                symbol in deps and key not in method["callers"] for key, deps in after.items()):
            raise Rejected("METHOD_ABI_CHANGED", "need complete entry points for " + symbol)
    if (touched | roots) & startup:
        raise Rejected("INITIALIZER_DEPENDENCY", sorted((touched | roots) & startup)[0])
    if touched & registered.keys():
        raise Rejected("DISPATCHER_DEPENDENCY", "registered implementation must retain the same call interface")
    previous_scope = _closure(before, roots)
    candidate_scope = _closure(after, roots)
    covered = candidate_scope | previous_scope
    for module in retired:
        # A leaf often also contains an unused specialization. Its namespace
        # is withdrawn as a unit, but a real, removed call edge is mandatory.
        names = {module + "." + key for key in old[module].defs}
        if names.isdisjoint(previous_scope):
            raise Rejected("UNREACHED_DEFINITION", module)
        covered.update(names)
    from .extensions import bind
    artifacts = bind(snapshot, new, binds, candidate_scope)
    if displaced.keys() - artifacts.keys():
        raise Rejected("REPLACED_IMPORT", "a local implementation requires a verified replacement")
    if set(changes) - covered:
        raise Rejected("UNREACHED_DEFINITION", sorted(set(changes) - covered)[0])
    # An import and its provider do not cost two device programs. The signed
    # package size bounds the whole revision, including additions, removals,
    # imports and undo metadata. Preserve every change for that check.
    entries, modules, summary, model_helpers = [], {}, [], {}
    summary.extend({"symbol": name, "operation": row["operation"], "kind": "workspace"}
                   for name, row in sorted(state.items()))
    if roots & executor_methods:
        raise Rejected("EXECUTOR_OWNER_CHANGED", min(roots & executor_methods))
    # All receivers in one module share these two reachability walks.
    # Keep the cache private to the current resolution and its frozen edges.
    boundary_paths = {}
    for name in sorted(touched | roots | executor_methods):
        module, key = owners[name]
        a, b, row = old[module], new[module], files[module]
        group = modules.setdefault(module, {
            "path": row.path, "base": row.manifest()["base"], "future": b.future,
            "imports": {}, "definitions": {},
        })
        if name in executor_methods:
            group["definitions"][key] = {"kind": "python", "operation": "rebuild", "executor_method": True,
                                         "source": ast.unparse(b.defs[key]), "before": _tree_hash(a.defs[key])}
            summary.append({"symbol": name, "operation": "rebuild", "kind": "python"})
            continue
        if kinds.get(name) == "constant":
            group.setdefault("constants", {})[key] = [a.constants.get(key), b.constants[key]]
            summary.append({"symbol": name, "operation": changes[name], "kind": "constant",
                            "before": a.constants.get(key), "after": b.constants[key]})
            continue
        if name in binds:
            group["imports"][key] = (a.imports.get(key), b.imports.get(key))
            if name in displaced:
                group.setdefault("displaced", {})[key] = displaced[name]
            summary.append({"symbol": name, "operation": binds[name],
                            "kind": "native" if name in artifacts else "import",
                            **({"previous_kind": displaced[name]["kind"]} if name in displaced else {})})
            continue
        fn = b.defs.get(key)
        op = changes.get(name, "observe")
        if name in bridges:
            group.setdefault("bridges", {})[key] = _tree_hash(fn)
        elif name in roots:
            edit = _definition_edit(row.path, module, a.defs, b.defs, key, complete=True)
            if ast.get_docstring(a.defs[key], clean=False) != ast.get_docstring(fn, clean=False):
                raise Rejected("METHOD_METADATA", name)
            from .restart import _optional_profile
            original, edited = a.startup_edges, b.startup_edges
            info = {}
            if module not in boundary_paths:
                boundary_paths[module] = {
                    label: {**call_paths(original, boundary), **call_paths(edited, boundary)}
                    for label, boundary in (("graph", _GRAPH), ("step", _STEP))
                }
            for label, paths in boundary_paths[module].items():
                if key in paths:
                    info[label] = paths[key].copy()
            if _optional_profile(key, info.get("graph", []), a.defs, b.defs, (original, edited)):
                info["optional_profile"] = info["graph"][0]
            if name in registered:
                info["dispatcher_required"] = [registered[name]]
            entries.append((edit, {**row.manifest(), "dependencies": info}))
        else:
            if fn:
                _check_new(fn, module, key, checked_views=bool(private.get(name, {}).get("views")))
            if (op == "modify" and kinds[name] == "python" and "." not in key
                    and _optional_keywords(a.defs.get(key), fn)):
                # These are only possible boundaries. A live, independently
                # authenticated model method must still call the same object.
                callers = sorted(r for r in roots if "." in owners[r][1]
                                 and name in _closure(before, (r,)) and name in _closure(after, (r,)))
                if callers:
                    model_helpers[name] = {"callers": callers}
            group["definitions"][key] = {
                "kind": kinds[name], "operation": op, "source": ast.unparse(fn) if fn else None,
                "before": _tree_hash(a.defs[key]) if key in a.defs else None,
                **({"previous_kind": _kind(a.defs[key])} if key in a.defs and _kind(a.defs[key]) != kinds[name] else {}),
                **({"previous_import": a.imports[key]} if key in a.imports else {}),
            }
        old_kind = _kind(a.defs[key]) if key in a.defs else "import" if key in a.imports else None
        summary.append({"symbol": name, "operation": op, "kind": kinds[name],
                        **({"previous_kind": old_kind} if old_kind and old_kind != kinds[name] else {})})
    # Every JIT dependency must end at a launch we can count. Inlined callees
    # are reported as rebuilt, never as independently launched kernels.
    kernels = {name for name in changes if name not in removed and kinds[name] == "triton"}
    terminals = set()
    for call in launches:
        direct = call
        seen = set()
        while direct not in kinds and direct not in seen and len(after.get(direct, ())) == 1:
            seen.add(direct)
            direct = next(iter(after[direct]))
        if direct in kernels:
            terminals.add(direct)
    # Python can hand a kernel to a generic launcher. Don't try to model
    # every such helper in the source parser. Expand the probe set under the
    # same authenticated entry, without relaxing the runtime hit checks.
    inferred = set()
    if kernels - _closure(after, terminals):
        inferred = _launch_frontier(after, roots, kernels) - terminals
        terminals.update(inferred)
        if kernels - _closure(after, terminals):
            raise Rejected("UNOBSERVABLE_JIT", "a changed kernel has no reachable Python launch boundary")
    edges = {k: sorted(v & (touched | roots)) for k, v in sorted(after.items()) if k in touched | roots}
    executors = {key: row for mod in new.values() for key, row in mod.executors.items()
                 if key in roots and row["kernel"] in terminals}
    missing = {key for mod in new.values() for key, row in mod.executors.items()
               if "factory" in row or "methods" in row} - executors.keys()
    if missing:
        raise Rejected("EXECUTOR_OWNER_CHANGED", min(missing))
    for key, route in executors.items():
        module = old[owners[key][0]]
        expected = dict(route)
        factory = expected.pop("factory", None)
        methods = expected.pop("methods", ())
        if factory:
            expected["holder"] = factory["previous"]
            expected["kernel"] = factory["previous_kernel"]
        if module.executors.get(key) != expected or changes.keys() & set(route["metadata"]):
            raise Rejected("EXECUTOR_OWNER_CHANGED", key)
        origin, name = owners[route["kernel"]]
        if factory or methods or _tree_hash(old[origin].defs[name].args) != _tree_hash(new[origin].defs[name].args):
            from .executors import rebuild_abi
            interface = rebuild_abi(new[origin].defs[name])
            if interface is None:
                raise Rejected("EXECUTOR_ABI_CHANGED", key)
            route["rebuild_abi"] = interface
    stores = [row for mod in old.values() for row in mod.stores if row[0] + "." + row[4] in touched | roots]
    for module, links in moves.items():
        for previous, current in links.values():
            if (changes.get(module + "." + previous) != "delete"
                    or changes.get(module + "." + current) != "add"
                    or module + "." + current not in terminals):
                raise Rejected("UNOBSERVABLE_JIT", "no stable warmup boundary in " + module)
        modules[module]["warmup_moves"] = links
    overrides = {key: value for key, value in overrides.items() if key in touched}
    return entries, {"modules": modules, "changes": summary, "launches": sorted(terminals),
                     **({"jit_tables": tables} if tables else {}),
                     **({"retired_modules": {name: sorted(old[name].imports) for name in sorted(retired)}}
                        if retired else {}),
                     **({"inferred_launches": sorted(inferred)} if inferred else {}),
                     **({"owned_state": state} if state else {}),
                     **({"thresholds": sorted(thresholds)} if thresholds else {}),
                     **({"overrides": overrides} if overrides else {}),
                     **({"module_stores": sorted(stores)} if stores else {}),
                     **({"executors": executors} if executors else {}),
                     **({"private_methods": private} if private else {}),
                     **({"model_helpers": model_helpers} if model_helpers else {}),
                     **({"artifacts": artifacts} if artifacts else {}),
                     "parameters": parameters, "original_parameters": parent_parameters,
                     "dependencies": {k: v for k, v in edges.items() if v},
                     "jit": any("triton" in (s["kind"], s.get("previous_kind")) for s in summary)}

"""Optional per-receiver observations. Keep no frames, tensors or installed functions."""
import ast
from copy import deepcopy
import dis
import inspect
import linecache
import math
from pathlib import Path
import sys
from types import CodeType, FunctionType

from ..managed.source import _compile_body, _tree_hash
from .diff_regions import Limit, MAX_SLOTS, Regions


def preview(source, snapshot, current):
    """Opt-in source locations only. Never import a module or promise a runtime hit."""
    old = {f.path: f for f in current.files} if current else {}
    new = {f.path: f for f in snapshot.files}
    results, modules = [], {}

    def definition(text, name):
        if text not in modules:
            modules[text] = ast.parse(text)
        node = modules[text]
        for part in name.split("."):
            node, = (n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        if not isinstance(node, ast.FunctionDef) or sum(1 for _ in ast.walk(node)) > 4096:
            raise Limit
        return node

    for item in source.get("definitions", ()):
        if item.get("kind") != "python" or item.get("before") == item.get("after"):
            continue
        if len(results) >= 32:
            break
        path, name = item["path"], item["qualname"]
        entry = dict(object=item["module"]+"."+name, path=path, scope="STATIC_ONLY")
        results.append(entry)
        try:
            prior = old[path].after if path in old else new[path].before
            fresh = new[path].after if path in new else old[path].before
            a, b = definition(prior, name), definition(fresh, name)
            regions = Regions(a, b, boolean_moves=True)
            points = []
            for paths in regions.edits.values():
                for key in paths:
                    node = _node_at(b, key)
                    points.append(dict(path=key, line=node.lineno, column=node.col_offset))
            entry.update(previous_line=a.lineno, line=b.lineno, points=points[:12], omitted=regions.omitted[:12],
                         truncated=len(points) > 12 or len(regions.omitted) > 12)
        except (Limit, SyntaxError, AttributeError, KeyError, ValueError, TypeError, IndexError, RecursionError):
            entry["reason"] = "UNMAPPED_CHANGE"
    return results


def _definition(code, name):
    """Match immutable running code, never derive change coordinates from an edit."""
    file = code.co_filename
    if file.startswith("<ascend-hr-"):
        from .packages import _sources
        pin = _sources[file]
        if linecache.cache.get(file) is not pin.entry:
            raise ValueError
        node, = ast.parse(pin.text).body
        if _compile_body(node, {"qualname": name}, file) != code:
            raise ValueError
        return node
    # Only a first-generation predecessor can point to an installed module.
    # Verify its lexical scope and body against the actual saved code object.
    path = Path(file)
    if path.suffix != ".py" or not path.is_absolute() or path.stat().st_size > 8 << 20:
        raise ValueError
    src = path.read_bytes()
    node = ast.parse(src)
    compiled = compile(src, file, "exec", dont_inherit=True)
    for part in name.split("."):
        node, = (n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        compiled, = (n for n in compiled.co_consts if isinstance(n, CodeType) and n.co_name == part)
    if compiled != code:
        raise ValueError
    return node


def _node_at(node, path):
    """Get the narrowest executable expression owning an AST change."""
    found = None
    for field in path.split("."):
        key, _, index = field.partition("[")
        node = getattr(node, key)
        if index:
            node = node[int(index.rstrip("]"))]
        if isinstance(node, (ast.expr, ast.stmt)):
            found = node
    return found


def _offset(node, instructions):
    # Never infer a hit from the containing source line. Two arms can share it.
    if node is None or isinstance(node, (ast.BoolOp, ast.IfExp, ast.Lambda, ast.comprehension)):
        return None
    span = node.lineno, node.end_lineno, node.col_offset, node.end_col_offset
    choices = [i for i in instructions if tuple(i.positions) == span
               and i.opname not in ("CACHE", "NOP", "RESUME", "EXTENDED_ARG")]
    # Preserve conditional edges, not just the evaluation of the outer predicate.
    if isinstance(node, ast.Call):
        calls = [i for i in choices if i.opname in ("CALL", "CALL_KW", "CALL_FUNCTION_EX")]
        return (calls[0].offset, "call") if len(calls) == 1 else None
    if isinstance(node, ast.Return):
        returns = [i for i in choices if i.opname in ("RETURN_CONST", "RETURN_VALUE")]
        return (returns[0].offset, "return") if len(returns) == 1 else None
    branch = [i for i in choices if i.opname.startswith("POP_JUMP") and i.opname.endswith(("_TRUE", "_FALSE", "_NONE"))]
    if len(branch) == 1:
        return branch[0].offset, "branch"
    if len(choices) == 1:
        return choices[0].offset, "instruction"
    return None


def _operand(node, instructions):
    """A short-circuited term has no evaluation event. Never use the parent line."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        node = node.operand
    if not isinstance(node, (ast.Name, ast.Attribute, ast.Compare, ast.Call)):
        return None
    if isinstance(node, ast.Compare) and len(node.ops) != 1:
        return None
    match = _offset(node, instructions)
    if match and match[1] in ("branch", "call"):
        return match
    # CPython may give a jump the span of its enclosing if. Anchor it to
    # the preceding unique value producer, rejecting alternate entry edges.
    if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        rhs = node.comparators[0]
        if isinstance(rhs, ast.Constant) and rhs.value is None:
            node = node.left
    span = node.lineno, node.end_lineno, node.col_offset, node.end_col_offset
    offsets = [i for i, ins in enumerate(instructions) if tuple(ins.positions) == span
               and ins.opname in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_ATTR", "COMPARE_OP", "IS_OP")]
    if len(offsets) != 1:
        return None
    for ins in instructions[offsets[0]+1:]:
        if ins.is_jump_target:
            return None
        if ins.opname.startswith("POP_JUMP") and ins.opname.endswith(("_TRUE", "_FALSE", "_NONE")):
            return ins.offset, "branch"
        if ins.opname not in ("EXTENDED_ARG", "TO_BOOL"):
            return None
    return None


def _map(patch, fn, bound):
    pair = getattr(patch, "changes", {}).get(fn)
    if not pair:
        joint = getattr(patch, "joint", None)
        slots = getattr(getattr(joint, "slots", None), "entries", {})
        slot = slots.get((id(fn), "__code__"))
        if slot and slot[0] is fn:
            pair = slot[2:]
    if not pair or pair[1] is not fn.__code__ or pair[0] is pair[1]:
        return dict(points=[], omitted=[dict(reason="NO_PARENT_BODY")])
    old, new = (_definition(c, fn.__qualname__) for c in pair)
    if any(sum(1 for _ in ast.walk(tree)) > 4096 for tree in (old, new)):
        raise Limit
    instructions = list(dis.get_instructions(pair[1]))
    if bound and any(i.opname.startswith(("STORE_", "DELETE_")) and
                     (i.argval == pair[1].co_varnames[0] or
                      isinstance(i.argval, tuple) and pair[1].co_varnames[0] in i.argval)
                     for i in instructions):
        return dict(points=[], omitted=[dict(reason="RECEIVER_REASSIGNED")])
    regions = Regions(old, new, boolean_moves=True)
    points = []
    for site, paths in regions.edits.items():
        for path in paths:
            node = _node_at(new, path)
            item = _operand(node, instructions) if path in regions.moves else _offset(node, instructions)
            if not item and path.endswith(".test"):
                item = _operand(node, instructions)
            if not item:
                regions.skip(path, "AMBIGUOUS_POSITION")
                continue
            if len(points) >= MAX_SLOTS:
                raise Limit
            off, kind = item
            point = dict(path=path, site=site, line=node.lineno, column=node.col_offset,
                         precision=kind, offset=off, count=0)
            if path in regions.moves:
                point["previous_index"] = regions.moves[path]
            if kind == "branch":
                point["edges"] = {}
            points.append(point)
    for omitted in regions.omitted:
        try:
            node = _node_at(new, omitted["path"])
            if node is not None:
                omitted.update(line=node.lineno, column=node.col_offset)
        except (IndexError, AttributeError, TypeError, ValueError):
            pass
    return dict(before=_tree_hash(old), after=_tree_hash(new), points=points,
                coordinate="INSTALLED_BODY", omitted=regions.omitted)


def _metadata(value):
    # Refuse opaque objects, Tensor subclasses and unbounded / nonfinite values.
    # In particular, do not call .item(), .cpu(), repr() or arbitrary properties.
    if value is None or type(value) is bool or type(value) is int and abs(value) < 2**63:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    torch = sys.modules.get("torch")
    if torch is not None and type(value) is vars(torch).get("Tensor"):
        shape = list(value.shape)
        if len(shape) <= 16 and all(type(n) is int and 0 <= n < 2**63 for n in shape):
            return dict(dtype=str(value.dtype), shape=shape)
    raise ValueError


def _record(row, value):
    try:
        snapshot = _metadata(value)
    except (ValueError, TypeError, AttributeError, RuntimeError):
        row["reason"] = "UNSUPPORTED_VALUE"
        return
    for sample in row["samples"]:
        item = sample["value"]
        if type(item) is type(snapshot) and item == snapshot:
            sample["count"] += 1
            break
    else:
        if len(row["samples"]) >= 8:
            row["reason"] = "SAMPLE_LIMIT"
            return
        row["samples"].append(dict(value=snapshot, count=1))
    row["count"] += 1


def _functions(patch, names, body=None):
    from .restored import helper_binding, python_helpers
    for member in getattr(patch, "members", (patch,)):
        if member.site in names:
            method = member.target.method
            if inspect.ismethod(method):
                yield member.site, body(method) if body else method.__func__, id(method.__self__)
            elif type(method) is FunctionType:
                yield member.site, body(method) if body else method, None
    joint = getattr(patch, "joint", None)
    for symbol, module, key, _ in python_helpers(joint):
        if symbol in names:
            yield symbol, helper_binding(joint, module, key)[1], None


class Selection:
    def __init__(self):
        self.events, self.offsets = {}, {}
        self.targets, self.rows, self.templates = {}, {}, {}
        self.by_offset, self.codes = {}, {}

    def add(self, probe, names, args, coverage, monitor):
        for name, fn, receiver in _functions(probe.patch, names, getattr(probe, "body", None) if monitor else None):
            code = fn.__code__
            key = id(code)
            if name in self.rows or (key, receiver) in self.targets:
                raise ValueError("ambiguous Python observation")
            row = self.rows[name] = {}
            self.targets[key, receiver] = name
            self.codes[name] = key
            if args:
                params = code.co_varnames[int(receiver is not None):code.co_argcount + code.co_kwonlyargcount]
                fields = row["arguments"] = {}
                for arg in args:
                    fields[arg] = dict(count=0, samples=[])
                    if arg not in params:
                        fields[arg]["reason"] = "NOT_NAMED_ARGUMENT"
                if not monitor:
                    marker = getattr(probe.patch, "probes", {}).get(fn)
                    if marker and marker.code is code:
                        if not hasattr(marker, "argument_observer"):
                            marker.argument_observer = self.sample
                            probe.stack.callback(delattr, marker, "argument_observer")
                    else:
                        for field in fields.values():
                            field["reason"] = "NO_LOCAL_EVENTS"
            if not coverage:
                continue
            if not monitor:
                row["coverage"] = dict(points=[], omitted=[dict(reason="NO_LOCAL_EVENTS")])
                continue
            if key not in self.templates:
                try:
                    self.templates[key] = _map(probe.patch, fn, receiver is not None)
                except (Limit, AttributeError, KeyError, IndexError, OSError, TypeError,
                        ValueError, SyntaxError, RecursionError):
                    self.templates[key] = dict(points=[], omitted=[dict(reason="UNMAPPED_CHANGE")])
            view = row["coverage"] = deepcopy(self.templates[key])
            for point in view["points"]:
                offset = point["offset"]
                self.offsets.setdefault(key, set()).add(offset)
                self.by_offset.setdefault((name, offset), []).append(point)
                event = sys.monitoring.events
                mask = event.BRANCH if point["precision"] == "branch" else event.INSTRUCTION
                self.events[key] = self.events.get(key, 0) | mask

    def enter(self, key, receiver, frame):
        site = self.targets.get((key, receiver))
        if site is not None:
            self.sample(site, frame)

    def sample(self, site, frame):
        if self.codes[site] != id(frame.f_code):
            return
        for arg, field in self.rows[site].get("arguments", {}).items():
            if "reason" not in field:
                _record(field, frame.f_locals[arg])

    def event(self, key, receiver, offset, destination):
        site = self.targets.get((key, receiver))
        for point in self.by_offset.get((site, offset), ()):
            if ("edges" in point) != (destination is not None):
                continue
            point["count"] += 1
            if destination is not None:
                edges = point["edges"]
                edges[str(destination)] = edges.get(str(destination), 0) + 1

    def details(self, names, proof):
        result = {}
        for name in names:
            if name not in self.rows:
                continue
            row = self.rows[name]
            valid = not proof.get("errors")
            hits = proof["calls"].get(name)
            for field in row.get("arguments", {}).values():
                if not valid or field.get("reason") or field["count"] != hits:
                    field["result"] = "INCOMPLETE" if field["count"] else "NOT_OBSERVED"
                else:
                    field["result"] = "OBSERVED" if hits else "NOT_HIT"
            if "coverage" in row:
                view = row["coverage"]
                points = view["points"]
                if not valid or view["omitted"] or not points:
                    view["result"] = "INCOMPLETE" if points else "NOT_OBSERVED"
                else:
                    view["result"] = "HIT" if any(p["count"] for p in points) else "NOT_HIT"
                view["hit_points"] = sum(bool(point["count"]) for point in points) if valid else None
                view["mapped_points"] = len(points)
                view["missed_points"] = sum(not p["count"] for p in points) if valid else None
                view["unmapped_points"] = len(view["omitted"])
                for point in points:
                    point["result"] = ("HIT" if point["count"] else "NOT_HIT") if valid else "NOT_OBSERVED"
            result[name] = row
        return result

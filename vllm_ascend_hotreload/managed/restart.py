"""Freeze a complete source delta and separate runtime edits from startup dependencies.

Only the trusted controller reads the checkout. Automatic planning includes added,
modified and removed files. Cold boot uses the same bytes as analysis and never imports the
mutable checkout. The application always owns its unchanged installed packages.
"""
import ast
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from .checkout import PACKAGES, _locate
from .planner import Rejected, digest
from .source import _tree_hash, analyze_all, conditional_jit


@dataclass(frozen=True)
class File:
    path: str
    before: bytes
    after: bytes
    operation: str = "modify"

    @property
    def role(self):
        path = self.path.removeprefix("src/")
        root = path.split("/", 1)[0]
        if root in ("docs", "tests", "benchmarks", "release_notes") or path.endswith((".md", ".rst")):
            return "support"
        if root in PACKAGES and path.endswith(".py"):
            return "python"
        if self.path.startswith("hr-ops/") and self.path.endswith(".json"):
            return "extension"
        if path.endswith((".cpp", ".hpp", ".cc", ".c", ".h", ".cu", ".asc", ".so", ".cuh")):
            return "native"
        return "build"

    def manifest(self):
        row = {"path": self.path, "base": sha256(self.before).hexdigest(),
               "target": sha256(self.after).hexdigest()}
        if self.operation != "modify":
            row.update(operation=self.operation)
            row["base" if self.operation == "add" else "target"] = None
        if self.role != "python":
            row["role"] = self.role
        return row


@dataclass(frozen=True)
class Snapshot:
    base_tree: str
    files: tuple[File, ...]

    @property
    def id(self):
        return digest({"tree": self.base_tree, "files": [f.manifest() for f in self.files]})

    def report(self):
        return {"snapshot": self.id, "base_tree": self.base_tree, "files": [f.manifest() for f in self.files]}


def _baseline(workspace, paths):
    """Fetch all immutable preimages in one batch after bounding their total size."""
    from .source import _MAX_SOURCE
    index = workspace._git("ls-tree", "-lz", "--full-tree", workspace.base, "--",
                           *(":(literal)" + path for path in paths))
    entries = {}
    for item in index.split(b"\0"):
        if not item:
            continue
        entry, name = item.split(b"\t", 1)
        mode, kind, oid, size = entry.split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise Rejected("BUILD_REQUIRED", "linked files and submodules require a separate build")
        entries[os.fsdecode(name)] = oid, int(size)
    if not entries:
        return {}
    sizes = [size for _, size in entries.values()]
    if max(sizes) > _MAX_SOURCE or sum(sizes) > 32 * 1024**2:
        raise Rejected("BUILD_REQUIRED", "baseline exceeds the local management budget")
    raw = workspace._git("cat-file", "--batch", stdin=b"".join(oid + b"\n" for oid, _ in entries.values()))
    blobs, pos = {}, 0
    for path, (oid, size) in entries.items():
        head = oid + b" blob " + str(size).encode() + b"\n"
        start, end = pos + len(head), pos + len(head) + size
        if not raw.startswith(head, pos) or raw[end:end+1] != b"\n":
            raise Rejected("GIT_ERROR", "missing or truncated baseline blob")
        blobs[path], pos = raw[start:end], end + 1
    if pos != len(raw):
        raise Rejected("GIT_ERROR", "unexpected data in baseline")
    return blobs


def _read_delta(workspace, names, *, prior=None):
    """Re-read mutable files twice. The baseline is pinned to one Git commit."""
    from .source import _MAX_SOURCE
    paths = [os.fsdecode(n) for n in sorted(set(names))]
    if (len(paths) > 256 or sum(map(len, paths)) > 64000 or any(
            not path or len(path) > 1024 or "\\" in path or any(part in ("", ".", "..", ".git")
            for part in path.split("/")) or not path.isprintable() for path in paths)):
        raise Rejected("BUILD_REQUIRED", "unsupported or oversized worktree inventory")
    if not paths:
        return []
    blobs = (_baseline(workspace, paths) if prior is None else
             {f.path: f.before for f in prior if f.operation != "add"})
    rows, size = [], 0
    for path in paths:
        full = workspace.root / path
        if (not full.is_relative_to(workspace.root) or full.is_symlink()
                or full.resolve() != full or full.exists() and not full.is_file()):
            raise Rejected("INVALID_FILE", f"not a regular file in the enrolled workspace: {path}")
        if path not in blobs and not full.is_file():
            raise Rejected("STALE_WORKSPACE", f"source disappeared during planning: {path}")
        op = "add" if path not in blobs else "modify" if full.is_file() else "delete"
        old = blobs.get(path, b"")
        new = b""
        if op != "delete":
            with full.open("rb") as stream:
                new = stream.read(_MAX_SOURCE + 1)
        size += len(old) + len(new)
        if max(len(old), len(new)) > _MAX_SOURCE or size > 32 * 1024**2:
            raise Rejected("BUILD_REQUIRED", "source snapshot exceeds the local management budget")
        rows.append(File(path, old, new, op))
    return rows


def freeze(workspace, requested, *, complete=False):
    """Never fall back to a selected file when a full-tree request fails."""
    changed, unknown = workspace._inventory(requested)
    if unknown and not complete:
        raise Rejected("UNTRACKED_SOURCE", "track new files in a separate release or remove them from the checkout")
    if len(changed) > 32 and not complete:
        raise Rejected("WORKTREE_BUDGET", "automatic inventory exceeded 32 changed files")
    rows = (_read_delta(workspace, changed + unknown) if complete else
            [File(*workspace._snapshot(changed, unknown, os.fsdecode(p))) for p in sorted(changed)])
    seen = set()
    for row in rows:
        path = row.path
        package = path.removeprefix("src/")
        if row.role != "python":
            if complete and not (row.role == "build" and path.endswith(".py")):
                continue
            raise Rejected("BUILD_REQUIRED", f"outside the installed vllm or vllm_ascend package: {path}")
        if not all(part.isidentifier() for part in package[:-3].split("/")):
            raise Rejected("INVALID_FILE", f"invalid import path: {path}")
        if package in seen:
            raise Rejected("AMBIGUOUS_SOURCE", "duplicate installed module path")
        seen.add(package)
        try:
            compile(row.after, row.path, "exec", dont_inherit=True)
        except (ValueError, SyntaxError, RecursionError) as exc:
            raise Rejected("INVALID_SOURCE", f"cannot compile {path} at line {getattr(exc, 'lineno', '?')}") from exc
    tree = workspace._git("rev-parse", "--verify", workspace.base + "^{tree}").decode().strip()
    snapshot = Snapshot(tree, tuple(rows))
    # Detect a concurrent editor or checkout switch before issuing any grants.
    if workspace._inventory(requested) != (changed, unknown) or (
            _read_delta(workspace, changed + unknown, prior=rows) != rows if complete else any(
                workspace._snapshot(changed, unknown, f.path)[2] != f.after for f in rows)):
        raise Rejected("STALE_WORKSPACE", "the working tree changed while it was being read")
    return snapshot


class NeedsRebuild(Rejected):
    def __init__(self, snapshot, items):
        super().__init__("PLAN_UNRESOLVED", "automatic planning did not establish an update route")
        self.report = {**snapshot.report(), "strategy": "unresolved", "blockers": items}


_STARTUP = {"<module>", "__init__", "__new__", "__post_init__", "init_device", "load_model",
            "initialize_cache", "initialize_kv_cache", "initialize_from_config", "compile_or_warm_up_model",
            "load_weights", "process_weights_after_loading"}
# These are lifecycle boundaries for reachability, not editable sites. A helper
# called by both a step and a graph inherits the stronger obligation.
_GRAPH = {"forward", "capture_model", "_capture_stream", "capture_graph", "capture_graphs"}
_STEP = {"execute_model", "sample_tokens", "sample", "step", "process_inputs", "process_outputs", "schedule"}


def _methods(tree):
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    result = {n.name: n for n in tree.body if isinstance(n, functions)}
    result.update({fn.name: fn for node in tree.body if conditional_jit(node) for fn in node.body})
    result.update({cls.name + "." + method.name: method for cls in tree.body if isinstance(cls, ast.ClassDef)
                   for method in cls.body if isinstance(method, functions)})
    return result


def _eager_expressions(nodes):
    """Expressions evaluated at import, including class bodies and default arguments."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from node.decorator_list
            yield node.args
        elif conditional_jit(node):
            yield node.test
            yield from _eager_expressions(node.body)
        elif isinstance(node, ast.ClassDef):
            yield from node.decorator_list
            yield from node.bases
            yield from node.keywords
            yield from _eager_expressions(node.body)
        else:
            yield node


def _startup_edges(tree):
    """Conservative same-module dispatch, including inherited constructors and bound aliases."""
    methods = _methods(tree)
    related = {n.name: {n.name} for n in tree.body if isinstance(n, ast.ClassDef)}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for base in cls.bases:
            if isinstance(base, ast.Name) and base.id in related:
                related[base.id].add(cls.name)
                related[cls.name].add(base.id)
    for name, group in related.items():
        pending = list(group)
        for owner in pending:
            extra = related[owner] - group
            group.update(extra)
            pending.extend(extra)

    def local(node):
        return isinstance(node, ast.Name) and node.id in ("self", "cls")

    # Saving self.forward does not evaluate its body. Calling the saved alias does.
    aliases, saved, functions = {}, set(), {k for k in methods if "." not in k}
    for key, method in methods.items():
        cls = key.split(".")[0]
        for assignment in ast.walk(method):
            if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
                continue
            target, value = assignment.targets[0], assignment.value
            if (cls in related and isinstance(target, ast.Attribute) and local(target.value)
                    and isinstance(value, ast.Attribute) and local(value.value)
                    and any(c + "." + value.attr in methods for c in related[cls])):
                aliases.setdefault((cls, target.attr), set()).add(value.attr)
                saved.add(value)
    edges = {}
    bodies = {k: fn.body for k, fn in methods.items()}
    bodies["<module>"] = list(_eager_expressions(tree.body))
    for key, body in bodies.items():
        cls = key.split(".")[0]
        reads = set()
        for node in (x for stmt in body for x in ast.walk(stmt)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
                reads.add(node.func.id)
            if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load) or node in saved:
                continue
            owner = node.value
            if cls in related and (local(owner) or (isinstance(owner, ast.Call)
                                   and isinstance(owner.func, ast.Name) and owner.func.id == "super")):
                names = related[cls]
            elif isinstance(owner, ast.Name) and owner.id in related:
                names = {owner.id}
            else:
                continue
            attributes = {node.attr}
            for name in names:
                attributes.update(aliases.get((name, node.attr), ()))
            reads.update(name + "." + attr for name in names for attr in attributes if name + "." + attr in methods)
        edges[key] = sorted(reads)
    return edges


def call_paths(edges, roots):
    """One shortest dependency chain per definition. Cycles are visited only once."""
    paths = {k: [k] for k in sorted(edges) if k.rsplit(".", 1)[-1] in roots}
    queue = list(paths)
    for key in queue:
        for target in edges.get(key, ()):
            if target not in paths:
                paths[target] = paths[key] + [target]
                queue.append(target)
    return paths


def _alias_bindings(dest, expr, origin, bindings, root):
    if isinstance(dest, ast.Name):
        bindings.append((dest.id, root(expr)[0], origin))
    elif isinstance(dest, (ast.Tuple, ast.List)):
        values = (expr.elts if isinstance(expr, (ast.Tuple, ast.List)) and len(expr.elts) == len(dest.elts)
                  else [expr] * len(dest.elts))
        for item, value in zip(dest.elts, values):
            _alias_bindings(item, value, origin, bindings, root)


def _borrowed_writes(node):
    """Conservative check for newly introduced writes through local storage aliases.

    This is an admission rule for trusted edits, not a proof of Python purity.
    CPU mirror adapters retain their own specialized numpy ownership checks.
    """
    views = {"detach", "view", "view_as", "as_strided", "narrow", "select", "expand",
             "transpose", "reshape", "reshape_as", "permute", "unflatten", "flatten",
             "squeeze", "unsqueeze", "contiguous", "to", "float", "half", "bfloat16",
             "parameters", "named_parameters", "buffers", "named_buffers", "get_parameter", "get_buffer",
             "get_submodule", "named_modules", "modules", "storage", "untyped_storage", "state_dict",
             "numpy", "view_as_real", "swapaxes", "unbind", "split", "chunk", "values", "items"}
    changes = {"append", "extend", "insert", "clear", "discard", "remove", "pop", "add",
               "setdefault", "update", "__setitem__", "__setattr__", "__delattr__"}
    state_changes = {"load_state_dict", "register_parameter", "register_buffer", "reset_parameters", "train",
                     "eval", "zero_grad", "add_module", "set_submodule"}
    aliases = {"self": {"self"}, "cls": {"cls"}}

    def root(expr):
        view = False
        while True:
            if isinstance(expr, (ast.Attribute, ast.Subscript)):
                expr = expr.value
            elif (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                  and expr.func.attr in views):
                expr, view = expr.func.value, True
            elif (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.args
                  and expr.func.id in ("getattr", "next", "iter", "enumerate", "list", "tuple", "vars")):
                expr, view = expr.args[0], True
            else:
                return (expr.id if isinstance(expr, ast.Name) else None), view

    bindings, writes = [], []

    for part in ast.walk(node):
        if isinstance(part, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = part.targets if isinstance(part, ast.Assign) else (part.target,)
            for dest in targets:
                _alias_bindings(dest, part.value, ast.dump(part), bindings, root)
        if isinstance(part, (ast.For, ast.comprehension)):
            _alias_bindings(part.target, part.iter, ast.dump(part.iter), bindings, root)
        if isinstance(part, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            for target in ast.walk(part):
                if isinstance(target, ast.Subscript) and isinstance(target.ctx, (ast.Store, ast.Del)):
                    writes.append((part, target, False))
                if isinstance(part, ast.AugAssign) and target is part.target and isinstance(target, ast.Name):
                    writes.append((part, target, True))
        if isinstance(part, ast.Call):
            f = part.func
            if isinstance(f, ast.Attribute) and (f.attr.endswith("_") or f.attr in changes):
                writes.append((part, f.value, False))
            if isinstance(f, ast.Attribute) and f.attr in state_changes:
                writes.append((part, f.value, True))
            # torch.nn.init.zeros_(self.weight), unbound Tensor.copy_ and
            # imported functional variants all mutate their first argument.
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name.endswith("_") and part.args:
                writes.append((part, part.args[0], True))
            for kw in part.keywords:
                if kw.arg == "out":
                    writes.append((part, kw.value, True))
    if not writes:
        return []
    # Record alias origin as well as the mutation. Changing only the source
    # of a retained alias must invalidate the old proof. Bound the analysis.
    for _ in range(32):
        changed = False
        for name, source, statement in bindings:
            if source in aliases:
                paths = aliases.setdefault(name, set())
                old = len(paths)
                paths.update(aliases[source])
                paths.add(statement)
                changed |= len(paths) != old
        if not changed:
            break
    else:
        raise Rejected("PERSISTENT_WRITE", "alias chain exceeds safety budget")
    out = []
    for statement, expr, always in writes:
        name, view = root(expr)
        if name in aliases and (always or view or name not in ("self", "cls")):
            out.append(("alias", tuple(sorted(aliases[name])), ast.dump(statement)))
    return out


def _state_writes(node):
    """Reject changed direct mutations of persistent fields, even in a runtime method."""
    def rooted(expr):
        while isinstance(expr, (ast.Attribute, ast.Subscript)):
            expr = expr.value
        return isinstance(expr, ast.Name) and expr.id in ("self", "cls")

    # SchedulerOutput is produced afresh for this step. Compare the field and
    # operator, while allowing changes to the value computed for this batch.
    outputs = {a.arg for a in (*node.args.args, *node.args.kwonlyargs)
               if isinstance(a.annotation, ast.Name) and a.annotation.id == "SchedulerOutput"}
    outputs.difference_update(n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                              and isinstance(n.ctx, (ast.Store, ast.Del)))
    result = []
    result.extend(_borrowed_writes(node))
    # ast.walk is breadth first. Wrapping an unchanged write in an if block
    # must not reorder it relative to the next write in the source.
    for part in sorted(ast.walk(node), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
        if isinstance(part, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            if (isinstance(part, ast.AugAssign) and isinstance(part.target, ast.Attribute)
                    and isinstance(part.target.value, ast.Name) and part.target.value.id in outputs):
                result.append((ast.dump(part.target), ast.dump(part.op)))
                continue
            if any(isinstance(x, (ast.Attribute, ast.Subscript)) and isinstance(x.ctx, (ast.Store, ast.Del))
                   and (isinstance(x, ast.Attribute) or rooted(x))
                   for x in ast.walk(part)):
                result.append(ast.dump(part))
        elif isinstance(part, ast.Call):
            f = part.func
            if (isinstance(f, ast.Name) and f.id in ("setattr", "delattr")
                    or isinstance(f, ast.Attribute) and rooted(f.value)
                    and (f.attr in {"append", "clear", "discard", "extend", "insert", "pop", "remove",
                                    "update", "setdefault", "add", "__setitem__", "__setattr__", "__delattr__"}
                         or f.attr.endswith("_"))):
                result.append(ast.dump(part))
    return result


def _blocker(f, exc):
    report = {"path": f.path, "code": exc.code, "reason": str(exc)}
    if exc.code == "REQUIRES_RESTART":
        before, after = _methods(ast.parse(f.before)), _methods(ast.parse(f.after))
        report["symbols"] = [k for k in before.keys() & after.keys() if k.split(".")[-1] in _STARTUP
                             and ast.dump(before[k]) != ast.dump(after[k])]
        report["symbols"].sort()
    return report


def _optional_profile(key, path, before, after, graphs):
    """Prove that removing one unchanged optional edge cuts *all* capture paths."""
    if len(path) < 2 or not path[0].endswith(".capture_model"):
        return False
    start, profile = path[:2]
    if (profile != start.rpartition(".")[0] + ".profile_adaptive_verification"
            or start not in before or start not in after or ast.dump(before[start]) != ast.dump(after[start])):
        return False
    for edges in graphs:
        reduced = {**edges, start: [n for n in edges.get(start, ()) if n != profile]}
        if key in call_paths(reduced, _GRAPH):
            return False
    return True


def _probe_thresholds(module, old, new):
    """Suggest extra canaries. Only an actual launch can establish a dispatch decision."""
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript) for n in ast.walk(new)):
        return []
    # analyze_all established that module initialization has not changed.
    literals = {s.targets[0].id: s.value.value for s in module.body
                if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                and isinstance(s.value, ast.Constant)}

    def bounds(fn):
        values = {}
        # Convert a comparison to the first integer on the other side of
        # its boundary. This also covers chains such as 9 < rows < 13.
        flipped = {ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE, ast.Eq: ast.Eq}
        for n in ast.walk(fn):
            if not isinstance(n, ast.Compare):
                continue
            for lhs, op, rhs in zip([n.left, *n.comparators], n.ops, n.comparators):
                kind = type(op)
                if kind not in flipped:
                    continue
                if isinstance(lhs, ast.Constant) or isinstance(lhs, ast.Name) and lhs.id in literals:
                    lhs, kind, rhs = rhs, flipped[kind], lhs
                value = literals.get(rhs.id) if isinstance(rhs, ast.Name) else getattr(rhs, "value", None)
                if isinstance(lhs, ast.Name) and type(value) is int and 0 < value < 2**31:
                    boundary = value + int(kind in (ast.LtE, ast.Gt))
                    values.setdefault((lhs.id, kind), set()).add(boundary)
        return values

    previous, current = bounds(old), bounds(new)
    replaced = {n for k in previous.keys() & current.keys() for n in previous[k] ^ current[k]}
    # A newly added branch is a cheap first guess. Do not turn arbitrary
    # constants into test traffic or exceed the bounded verification set.
    added = {n for k in current.keys() - previous.keys() for n in current[k] if 1 < n <= 2048}
    return sorted(replaced | added)


def analyze(snapshot, *, allow_triton=False, restore=frozenset()):
    edits, blockers = [], []
    for f in snapshot.files:
        if f.role == "support":
            continue
        if f.role == "extension":
            blockers.append({"path": f.path, "code": "EXTENSION_IMPORT_REQUIRED"})
            continue
        if f.role in ("native", "build") and not f.path.endswith(".py"):
            blockers.append({"path": f.path, "code": "NATIVE_PACKAGE_REQUIRED" if f.role == "native" else
                             "BUILD_REQUIRED"})
            continue
        if f.operation != "modify":
            blockers.append({"path": f.path, "code": "MODULE_" + f.operation.upper()})
            continue
        try:
            changes = analyze_all(f.path, f.before, f.after, complete=True, restore=restore)
        except Rejected as exc:
            blockers.append(_blocker(f, exc))
            continue
        old = ast.parse(f.before)
        new = ast.parse(f.after)
        original, edited = _startup_edges(old), _startup_edges(new)
        impact = {kind: {**call_paths(original, roots), **call_paths(edited, roots)}
                  for kind, roots in (("startup", _STARTUP), ("graph", _GRAPH), ("step", _STEP))}
        before, after = _methods(old), _methods(new)
        changed = {edit.qualname for edit in changes}
        from .executors import executor_method
        specializations = set()
        if allow_triton and any(edit.kind == "python" for edit in changes):
            from .changes import changed_launches
            specializations = {name for name, _ in changed_launches(old, before, new, after, changed)}
        for edit in changes:
            key = edit.qualname
            item = {"path": f.path, "symbol": key}
            if edit.kind == "triton" and allow_triton and key not in impact["startup"]:
                edits.append((edit, f.manifest()))
            elif edit.kind != "python":
                blockers.append({**item, "code": "NON_PYTHON_DEFINITION"})
            elif key.count(".") > 1 or key not in before or key not in after:
                blockers.append({**item, "code": "NESTED_OWNER"})
            elif executor_method(before, key):
                blockers.append({**item, "code": "EXECUTOR_REBUILD_REQUIRED"})
            elif key in impact["startup"]:
                blockers.append({**item, "code": "INITIALIZER_DEPENDENCY", "chain": impact["startup"][key]})
            elif ast.get_docstring(before[key], clean=False) != ast.get_docstring(after[key], clean=False):
                blockers.append({**item, "code": "METHOD_METADATA"})
            elif _state_writes(before[key]) != _state_writes(after[key]):
                blockers.append({**item, "code": "PERSISTENT_WRITE"})
            elif key in specializations:
                blockers.append({**item, "code": "MIXED_JIT_SCOPE"})
            else:
                dependencies = {kind: paths[key] for kind, paths in impact.items() if key in paths}
                if _optional_profile(key, dependencies.get("graph", []), before, after, (original, edited)):
                    dependencies["optional_profile"] = dependencies["graph"][0]
                thresholds = _probe_thresholds(old, before[key], after[key])
                # A helper may be called from an unchanged model method that
                # the engine dispatches directly, outside the known roots.
                # This is only a hint. The Worker verifies the old method,
                # its concrete owners and the live call to the same function.
                callers = {}
                if "." not in key and not dependencies:
                    callers = {caller: _tree_hash(before[caller]) for caller, refs in original.items()
                               if "." in caller and caller not in changed and key in refs
                               and key in edited.get(caller, ())}
                edits.append((edit, {**f.manifest(), "dependencies": dependencies,
                                     **({"caller_bodies": callers} if callers else {}),
                                     **({"thresholds": thresholds} if thresholds else {})}))
    # A complete plan has at least one distinct receiver per definition.
    # Bound discovery before RPC, then check the actual paths and signed bytes.
    from ..live.family import MAX_DEFINITION_RECEIVERS
    if len(edits) > MAX_DEFINITION_RECEIVERS:
        blockers.append({"code": "RECEIVER_BUDGET", "definitions": len(edits)})
    if len(edits) > 1 and any(edit.kind == "triton" for edit, _ in edits):
        blockers.append({"code": "MIXED_JIT_SCOPE", "reason": "the launchers require one joint update"})
    if blockers:
        raise NeedsRebuild(snapshot, blockers)
    return edits


def materialize(snapshot, dest, *, workspace=None):
    """Overlay changed Python files on an independent, regular installed package.

    Mirror the paths to the edits. Link unchanged siblings to their installed
    locations, including the backend's compiled extension modules. In particular
    never inherit a directory's bytecode cache for a changed file.
    """
    if not snapshot.files:
        raise Rejected("NO_SOURCE_CHANGE", "a cold target requires a non-empty source delta")
    roots, changed = {}, {}
    extensions = any(f.role == "extension" for f in snapshot.files)
    if extensions:
        from .extensions import checked_image, manifests, suffix
        if workspace is None:
            raise Rejected("NATIVE_NOT_ENROLLED", "cold extension needs a trusted build directory")
        for name, row in manifests(snapshot).items():
            changed[Path(name + suffix(row))] = checked_image(workspace, row)
            if "program" in row:
                from ..live.cold_program import stub
                changed[Path(name + ".py")] = stub(row)
    for row in snapshot.files:
        if row.role in ("support", "extension") or row.role == "native" and extensions:
            continue
        if row.role != "python":
            raise Rejected("BUILD_REQUIRED", f"an installed build is needed for {row.path}")
        rel = Path(row.path.removeprefix("src/"))
        name = rel.parts[0]
        if name not in roots:
            roots[name] = _locate(name)
        root = roots[name]
        src = root.joinpath(*rel.parts[1:])
        correct = (not src.exists() if row.operation == "add" else
                   src.is_file() and src.read_bytes() == row.before)
        if not src.is_relative_to(root) or src.resolve() != src or not correct:
            raise Rejected("BASELINE_MISMATCH", f"installed source differs at {row.path}")
        changed[rel] = None if row.operation == "delete" else row.after
    if not roots:
        raise Rejected("NO_SOURCE_CHANGE", "no runtime files to boot")

    def mirror(src, rel):
        out = dest / rel
        out.mkdir(mode=0o700)
        for entry in src.iterdir():
            if entry.name == "__pycache__" or entry.name.endswith((".pyc", ".pyo")):
                continue
            key = rel / entry.name
            if key in changed:
                if changed[key] is not None:
                    (dest / key).write_bytes(changed[key])
            elif any(k.is_relative_to(key) for k in changed):
                mirror(entry, key)
            else:
                (dest / key).symlink_to(entry, target_is_directory=entry.is_dir())

    dest.mkdir(mode=0o700)
    for name, src in roots.items():
        mirror(src, Path(name))
    for rel, frozen in changed.items():
        target = dest / rel
        if frozen is not None and not target.exists():
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if target.resolve() != target:
                raise Rejected("INVALID_FILE", "cannot create a module through a linked directory")
            with target.open("xb") as stream:
                stream.write(frozen)
        if target.exists() != (frozen is not None) or frozen is not None and target.read_bytes() != frozen:
            raise Rejected("STALE_WORKSPACE", "could not reproduce cold target")
    return dest

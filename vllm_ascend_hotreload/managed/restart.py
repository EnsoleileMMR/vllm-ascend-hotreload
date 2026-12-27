"""Freeze a complete source delta and separate runtime edits from startup dependencies.

Only the trusted controller reads the checkout. A snapshot includes every changed
tracked file. Cold boot uses the same bytes as analysis and never imports the
mutable checkout. The application always owns its unchanged installed packages.
"""
import ast
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from .checkout import PACKAGES, _locate
from .planner import Rejected, digest
from .source import analyze_all


@dataclass(frozen=True)
class File:
    path: str
    before: bytes
    after: bytes

    def manifest(self):
        return {"path": self.path, "base": sha256(self.before).hexdigest(),
                "target": sha256(self.after).hexdigest()}


@dataclass(frozen=True)
class Snapshot:
    base_tree: str
    files: tuple[File, ...]

    @property
    def id(self):
        return digest({"tree": self.base_tree, "files": [f.manifest() for f in self.files]})

    def report(self):
        return {"snapshot": self.id, "base_tree": self.base_tree, "files": [f.manifest() for f in self.files]}


def freeze(workspace, requested):
    """Never fall back to a selected file when a full-tree request fails."""
    changed, unknown = workspace._inventory(requested)
    if unknown:
        raise Rejected("UNTRACKED_SOURCE", "track new files in a separate release or remove them from the checkout")
    if len(changed) > 32:
        raise Rejected("COLD_START_REQUIRED", "more than 32 changed files require a separate build")
    files = []
    seen = set()
    for name in sorted(changed):
        path = os.fsdecode(name)
        package = path.removeprefix("src/")
        if not path.endswith(".py") or package.split("/")[0] not in PACKAGES:
            raise Rejected("BUILD_REQUIRED", "the complete delta must contain only tracked vllm or vllm_ascend Python")
        if package in seen:
            raise Rejected("AMBIGUOUS_SOURCE", "duplicate installed module path")
        seen.add(package)
        row = File(*workspace._snapshot(changed, unknown, path))
        try:
            compile(row.after, row.path, "exec", dont_inherit=True)
        except (ValueError, SyntaxError, RecursionError) as exc:
            raise Rejected("INVALID_SOURCE", f"cannot compile {path} at line {getattr(exc, 'lineno', '?')}") from exc
        files.append(row)
    tree = workspace._git("rev-parse", "--verify", workspace.base + "^{tree}").decode().strip()
    snapshot = Snapshot(tree, tuple(files))
    # Detect a concurrent editor or checkout switch before issuing any grants.
    if workspace._inventory(requested) != (changed, unknown) or any(
            workspace._snapshot(changed, unknown, f.path)[2] != f.after for f in files):
        raise Rejected("STALE_WORKSPACE", "the working tree changed while it was being read")
    return snapshot


class NeedsRebuild(Rejected):
    def __init__(self, snapshot, items):
        super().__init__("COLD_START_REQUIRED", "cannot reproduce the complete edit in place")
        self.report = {**snapshot.report(), "strategy": "fresh_process", "blockers": items,
                       "next_action": "serve --boot-worktree DIR"}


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
    result.update({cls.name + "." + method.name: method for cls in tree.body if isinstance(cls, ast.ClassDef)
                   for method in cls.body if isinstance(method, functions)})
    return result


def _eager_expressions(nodes):
    """Expressions evaluated at import, including class bodies and default arguments."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from node.decorator_list
            yield node.args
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


def _state_writes(node):
    """Reject changed direct mutations of persistent fields, even in a runtime method."""
    def rooted(expr):
        while isinstance(expr, (ast.Attribute, ast.Subscript)):
            expr = expr.value
        return isinstance(expr, ast.Name) and expr.id in ("self", "cls")

    result = []
    for part in ast.walk(node):
        if isinstance(part, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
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


def analyze(snapshot, *, allow_triton=False):
    edits, blockers = [], []
    for f in snapshot.files:
        try:
            changes = analyze_all(f.path, f.before, f.after, complete=True)
        except Rejected as exc:
            blockers.append(_blocker(f, exc))
            continue
        old = ast.parse(f.before)
        new = ast.parse(f.after)
        original, edited = _startup_edges(old), _startup_edges(new)
        impact = {kind: {**call_paths(original, roots), **call_paths(edited, roots)}
                  for kind, roots in (("startup", _STARTUP), ("graph", _GRAPH), ("step", _STEP))}
        before, after = _methods(old), _methods(new)
        for edit in changes:
            key = edit.qualname
            item = {"path": f.path, "symbol": key}
            if edit.kind == "triton" and allow_triton and key not in impact["startup"]:
                edits.append((edit, f.manifest()))
            elif edit.kind != "python":
                blockers.append({**item, "code": "NON_PYTHON_DEFINITION"})
            elif key.count(".") > 1 or key not in before or key not in after:
                blockers.append({**item, "code": "NESTED_OWNER"})
            elif key in impact["startup"]:
                blockers.append({**item, "code": "INITIALIZER_DEPENDENCY", "chain": impact["startup"][key]})
            elif ast.get_docstring(before[key], clean=False) != ast.get_docstring(after[key], clean=False):
                blockers.append({**item, "code": "METHOD_METADATA"})
            elif _state_writes(before[key]) != _state_writes(after[key]):
                blockers.append({**item, "code": "PERSISTENT_WRITE"})
            else:
                dependencies = {kind: paths[key] for kind, paths in impact.items() if key in paths}
                edits.append((edit, {**f.manifest(), "dependencies": dependencies}))
    if len(edits) > 8:
        blockers.append({"code": "TOO_MANY_DEFINITIONS"})
    if len(edits) > 1 and any(edit.kind == "triton" for edit, _ in edits):
        blockers.append({"code": "MIXED_JIT_SCOPE", "reason": "isolate one JIT edit before running a trial"})
    if blockers:
        raise NeedsRebuild(snapshot, blockers)
    return edits


def materialize(snapshot, dest):
    """Overlay changed Python files on an independent, regular installed package.

    Mirror the paths to the edits. Link unchanged siblings to their installed
    locations, including the backend's compiled extension modules. In particular
    never inherit a directory's bytecode cache for a changed file.
    """
    if not snapshot.files:
        raise Rejected("NO_SOURCE_CHANGE", "a cold target requires a non-empty source delta")
    roots, changed = {}, {}
    for row in snapshot.files:
        rel = Path(row.path.removeprefix("src/"))
        name = rel.parts[0]
        if name not in roots:
            roots[name] = _locate(name)
        root = roots[name]
        src = root.joinpath(*rel.parts[1:])
        if (not src.is_file() or src.resolve() != src or src.read_bytes() != row.before
                or not src.is_relative_to(root)):
            raise Rejected("BASELINE_MISMATCH", f"installed source differs at {row.path}")
        changed[rel] = row.after

    def mirror(src, rel):
        out = dest / rel
        out.mkdir(mode=0o700)
        for entry in src.iterdir():
            if entry.name == "__pycache__" or entry.name.endswith((".pyc", ".pyo")):
                continue
            key = rel / entry.name
            if key in changed:
                (dest / key).write_bytes(changed[key])
            elif any(k.is_relative_to(key) for k in changed):
                mirror(entry, key)
            else:
                (dest / key).symlink_to(entry, target_is_directory=entry.is_dir())

    dest.mkdir(mode=0o700)
    for name, src in roots.items():
        mirror(src, Path(name))
    for rel, frozen in changed.items():
        if (dest / rel).read_bytes() != frozen:
            raise Rejected("STALE_WORKSPACE", "could not reproduce cold target")
    return dest

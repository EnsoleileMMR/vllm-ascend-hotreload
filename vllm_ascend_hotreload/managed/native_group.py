"""Compose independent pybind build units into one frozen call-graph update.

Do not combine their object files: each unit owns its PyInit entry, ABI and
cache key. Shared edited headers are visible in every unit, including when
one project includes a sibling's configuration. There is no live state here.
"""
from dataclasses import replace
from pathlib import PurePosixPath

from . import ascend_build, extensions
from .planner import Rejected, digest


def prepare(builder, snapshot, files, *, allow_callers=True, measurements=None):
    """Group disjoint, self-contained extensions; never guess ambiguous ownership."""
    from .native_build import _auto_target, _local_header

    roots = [PurePosixPath(f.path).parent for f in files
             if f.path.endswith((".cpp", ".cc")) and ascend_build._MODULE.search(f.after)]
    if len(roots) < 2:
        return
    if (len(roots) > 8 or len(set(roots)) != len(roots)
            or any(parent in roots for root in roots for parent in root.parents)):
        raise Rejected("NATIVE_CALLER_REQUIRED", "use separate sibling directories for independent extensions")

    units = {root: [] for root in roots}
    for f in files:
        if _local_header(f.path):
            continue
        owners = [root for root in roots if root in PurePosixPath(f.path).parents]
        if len(owners) != 1:
            raise Rejected("NATIVE_PACKAGE_REQUIRED", "ambiguous extension ownership: " + f.path)
        units[owners[0]].append(f.path)

    # Reject a bad import or conflicting name before spending a compile.
    tasks = {}
    for paths in units.values():
        sub = replace(snapshot, files=tuple(f for f in snapshot.files
                     if f.role != "native" or _local_header(f.path) or f.path in paths))
        name = _auto_target(sub.files)
        if not name or name in tasks:
            raise Rejected("NATIVE_CALLER_REQUIRED", "expected distinct imported native modules")
        tasks[name] = sub

    roots, linked = {}, {}
    for name, job in sorted(tasks.items()):
        built, root = builder.prepare(job, allow_callers=allow_callers, measurements=measurements)
        if root is None or set(extensions.manifests(built)) != {name}:
            raise Rejected("ARTIFACT_MISMATCH", "expected one signed build per extension")
        roots[name] = root
        for f in built.files[len(job.files):]:
            if f != linked.setdefault(f.path, f):
                raise Rejected("ARTIFACT_MISMATCH", f.path)
    extra = tuple(linked.values())
    full = replace(snapshot, files=(*snapshot.files, *extra))
    if (len(full.files) > 256 or sum(f.role == "native" for f in extra) > 128
            or sum(len(f.before) + len(f.after) for f in full.files) > 32 * 1024**2):
        raise Rejected("DEPENDENCY_BUDGET", "combined native build exceeds the source budget")
    extensions.manifests(full)
    return full, roots


def receipt(builder, snapshot, linked, roots):
    headers = sorted((f.manifest() for f in linked.files[len(snapshot.files):] if f.role == "native"),
                     key=lambda f: f["path"])
    by_name = extensions.manifests(linked)
    units = {}
    for name, root in roots.items():
        inputs = by_name[name]["inputs"]
        units[name] = {"key": root.name, "linked": [h for h in headers if h["path"] in inputs]}
    return {"recipe_sha256": builder.recipe, "units": units, "key": digest(units)}


def verified(source, build):
    """Each module must independently authenticate and their union must be exact."""
    from .native_build import verified_build, _local_header, _native_path

    units = build["units"]
    images = source.get("artifacts")
    if (set(build) != {"recipe_sha256", "units", "key"} or not isinstance(units, dict)
            or not 2 <= len(units) <= 8 or not all(extensions._name(k) for k in units)
            or not extensions._sha(build["recipe_sha256"]) or not isinstance(images, dict)
            or not all(isinstance(row, dict) and extensions._name(row.get("module")) for row in images.values())
            or set(units) != {row["module"] for row in images.values()}):
        return False
    files = source.get("files")
    if not isinstance(files, list) or not all(isinstance(f, dict) and isinstance(f.get("path"), str) for f in files):
        return False
    edited = {f["path"]: f for f in files if f.get("role") == "native"}
    if (not edited or len({f["path"] for f in files}) != len(files)
            or not all(_native_path(p) and extensions._sha(f.get("target")) for p, f in edited.items())):
        return False
    headers = {p for p in edited if _local_header(p)}
    seen, frozen = set(), {}
    for name, unit in units.items():
        if (not isinstance(unit, dict) or set(unit) != {"key", "linked"}
                or not isinstance(unit["linked"], list) or not extensions._sha(unit["key"])):
            return False
        group = {k: row for k, row in images.items() if row["module"] == name}
        inputs = next(iter(group.values())).get("inputs")
        if not isinstance(inputs, dict) or not headers <= inputs.keys():
            return False
        paths = (edited.keys() & inputs.keys()) - headers
        if not paths or seen & paths:
            return False
        seen.update(paths)
        sub = {"recipe_sha256": build["recipe_sha256"], "module": name, **unit}
        if not verified_build({"files": [edited[p] for p in paths | headers], "native_build": sub,
                               "artifacts": group}):
            return False
        for f in unit["linked"]:
            if f["path"] in edited or frozen.setdefault(f["path"], f) != f:
                return False
    return seen | headers == edited.keys() and len(frozen) <= 128 and build["key"] == digest(units)

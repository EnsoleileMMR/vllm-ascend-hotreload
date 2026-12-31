"""Resolve an explicit return to Git content through the normal live-owner planner."""
from ..managed.restart import _baseline, File, Snapshot
from .protocol import require


def union(workspace, logical, old):
    require(old["base_tree"] == logical.base_tree, "different startup sources", "RESTART_REQUIRED")
    prior = {(m["path"], m["qualname"]) for m in old["definitions"]}
    names = {m["module"]+"."+m["qualname"] for m in old["definitions"]}
    paths = {p for p, _ in prior}
    paths.update(old.get("reconciled_files", ()))
    for item in old.get("changes", ()):
        if item["operation"] not in ("observe", "rebuild", "rebind"):
            require(item["operation"] == "modify" and item["kind"] in ("constant", "python", "triton"),
                    "changed registration has no reversible online owner", "RESTART_REQUIRED")
            names.add(item["symbol"])
    paths.update(f["path"] for f in old["files"] if f["path"].endswith(".py"))
    expanded = {f.path: f for f in logical.files}
    missing = sorted(paths - expanded.keys())
    if missing:
        base = _baseline(workspace, missing)
        require(set(base) == set(missing), "unknown base owner", "RESTART_REQUIRED")
        expanded.update({k: File(k, b, b) for k, b in base.items()})
    # These identical before/after bodies are actions, not logical file edits. All normal
    # reachability, active identity, dependency and cross-rank checks still run.
    return (Snapshot(logical.base_tree, tuple(expanded[k] for k in sorted(expanded))),
            frozenset(prior), frozenset(names))

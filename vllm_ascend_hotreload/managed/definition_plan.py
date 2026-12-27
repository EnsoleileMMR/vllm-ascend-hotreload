"""Plan a complete Python revision across all matching Worker receivers."""
import asyncio

from .planner import Rejected
from .restart import NeedsRebuild, analyze, freeze
from .source_plan import _ForwardGroup


async def resolve(workspace, msg, revision, lookup, *, approval=None, current=None):
    from ..live.family import definition_site
    if workspace is None:
        raise Rejected("WORKSPACE_NOT_ENROLLED", "start the service with --workspace DIR")
    snapshot = await asyncio.to_thread(freeze, workspace, msg["worktree"])
    if current:
        # The imported bytecode is now deliberately different from Git HEAD.
        # Resolve the active revision before inspecting V1 descriptors or treating
        # a clean checkout as a no-op. A clean tree cannot retract a publication.
        previous = current.get("source") or {}
        if previous.get("scope") in ("complete_worktree", "triton_worktree") and previous["snapshot"] == snapshot.id:
            return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id,
                    "reason": "the complete snapshot is already published"}
        error = Rejected("ACTIVE_REVISION", "restore the prior revision before replacing the complete source tree")
        error.report = {**snapshot.report(), "active_snapshot": previous.get("snapshot"),
                        "next_action": {"action": "rollback", "to": current["base_revision"],
                                        "expected_revision": revision}}
        raise error
    edits = await asyncio.to_thread(analyze, snapshot, allow_triton=bool(msg.get("auto_resolve") and not approval))
    if not edits:
        return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id}
    if len(edits) == 1 and edits[0][0].kind == "triton":
        from .source_plan import bind_edits
        result = await bind_edits(workspace, {}, [edits[0][0]], 0, lookup)
        if result["code"] == "OK":
            result["source"].update(snapshot.report(), scope="triton_worktree", strategy="rebuild_jit",
                                    excluded_files=0)
        return result
    blocked, methods, members, targets, bindings = [], [], [], set(), []
    for edit, file in edits:
        identity = {**edit.identity(), "file_hash": file["base"], "dependencies": file["dependencies"]}
        row = await lookup({"identity": identity, "checkout": str(workspace.root)})
        if row["code"] != "OK":
            return {**row, "source": edit.summary()}
        paths = tuple(sorted(row["matches"]))
        processes = row.get("processes", [])
        foreign = any(p["role"] != "worker" and (p["receivers"] or p["references"]
                      or p.get("module_function") or p.get("incomplete")) for p in processes)
        if foreign or not paths or not all(p.startswith(("model.", "runner.", "worker.")) for p in paths):
            blocked.append({"path": edit.path, "symbol": edit.qualname, "code": "NO_COMPLETE_WORKER_SCOPE",
                            "diagnostics": ([{"reason": "NON_WORKER_DEPENDENCY"}] if foreign else [])
                                           + row.get("diagnostics", []), "processes": processes})
            continue
        if targets.intersection(paths):
            raise Rejected("OVERLAPPING_TARGETS", "a receiver belongs to more than one definition")
        targets.update(paths)
        methods.append(f"    ({paths!r}, method_factory({identity!r}, {edit.source!r})),")
        guards = tuple(p["guard"] for p in processes if p["role"] == "worker")
        bindings.append((identity, paths, guards))
        members.append({**edit.summary(), "matched_sites": len(paths), "receivers": list(paths),
                        "dependencies": file["dependencies"], "processes": processes})
    if blocked:
        raise NeedsRebuild(snapshot, blocked)
    paths = sorted(targets)
    pin = None
    if approval:
        from .restart_reference import authorized
        pin = await asyncio.to_thread(authorized, approval, snapshot.id, paths)
    try:
        site = definition_site(paths, snapshot.id, pin)
    except ValueError as exc:
        raise NeedsRebuild(snapshot, [{"code": "INVALID_SCOPE", "reason": str(exc)}]) from exc
    payload = "\n".join([
        "from vllm_ascend_hotreload.managed.source import method_factory",
        f"__rsi_snapshot__ = {snapshot.id!r}",
        f"__rsi_bindings__ = {tuple(bindings)!r}",
        "__rsi_methods__ = (", *methods, ")",
        "def replace(original, *args, **kwargs):",
        "    raise RuntimeError('definition scope requires full Worker preparation')", "",
    ]).encode()
    if len(payload) > 256 * 1024:
        raise NeedsRebuild(snapshot, [{"code": "PACKAGE_TOO_LARGE"}])
    spec = {"kind": "python", "site": site, "variant": workspace.publish(_ForwardGroup(payload), site),
            "targets": paths}
    source = {**snapshot.report(), "base_commit": workspace.base, "scope": "complete_worktree",
              "strategy": "swap_definition", "definitions": members, "excluded_files": 0,
              "validation": "unchanged_baseline"}
    if pin:
        source.update(validation="cold_target", approved_pin=pin)
    return {"code": "OK", "spec": spec, "source": source}

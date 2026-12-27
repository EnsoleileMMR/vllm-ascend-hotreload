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
        if previous.get("scope") == "complete_worktree" and previous["snapshot"] == snapshot.id:
            return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id,
                    "reason": "the complete snapshot is already published"}
        error = Rejected("ACTIVE_REVISION", "restore the prior revision before replacing the complete source tree")
        error.report = {**snapshot.report(), "active_snapshot": previous.get("snapshot"),
                        "next_action": {"action": "rollback", "to": current["base_revision"],
                                        "expected_revision": revision}}
        raise error
    edits = await asyncio.to_thread(analyze, snapshot)
    if not edits:
        return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id}
    blocked, methods, members, targets = [], [], [], set()
    for edit, file in edits:
        identity = {**edit.identity(), "file_hash": file["base"]}
        row = await lookup({"identity": identity, "checkout": str(workspace.root)})
        if row["code"] != "OK":
            return {**row, "source": edit.summary()}
        paths = tuple(sorted(row["matches"]))
        if not paths or not all(p.startswith(("model.", "runner.")) for p in paths):
            blocked.append({"path": edit.path, "symbol": edit.qualname, "code": "NO_COMPLETE_WORKER_SCOPE",
                            "diagnostics": row.get("diagnostics", [])})
            continue
        if targets.intersection(paths):
            raise Rejected("OVERLAPPING_TARGETS", "a receiver belongs to more than one definition")
        targets.update(paths)
        methods.append(f"    ({paths!r}, method_factory({identity!r}, {edit.source!r})),")
        members.append({**edit.summary(), "matched_sites": len(paths)})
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

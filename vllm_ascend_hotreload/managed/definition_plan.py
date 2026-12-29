"""Resolve a frozen source revision to all live receivers that must move together."""
import asyncio

from ..live.family import source_owner
from .planner import Rejected
from .restart import NeedsRebuild, analyze, freeze
from .source_plan import _ForwardGroup


def _foreign_dependency(processes, role):
    # Importing a registration in the HTTP and scheduler processes does not
    # dispatch it. Exempt only the exact same PrivateUse1 registration when
    # there is no device allocation or operator user in the host process.
    boundaries = {p.get("dispatcher") for p in processes if p["role"] == "worker"}
    workers = {p.get("pid") for p in processes if p["role"] == "worker"}
    for p in processes:
        if p["role"] == role:
            continue
        if p.get("receivers") or p.get("references") or p.get("incomplete") or p.get("operator_user"):
            return True
        if p.get("module_function") and not (
                role == "worker" and p["role"] in ("api", "engine")
                and (p.get("device_uninitialized") is True or p.get("no_device_tensors") is True)
                and p.get("pid") and p["pid"] not in workers
                and p.get("dispatcher") and boundaries == {p["dispatcher"]}):
            return True
    return False


class Delivery:
    """One controller-owned, single-use signed transfer for an automatic edit.

    Reload by plan/trial must freeze and resolve again. Undo uses the already
    installed immutable programs. External, shared or pre-existing grants and
    revocation records never enter this scope.
    """

    def __init__(self, workspace):
        self.workspace = workspace
        self.path = None

    def created(self, path, raw):
        if (self.path is not None or path.parent != self.workspace.store or path.suffix != ".grant"):
            raise ValueError("unexpected local transfer")
        self.path, self.stat, self.raw = path, path.lstat(), raw

    def close(self):
        if self.path is None:
            return
        from ..live import approved
        import os
        path = self.path
        if (approved._private(self.workspace.store) != path.parent or
                not os.path.samestat(path.lstat(), self.stat) or
                approved._read(path, len(self.raw), secret=True) != self.raw or
                not os.path.samestat(path.lstat(), self.stat)):
            raise ValueError("changed local transfer")
        path.unlink()
        self.path = self.raw = None


async def resolve(workspace, msg, revision, lookup, *, approval=None, current=None, frozen=None, delivery=None,
                  reconcile=False):
    from ..live.family import definition_site
    if workspace is None:
        raise Rejected("WORKSPACE_NOT_ENROLLED", "start the service with --workspace DIR")
    automatic = bool(msg.get("auto_resolve"))
    snapshot = frozen or await asyncio.to_thread(freeze, workspace, msg["worktree"], complete=automatic)
    logical, restore, symbols = snapshot, frozenset(), frozenset()
    parents = {}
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
        if not (automatic and not approval and previous.get("scope") == "complete_worktree"
                and previous.get("strategy") in ("swap_definition", "joint_update")
                and previous.get("validation") == "unchanged_baseline"):
            raise error
        parents = {(m["path"], m["qualname"]): m for m in previous["definitions"]}
        if reconcile:
            from ..atomic.reconcile import union
            snapshot, restore, symbols = await asyncio.to_thread(union, workspace, logical, previous)
    bundle = None
    if current and previous["strategy"] == "joint_update":
        from .changes import resolve_group
        if not snapshot.files:
            raise error
        edits, bundle = await resolve_group(snapshot, workspace, lookup, restore=symbols)
        # A successor can grow the ownership boundary. Every previous binding
        # must be accounted for and checked against its live owner at prepare.
        def retained(group):
            # A reviewed native entry can temporarily occupy a local JIT
            # slot. The Worker also checks its original definition digest.
            return {(v["symbol"], "triton" if v["kind"] == "native" and v.get("previous_kind") == "triton"
                     else v["kind"]) for v in group["changes"]}
        if not retained(previous) <= retained(bundle):
            raise error
    else:
        try:
            edits = await asyncio.to_thread(analyze, snapshot, allow_triton=automatic and not approval, restore=restore)
        except NeedsRebuild as exc:
            fatal = {"INITIALIZER_DEPENDENCY", "PERSISTENT_WRITE", "REQUIRES_RESTART", "BUILD_REQUIRED"}
            if not any(row.role == "extension" for row in snapshot.files):
                fatal.add("NATIVE_PACKAGE_REQUIRED")
            if (not automatic or any(row.role not in ("python", "support", "extension", "native")
                                     for row in snapshot.files)
                    or any(item["code"] in fatal for item in exc.report["blockers"])):
                raise
            from .changes import resolve_group
            edits, bundle = await resolve_group(snapshot, workspace, lookup, restore=symbols)
    if current and (not parents or any(e.kind != "python" for e, _ in edits)
                    or not parents.keys() <= {(e.path, e.qualname) for e, _ in edits}):
        raise error
    if not edits:
        return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id}
    if len(edits) == 1 and edits[0][0].kind == "triton":
        if not msg.get("atomic"):
            from .source_plan import bind_edits
            result = await bind_edits(workspace, {}, [edits[0][0]], 0, lookup)
            if result["code"] == "OK":
                result["source"].update(snapshot.report(), scope="triton_worktree", strategy="rebuild_jit",
                                        excluded_files=0)
                return result
            if result["code"] != "NO_LIVE_TARGET":
                return result
        from .changes import resolve_group
        edits, bundle = await resolve_group(snapshot, workspace, lookup)
    blocked, methods, members, targets, bindings = [], [], [], set(), []
    if bundle:
        if current and (bundle.get("private_methods") or previous.get("private_methods")):
            raise error
        # Auxiliary Python bindings can be used in another process even if
        # the changed launch site itself only exists on the Worker.
        for module, group in bundle["modules"].items():
            for key, item in (group["definitions"] | group.get("displaced", {})).items():
                if item.get("previous_kind", item["kind"]) != "python" or not item["before"]:
                    continue
                identity = {"module": module, "qualname": key, "kind": "python", "before": item["before"],
                            "file_hash": group["base"]}
                row = await lookup({"identity": identity, "checkout": str(workspace.root)})
                method = bundle.get("private_methods", {}).get(module + "." + key)
                if method:
                    processes = row.get("processes", [])
                    checked = [p for p in processes if p["role"] == "worker"]
                    if (not row.get("matches") or any(p.get("references") or p.get("graph_sensitive")
                                                       or not p.get("guard") for p in checked)):
                        blocked.append({"path": group["path"], "symbol": key, "code": "METHOD_OWNER_UNVERIFIED"})
                    method.update(identity=identity, receivers=sorted(row.get("matches", [])),
                                  guards=[p["guard"] for p in checked if p.get("guard")])
                if row.get("code") != "OK" or any(
                        p.get("incomplete") or p["role"] != "worker" and
                        (p["receivers"] or p["references"] or p.get("module_function"))
                        or item["operation"] == "delete" and p["references"]
                        for p in row.get("processes", [])):
                    blocked.append({"path": group["path"], "symbol": key, "code": "EXTERNAL_DEPENDENCY"})
    for edit, file in edits:
        identity = {**edit.identity(), "file_hash": file["base"], "dependencies": file["dependencies"]}
        parent = parents.get((edit.path, edit.qualname))
        if parent:
            # Resolve from the live version, not the file originally imported at boot.
            if edit.before != parent["before"]:
                raise error
            identity.update(before=parent["after"], parent=current["spec"]["variant"])
        # A dispatch-only import in an API or scheduler never receives the
        # Worker's code swap. Resolve it against the original frozen file and
        # body, without changing the signed identity used to prepare Workers.
        query = identity
        if parent and parent.get("role") == "worker" and "." not in edit.qualname:
            query = {**identity, "dispatch_base": edit.before}
        row = await lookup({"identity": query, "checkout": str(workspace.root)})
        if row["code"] != "OK":
            return {**row, "source": edit.summary()}
        paths = tuple(sorted(row["matches"]))
        processes = row.get("processes", [])
        role = "worker"
        cores = [p for p in processes if p["role"] == "engine"]
        if (automatic and not paths and not approval and cores
                and all(p.get("guard") and p["receivers"] == cores[0]["receivers"] for p in cores)):
            role = "engine"
            paths = tuple(cores[0]["receivers"])
        if parent and list(paths) != parent["receivers"]:
            raise error
        prefixes = ("engine.scheduler.",) if role == "engine" else ("model.", "runner.", "worker.")
        foreign = _foreign_dependency(processes, role)
        if foreign or not paths or not all(p.startswith(prefixes) for p in paths):
            blocked.append({"path": edit.path, "symbol": edit.qualname, "code": "NO_COMPLETE_WORKER_SCOPE",
                            "diagnostics": ([{"reason": "NON_WORKER_DEPENDENCY"}] if foreign else [])
                                           + row.get("diagnostics", []), "processes": processes})
            continue
        if targets.intersection(paths):
            raise Rejected("OVERLAPPING_TARGETS", "a receiver belongs to more than one definition")
        targets.update(paths)
        methods.append(f"    ({paths!r}, method_factory({identity!r}, {edit.source!r})),")
        guards = tuple(p["guard"] for p in processes if p["role"] == role)
        bindings.append((identity, paths, guards))
        members.append({**edit.summary(), "role": role, "matched_sites": len(paths), "receivers": list(paths),
                        "dependencies": file["dependencies"], "processes": processes})
    if blocked:
        raise NeedsRebuild(snapshot, blocked)
    if bundle and bundle.get("executors"):
        by_name = {row["module"] + "." + row["qualname"]: row for row in members}
        for name, route in bundle["executors"].items():
            if name not in by_name or by_name[name]["role"] != "worker":
                raise Rejected("EXECUTOR_OWNER_UNVERIFIED", name)
            route["receivers"] = by_name[name]["receivers"]
    if bundle and bundle.get("private_methods"):
        for name, method in bundle["private_methods"].items():
            rows = [row for row in members if row["module"] + "." + row["qualname"] in method["callers"]]
            receivers = {path.rpartition(".")[0] for path in method["receivers"]}
            if (len(rows) != len(method["callers"]) or any(r["role"] != "worker" or
                    {p.rpartition(".")[0] for p in r["receivers"]} != receivers for r in rows)):
                raise Rejected("METHOD_OWNER_UNVERIFIED", name)
    paths = sorted(targets)
    owner = source_owner({"targets": paths})
    if current and previous.get("owner", "worker") != owner:
        raise error
    if bundle and owner != "worker":
        # Only Workers link module edits. A scheduler method can move in the
        # same transaction when its module and declarations are independent.
        engine_modules = {edit["module"] for edit in members if edit["role"] == "engine"}
        scheduler = {edit["module"] + "." + edit["qualname"] for edit in members if edit["role"] == "engine"}
        if (owner != "mixed" or any(m["role"] == "worker" and m["module"] in engine_modules for m in members)
                or any(bundle["modules"][mod].get(key) for mod in engine_modules
                       for key in ("imports", "definitions", "constants"))
                or any((key in scheduler) != (dep in scheduler)
                       for key, deps in bundle["dependencies"].items() for dep in deps)):
            raise NeedsRebuild(snapshot, [{"code": "SHARED_DECLARATION_DEPENDENCY"}])
        bundle["modules"] = {key: row for key, row in bundle["modules"].items() if key not in engine_modules}
    pin = None
    if approval:
        from .restart_reference import authorized
        pin = await asyncio.to_thread(authorized, approval, snapshot.id, paths)
    try:
        site = definition_site(paths, logical.id, pin)
    except ValueError as exc:
        raise NeedsRebuild(snapshot, [{"code": "INVALID_SCOPE", "reason": str(exc)}]) from exc
    from .trial_effects import trial_effects
    effects = await asyncio.to_thread(trial_effects, snapshot, members)
    payload = "\n".join([
        "from vllm_ascend_hotreload.managed.source import method_factory",
        f"__rsi_snapshot__ = {logical.id!r}",
        f"__rsi_bindings__ = {tuple(bindings)!r}",
        *([f"__rsi_trial_state__ = {effects!r}"] if effects else []),
        *([f"__rsi_bundle__ = {bundle!r}"] if bundle else []),
        "__rsi_methods__ = (", *methods, ")",
        "def replace(original, *args, **kwargs):",
        "    raise RuntimeError('definition scope requires all owners to prepare')", "",
    ]).encode()
    if len(payload) > 256 * 1024:
        raise NeedsRebuild(snapshot, [{"code": "PACKAGE_TOO_LARGE"}])
    if bundle and bundle.get("artifacts"):
        from .extensions import publish
        await asyncio.to_thread(publish, workspace, bundle["artifacts"])
    opts = {"on_create": delivery.created} if delivery is not None and automatic and not approval else {}
    spec = {"kind": "python", "site": site, "variant": workspace.publish(_ForwardGroup(payload), site, **opts),
            "targets": paths}
    source = {**logical.report(), "base_commit": workspace.base, "scope": "complete_worktree",
              "strategy": "swap_definition", "definitions": members, "excluded_files": 0,
              "validation": "unchanged_baseline"}
    if reconcile:
        source["reconciled"] = True
        source["reconciled_files"] = [f.path for f in snapshot.files if f.role == "python"]
    if effects:
        source["trial_state"] = [dict(receiver=r, kind=k, field=p) for r, k, p in effects]
    if automatic:
        source["auto_resolve"] = True
    if owner != "worker":
        source["owner"] = owner
    if bundle:
        source.update(strategy="joint_update", changes=bundle["changes"], launches=bundle["launches"],
                      dependencies=bundle["dependencies"])
        if bundle.get("parameters"):
            source["parameters"] = bundle["parameters"]
        if bundle.get("artifacts"):
            source["artifacts"] = bundle["artifacts"]
        if bundle.get("executors"):
            source["executor_sites"] = sorted(path for route in bundle["executors"].values()
                                              for path in route["receivers"])
        if bundle.get("private_methods"):
            source["private_methods"] = {k: {x: row[x] for x in ("callers", "receivers", "views")}
                                         for k, row in bundle["private_methods"].items()}
    if current:
        source.update(parent_lineage=[*previous.get("parent_lineage", []), current["spec"]["variant"]],
                      parent_site=current["spec"]["site"], parent_targets=len(current["spec"]["targets"]),
                      parent_definitions=len(parents), parent_strategy=previous["strategy"])
        if "_live_lineage" in current:
            source.update(parent_lineage=current["_live_lineage"], history_policy="single")
        captured = set(current["runtime"].get("capture_targets", ()))
        if current["runtime"].get("recapture"):
            if not captured:
                raise error
            source["parent_capture_targets"] = sorted(captured)
            if current["runtime"].get("capture_owners"):
                source["parent_capture_owners"] = current["runtime"]["capture_owners"]
        if previous["strategy"] == "joint_update":
            source["parent_parameters"] = previous.get("parameters", {})
            # The prior scope can be smaller. Keep just its verification
            # contract, never the nested receipt or source of every ancestor.
            source["parent_joint"] = {
                "helpers": sorted({v["symbol"] for v in previous["changes"]
                                   if v["kind"] == "python" and v["operation"] in ("add", "modify")}
                                  - {m["module"] + "." + m["qualname"] for m in previous["definitions"]}),
                "launches": previous["launches"],
                "native": sorted(previous.get("artifacts", {})),
            }
            if captured:
                from .changes import _closure
                graph_roots = {m["module"] + "." + m["qualname"] for m in previous["definitions"]
                               if captured.intersection(m["receivers"])}
                affected = _closure(previous["dependencies"], graph_roots)
                observed = set().union(*source["parent_joint"].values())
                source["parent_joint"]["in_graph"] = sorted(affected & observed)
            if previous.get("executor_sites"):
                source["parent_executor_sites"] = previous["executor_sites"]
            if previous.get("artifacts"):
                source["parent_artifacts"] = previous["artifacts"]
        if owner == "mixed" or captured:
            source["parent_receivers"] = [m["receivers"] for m in parents.values()]
    if pin:
        source.update(validation="cold_target", approved_pin=pin)
    return {"code": "OK", "spec": spec, "source": source}

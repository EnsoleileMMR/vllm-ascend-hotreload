"""Resolve a frozen source revision to all live receivers that must move together."""
import asyncio
from hashlib import sha256

from ..live import approved
from ..live.family import source_owner
from .inventory import lookup_many
from .planner import Rejected
from .restart import NeedsRebuild, analyze, freeze
from .source_plan import _ForwardGroup


def _local_worker(host, processes):
    """Match a local driver against its independent, complete Worker inventory."""
    token = host.get("worker_owner")
    return bool(host["role"] == "engine" and token and host.get("pid") and
                sum(row["role"] == "worker" and row.get("pid") == host["pid"]
                    and row.get("worker_owner") == token and not row.get("incomplete")
                    for row in processes) == 1)


def _foreign_dependency(processes, role, *, model_helper=None):
    # A cold host must agree with the Worker inventory on the exact binding.
    # A module import alone never proves that the host is idle.
    boundaries = {p.get("dispatcher") for p in processes if p["role"] == "worker"}
    entries = {p.get("jit_entry") for p in processes if p["role"] == "worker"}
    providers = {p.get("forward_provider") for p in processes if p["role"] == "worker"}
    workers = {p.get("pid") for p in processes if p["role"] == "worker"}
    if model_helper and {p.get("model_helper") for p in processes if p["role"] == "worker"} != {model_helper}:
        return True
    for p in processes:
        if p["role"] == role:
            continue
        if p.get("receivers") or p.get("references") or p.get("incomplete") or p.get("operator_user"):
            return True
        if p["role"] == "engine" and p.get("worker_owner") and not _local_worker(p, processes):
            return True
        if model_helper and p.get("loaded") and p.get("model_helper") != model_helper:
            return True
        if p.get("module_function") and not (
                role == "worker" and p["role"] in ("api", "engine")
                and (_local_worker(p, processes) or (
                    (p.get("device_uninitialized") is True or p.get("no_device_tensors") is True)
                    and p.get("pid") and p["pid"] not in workers))
                and ((p.get("dispatcher") and boundaries == {p["dispatcher"]})
                     or (p.get("jit_entry") and entries == {p["jit_entry"]})
                     or (p.get("forward_provider") and providers == {p["forward_provider"]})
                     or (model_helper and p.get("model_helper") == model_helper))):
            return True
    return False


def _removed_capture_dependency(process, operation):
    """A withdrawn auxiliary module binding can only travel with an L2 owner.

    This never makes the helper an independent target. The joint linker
    must also prove the complete dependency closure and removal of aliases.
    """
    event = process.get("observed_lifecycle") or {}
    issues = [item.get("reason") for item in process.get("diagnostics", ())]
    return (operation == "delete" and process.get("role") == "worker" and process.get("pid")
            and process.get("graphs") and not process.get("compiled")
            and not process.get("receivers") and not process.get("references")
            and not event.get("startup") and event.get("capture")
            and sorted(issues) == ["CAPTURE_DEPENDENCY", "NO_LIVE_RECEIVER"])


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


async def resolve(workspace, msg, revision, lookup, *, approval=None, current=None, frozen=None, grouped=False, delivery=None,
                  reconcile=False):
    from ..live.family import definition_site, receiver_budget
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
    # Keep the user's exact snapshot identity for retry, stale workspace
    # and rollback. Only the linker sees the recipe's frozen callers,
    # unchanged dependencies and generated private receipts.
    linked, build_root = snapshot, None
    measurements = []
    builder = getattr(workspace, "native_builder", None)
    if automatic and builder is not None:
        linked, build_root = await asyncio.to_thread(
            builder.prepare, snapshot, allow_callers=not approval, measurements=measurements)
    bundle, restored_names = None, {}
    if current and previous["strategy"] == "joint_update":
        from . import restore_bindings
        from .changes import resolve_group, withdrawn_additions
        if not snapshot.files:
            raise error
        edits, bundle = await resolve_group(linked, workspace, lookup, restore=symbols)
        # A trial after a publication compares clipped tiles with the serving
        # limit, which can differ from the original checkout.
        limits = {v["symbol"]: v["after"] for v in previous["changes"] if v["kind"] == "constant"}
        for args in bundle.get("parameters", {}).values():
            for declaration in args.values():
                if isinstance(declaration, dict) and declaration["constant"] in limits:
                    declaration["previous"] = limits[declaration["constant"]]
        # A successor can grow the ownership boundary. Every previous binding
        # must be accounted for and checked against its live owner at prepare.
        def retained(group):
            # A reviewed native entry can temporarily occupy a local JIT
            # slot. The Worker also checks its original definition digest.
            return {(v["symbol"], "triton" if v["kind"] == "native" and v.get("previous_kind") == "triton"
                     else v["kind"]) for v in group["changes"]}
        withdrawn = withdrawn_additions(previous, bundle)
        if withdrawn:
            bundle["withdrawn"] = withdrawn
        removed = {module + "." + key for module, keys in withdrawn.items() for key in keys}
        restored = await asyncio.to_thread(restore_bindings.plan, previous, bundle, linked)
        if restored:
            bundle["restored_bindings"] = restored
            restored_names = restore_bindings.summary(restored)
            removed.update(restored_names)
            if "triton" in restored_names.values():
                bundle["jit"] = True
        if any(name not in removed for name, _ in retained(previous) - retained(bundle)):
            raise error
    else:
        try:
            edits = await asyncio.to_thread(analyze, snapshot, allow_triton=automatic and not approval, restore=restore)
        except NeedsRebuild as exc:
            fatal = {"INITIALIZER_DEPENDENCY", "PERSISTENT_WRITE", "REQUIRES_RESTART", "BUILD_REQUIRED"}
            if not any(row.role == "extension" for row in linked.files):
                fatal.add("NATIVE_PACKAGE_REQUIRED")
            # Only the joint linker may admit a constructor diff. It has to
            # prove the complete delta is isolated scratch on signed receivers.
            def candidate(item):
                symbols = item.get("symbols") or [item.get("symbol", "")]
                if item["code"] == "PERSISTENT_WRITE":
                    return item.get("symbol", "").count(".") == 1
                return (item["code"] in ("REQUIRES_RESTART", "INITIALIZER_DEPENDENCY")
                        and all(name.endswith(".__init__") for name in symbols))
            if (not automatic or any(row.role not in ("python", "support", "extension", "native")
                                     for row in snapshot.files)
                    or any(item["code"] in fatal and not candidate(item) for item in exc.report["blockers"])):
                raise
            from .changes import resolve_group
            edits, bundle = await resolve_group(linked, workspace, lookup, restore=symbols)
            writers = {(item["path"], item["symbol"]) for item in exc.report["blockers"]
                       if item["code"] == "PERSISTENT_WRITE"}
            if writers:
                callers = {name for row in bundle.get("owned_state", {}).values() for name in row["callers"]}
                if not writers <= {(e.path, e.qualname) for e, _ in edits if e.module + "." + e.qualname in callers}:
                    raise
    if current and (not parents or any(e.kind != "python" for e, _ in edits)
                    or not parents.keys() <= {(e.path, e.qualname) for e, _ in edits}):
        raise error
    if not edits:
        return {"code": "NOOP", "revision": revision, "snapshot": snapshot.id}
    if (msg.get("joint") or (msg.get("atomic") and len(edits) == 1 and edits[0][0].kind == "triton")) and bundle is None:
        # Explicitly take the complete linker route before issuing a narrow
        # grant. Keep constructor, persistent-state and receiver checks above.
        from .changes import resolve_group
        edits, bundle = await resolve_group(linked, workspace, lookup, restore=symbols)
    elif not msg.get("atomic") and len(edits) == 1 and edits[0][0].kind == "triton":
        from .source_plan import bind_edits
        result = await bind_edits(workspace, {}, [edits[0][0]], 0, lookup, whole_triton=True)
        if result is not None and result["code"] != "NO_LIVE_TARGET":
            if result["code"] == "OK":
                result["source"].update(snapshot.report(), scope="triton_worktree", strategy="rebuild_jit",
                                        excluded_files=0)
            return result
        from .changes import resolve_group
        edits, bundle = await resolve_group(linked, workspace, lookup)
    blocked, methods, members, targets, bindings = [], [], [], set(), []
    capture_dependencies = set()
    if bundle:
        # A large closure can contain many private launchers and imports.
        # Reject oversized batches before issuing per-definition lookups,
        # then check the final package including its signed receiver list.
        if len(repr(bundle).encode()) > approved._LIMIT["python"]:
            raise NeedsRebuild(snapshot, [{"code": "PACKAGE_TOO_LARGE"}])
        if current and any(bundle.get(k) or previous.get(k) for k in ("private_methods", "owned_state")):
            raise error
        # Auxiliary Python bindings can be used in another process even if
        # the changed launch site itself only exists on the Worker.
        helpers = bundle.get("model_helpers", {})
        for module, group in bundle["modules"].items():
            entries = group["definitions"] | group.get("displaced", {})
            queries = [{"module": module, "qualname": key, "kind": "python", "before": item["before"],
                        "file_hash": group["base"]} for key, item in entries.items()
                       if item.get("previous_kind", item["kind"]) == "python" and item["before"]]
            for query in queries:
                helper = helpers.get(module + "." + query["qualname"])
                if helper:
                    query["model_callers"] = helper["callers"]
            rows = await lookup_many(lookup, str(workspace.root), queries, grouped=grouped)
            for identity, row in zip(queries, rows, strict=True):
                key = identity["qualname"]
                item = entries[key]
                symbol = module + "." + key
                if symbol in helpers:
                    processes = row.get("processes", [])
                    checked = [p for p in processes if p["role"] == "worker"]
                    if any(p.get("model_helper") for p in checked):
                        if (row.get("code") != "OK" or not row.get("matches")
                                or any(p.get("model_helper") != symbol or not p.get("guard")
                                       or p.get("incomplete") or p.get("references")
                                       or not p.get("graph_sensitive") or p.get("compiled") for p in checked)
                                or _foreign_dependency(processes, "worker", model_helper=symbol)):
                            blocked.append({"path": group["path"], "symbol": key, "code": "EXTERNAL_DEPENDENCY",
                                            "processes": processes})
                        else:
                            helpers[symbol].update(identity=identity, guards=[p["guard"] for p in checked])
                        continue
                    del helpers[symbol]  # Keep normal handling for non-model callers.
                method = bundle.get("private_methods", {}).get(module + "." + key)
                if method:
                    processes = row.get("processes", [])
                    checked = [p for p in processes if p["role"] == "worker"]
                    if (not row.get("matches") or any(p.get("references") or p.get("graph_sensitive")
                                                       or not p.get("guard") for p in checked)):
                        blocked.append({"path": group["path"], "symbol": key, "code": "METHOD_OWNER_UNVERIFIED"})
                    method.update(identity=identity, receivers=sorted(row.get("matches", [])),
                                  guards=[p["guard"] for p in checked if p.get("guard")])
                linked = {p["pid"] for p in row.get("processes", ())
                          if _removed_capture_dependency(p, item["operation"])}
                capture_dependencies.update(linked)
                if row.get("code") != "OK" or any(
                        p.get("incomplete") and not _removed_capture_dependency(p, item["operation"])
                        or p["role"] != "worker" and
                        (p["receivers"] or p["references"] or p.get("operator_user")
                         or p.get("module_function") and not _local_worker(p, row["processes"]))
                        or item["operation"] == "delete" and p["references"]
                        for p in row.get("processes", [])):
                    blocked.append({"path": group["path"], "symbol": key, "code": "EXTERNAL_DEPENDENCY",
                                    "processes": row.get("processes", [])})
        if not helpers:
            bundle.pop("model_helpers", None)
    requests = []
    for edit, file in edits:
        identity = {**edit.identity(), "file_hash": file["base"], "dependencies": file["dependencies"]}
        # Only a plain code swap can be independent of receiver storage.
        if automatic and not bundle and edit.kind == "python" and "." in edit.qualname:
            identity["class_body"] = True
        if bodies := file.get("caller_bodies"):
            identity.update(caller_bodies=bodies, model_callers=[edit.module + "." + key for key in bodies])
        if file.get("thresholds"):
            identity["thresholds"] = file["thresholds"]
        if bundle and bundle.get("jit") and "." not in edit.qualname:
            from .changes import _closure
            root = identity["module"] + "." + edit.qualname
            if _closure(bundle["dependencies"], [root]).intersection(bundle["launches"]):
                identity["jit_entry"] = True
                # An unchanged Python entry can be authenticated directly at
                # the existing JIT bindings. Do not grant a new or rewritten
                # launcher the same trust, even when a name is reused.
                if (edit.before == edit.after and not current
                        and not file["dependencies"].get("dispatcher_required")):
                    group = bundle["modules"][edit.module]
                    definitions = group["definitions"]
                    deps = set(bundle["dependencies"].get(root, ()))
                    direct = deps.intersection(bundle["launches"])
                    slots = {key: item["before"] for key, item in definitions.items()
                             if edit.module + "." + key in direct and item["kind"] == "triton"
                             and item.get("previous_kind", "triton") == "triton"
                             and item.get("before") and item["operation"] in ("modify", "rebuild")}
                    # Only unchanged imports can stand in for the existing JIT
                    # object. Locally imported terminals have no global slot.
                    origins = {s: s for s in direct if s.rpartition(".")[0] != edit.module}
                    for alias, (old, new) in group["imports"].items():
                        if (edit.module + "." + alias in deps and old and old == new
                                and old[1] and ".".join(old) in bundle["launches"]):
                            origins[alias] = ".".join(old)
                    for label, symbol in origins.items():
                        parent, _, field = symbol.rpartition(".")
                        item = bundle["modules"][parent]["definitions"][field]
                        if (item.get("before") and item["operation"] in ("modify", "rebuild")
                                and item.get("previous_kind", item["kind"]) == "triton"):
                            slots[label] = item["before"]
                            identity.setdefault("jit_origins", {})[label] = symbol
                    # Discovery runs on the current generation. The stable
                    # holder will read a differently named candidate at commit.
                    for before, after in group.get("warmup_moves", {}).values():
                        if edit.module + "." + after in direct:
                            slots[before] = definitions[before]["before"]
                    if slots:
                        identity["jit_slots"] = slots
        parent = parents.get((edit.path, edit.qualname))
        if parent:
            # Resolve from the live version, not the file originally imported at boot.
            if edit.before != parent["before"]:
                raise error
            identity.update(before=parent["after"], parent=current["spec"]["variant"])
        # Only workers installed the predecessor. Registration-only hosts
        # still have the verified startup function, even on later revisions.
        probe = identity
        if parent and parent.get("role") == "worker" and "." not in edit.qualname:
            probe = {**identity, "host_before": edit.before}
        requests.append((identity, probe, parent))
    replies = await lookup_many(lookup, str(workspace.root), [r[1] for r in requests], grouped=grouped)
    for (edit, file), (identity, probe, parent), row in zip(edits, requests, replies, strict=True):
        # A Worker may import the scheduler class without executing it.
        # Prefer an actual EngineCore owner, rechecking ordinary Worker
        # references and registries before assigning single-role ownership.
        if identity.get("class_body") and any(
                p["role"] == "engine" and p.get("receivers") for p in row.get("processes", [])):
            identity.pop("class_body")
            probe.pop("class_body", None)
            row, = await lookup_many(lookup, str(workspace.root), [probe], grouped=grouped)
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
        helper = None
        if (role == "worker" and identity.get("caller_bodies")
                and any(p.get("model_helper") for p in processes if p["role"] == role)):
            helper = edit.module + "." + edit.qualname
        foreign = _foreign_dependency(processes, role, model_helper=helper)
        if (foreign or not paths or any(p.get("incomplete") for p in processes)
                or not all(p.startswith(prefixes) for p in paths)):
            blocked.append({"path": edit.path, "symbol": edit.qualname, "code": "NO_COMPLETE_WORKER_SCOPE",
                            "diagnostics": ([{"reason": "NON_WORKER_DEPENDENCY"}] if foreign else [])
                                           + row.get("diagnostics", []), "processes": processes})
            continue
        if targets.intersection(paths):
            raise Rejected("OVERLAPPING_TARGETS", "a receiver belongs to more than one definition")
        targets.update(paths)
        # Keep one literal, signed inventory. Both declaration discovery and
        # the executable method table use the very same identity and paths.
        binding = f"__rsi_bindings__[{len(bindings)}]"
        methods.append(f"    ({binding}[1], method_factory({binding}[0], {edit.source!r})),")
        guards = tuple(p["guard"] for p in processes if p["role"] == role)
        bindings.append((identity, paths, guards))
        members.append({**edit.summary(), "role": role, "matched_sites": len(paths), "receivers": list(paths),
                        "dependencies": file["dependencies"], "processes": processes})
    if capture_dependencies:
        # Do not let an off-stream capture dependency authorize L0, even if
        # another process has a matching model receiver.
        owners = {p["pid"] for m in members if m["role"] == "worker" for p in m["processes"]
                  if p["role"] == "worker" and p.get("graphs") and p.get("graph_sensitive")
                  and p.get("guard") and not p.get("compiled") and not p.get("incomplete")}
        if not capture_dependencies <= owners:
            raise NeedsRebuild(snapshot, [{"code": "CAPTURE_DEPENDENCY"}])
    if blocked:
        # A plain definition can be a helper without an independent receiver.
        # Retry once from the same frozen bytes, before any publication.
        # A direct lookup can lack the JIT entry identity needed to match
        # the engine to its own Worker. Re-discover the whole joint plan.
        # No grant or process evidence is inherited from the failed lookup.
        if (automatic and bundle is None and not msg.get("joint") and not current and not approval
                and not any(p.get("operator_user") for b in blocked for p in b["processes"])):
            try:
                return await resolve(workspace, {**msg, "joint": True}, revision, lookup,
                                     frozen=snapshot, grouped=grouped, delivery=delivery, reconcile=reconcile)
            except NeedsRebuild as exc:
                for item in blocked:
                    item["attempt"] = "direct"
                exc.report["blockers"] = blocked + exc.report["blockers"]
                raise
        raise NeedsRebuild(snapshot, blocked)
    if bundle and bundle.get("owned_state"):
        from .owned_state import bind
        bind(bundle["owned_state"], members)
    if bundle and bundle.get("model_helpers"):
        roots = {m["module"] + "." + m["qualname"] for m in members
                 if m["role"] == "worker" and all(p.startswith("model.") for p in m["receivers"])}
        for name, helper in bundle["model_helpers"].items():
            if not set(helper["callers"]) <= roots:
                raise Rejected("EXTERNAL_DEPENDENCY", name)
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
    if not receiver_budget(paths):
        raise NeedsRebuild(snapshot, [{"code": "RECEIVER_BUDGET", "receivers": len(paths),
                                       "path_bytes": sum(map(len, paths)) + len(paths) - 1}])
    owner = source_owner({"targets": paths})
    if current and previous.get("owner", "worker") != owner:
        raise error
    if bundle and (bundle.get("retired_modules") or bundle.get("restored_bindings")) and owner != "worker":
        raise NeedsRebuild(snapshot, [{"code": "SHARED_DECLARATION_DEPENDENCY"}])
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
    effects = await asyncio.to_thread(trial_effects, snapshot, members, (bundle or {}).get("owned_state"))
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
    if len(payload) > approved._LIMIT["python"]:
        raise NeedsRebuild(snapshot, [{"code": "PACKAGE_TOO_LARGE"}])
    if bundle and bundle.get("artifacts"):
        from .extensions import publish
        await asyncio.to_thread(publish, workspace, bundle["artifacts"], build_root=build_root)
    opts = {"on_create": delivery.created} if delivery is not None and automatic and not approval else {}
    spec = {"kind": "python", "site": site, "variant": workspace.publish(_ForwardGroup(payload), site, **opts),
            "targets": paths}
    source = {**logical.report(), "base_commit": workspace.base, "scope": "complete_worktree",
              "strategy": "swap_definition", "definitions": members, "excluded_files": 0,
              "validation": "unchanged_baseline"}
    if capture_dependencies:
        source["requires_recapture"] = True
    if reconcile:
        source["reconciled"] = True
        source["reconciled_files"] = [f.path for f in snapshot.files if f.role == "python"]
    if effects:
        source["trial_state"] = [dict(receiver=r, kind=k, field=p) for r, k, p in effects]
    if automatic:
        source["auto_resolve"] = True
    if msg.get("joint"):
        source["joint_requested"] = True
    if build_root is not None:
        source["native_build"] = builder.receipt(snapshot, linked, build_root)
    if owner != "worker":
        source["owner"] = owner
    if bundle:
        from ..live.jit_scope import observers
        watched = observers(bundle, ((key, ident) for ident, keys, _ in bindings for key in keys))
        if watched:
            source["jit_observers"] = watched
        source.update(strategy="joint_update", changes=bundle["changes"], launches=bundle["launches"],
                      dependencies=bundle["dependencies"])
        if bundle.get("retired_modules"):
            source["retired_modules"] = {key: "resident_import_blocked" for key in bundle["retired_modules"]}
        if bundle.get("inferred_launches"):
            source["inferred_launches"] = bundle["inferred_launches"]
        if bundle.get("jit_tables"):
            source["jit_tables"] = bundle["jit_tables"]
        if bundle.get("withdrawn"):
            source["withdrawn"] = sorted(module + "." + key for module, keys in bundle["withdrawn"].items()
                                         for key in keys)
        if restored_names:
            source["restored_bindings"] = restored_names
        helper_digests = {module + "." + key: sha256(item["source"].encode()).hexdigest()
                          for module, row in bundle["modules"].items() for key, item in row["definitions"].items()
                          if item["kind"] == "python" and item["source"] and not item.get("executor_method")}
        if helper_digests:
            source["helper_digests"] = helper_digests
        if bundle.get("parameters"):
            source["parameters"] = bundle["parameters"]
        if bundle.get("owned_state"):
            source["owned_state"] = {name: {k: row[k] for k in ("operation", "owners", "callers")}
                                     for name, row in bundle["owned_state"].items()}
        if bundle.get("artifacts"):
            source["artifacts"] = bundle["artifacts"]
        if bundle.get("executors"):
            source["executor_sites"] = sorted(path for route in bundle["executors"].values()
                                              for path in route["receivers"])
            executor_methods = {m for route in bundle["executors"].values() for m in route.get("methods", ())}
            if executor_methods:
                source["executor_methods"] = sorted(executor_methods)
        if bundle.get("private_methods"):
            source["private_methods"] = {k: {x: row[x] for x in ("callers", "receivers", "views")}
                                         for k, row in bundle["private_methods"].items()}
        if bundle.get("model_helpers"):
            source["model_helpers"] = {k: row["callers"] for k, row in bundle["model_helpers"].items()}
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
                from .changes import _closure, driver_helpers
                from ..live.graph_runtime import CAPTURE_DRIVER
                graph_roots = {m["module"] + "." + m["qualname"] for m in previous["definitions"]
                               if captured.intersection(m["receivers"])}
                drivers = {m["module"] + "." + m["qualname"] for m in previous["definitions"]
                           if CAPTURE_DRIVER in captured and CAPTURE_DRIVER in m["receivers"]}
                affected = _closure(previous["dependencies"], graph_roots)
                observed = set().union(*source["parent_joint"].values())
                controls = driver_helpers(previous["dependencies"], graph_roots, drivers,
                                          previous.get("helper_digests", {}))
                source["parent_joint"]["in_graph"] = sorted(affected & observed - controls)
                if controls:
                    source["parent_joint"]["driver_helpers"] = sorted(controls)
            if previous.get("helper_digests"):
                source["parent_joint"]["helper_digests"] = previous["helper_digests"]
            from ..live.branch_calls import direct_branches, peer_kernels
            if branches := direct_branches(previous, eager=bool(previous.get("jit_observers"))):
                source["parent_joint"]["branch_sites"] = sorted(branches)
                peers = {k: sorted(group) for k, group in peer_kernels(previous).items() if k in branches}
                if peers:
                    source["parent_joint"]["branch_peers"] = peers
            from ..live.paths import boundary_kernels
            if eligible := boundary_kernels(previous):
                source["parent_joint"]["boundary_kernels"] = eligible
            if previous.get("executor_sites"):
                source["parent_executor_sites"] = previous["executor_sites"]
            if previous.get("jit_observers"):
                source["parent_jit_observers"] = previous["jit_observers"]
            if previous.get("restored_bindings"):
                source["parent_restored_bindings"] = previous["restored_bindings"]
            if previous.get("artifacts"):
                source["parent_artifacts"] = previous["artifacts"]
        if owner == "mixed" or captured:
            source["parent_receivers"] = [m["receivers"] for m in parents.values()]
    if pin:
        source.update(validation="cold_target", approved_pin=pin)
    # Keep wall-clock diagnostics outside of all deterministic plan identities.
    return {"code": "OK", "spec": spec, "source": source,
            **({"native_build_stats": measurements} if measurements else {})}

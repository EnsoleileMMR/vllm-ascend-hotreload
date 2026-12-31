"""Bind preapproved changes of model behavior to an independent cold V2 run."""
import json
import os
from pathlib import Path
import re
import stat

from ..live.activation import MAX_PROBE_ROWS, SAMPLING_PROBES, first_wave
from ..live.family import MAX_DEFINITION_RECEIVERS
from ..live.graph_runtime import capture_keys, capture_ok, evidence_keys
from .ipc import decode, encode
from .planner import Rejected, digest

_BOOT = "ASCEND_HOTRELOAD_COLD_SOURCE"
_APPROVED = "ASCEND_HOTRELOAD_COLD_APPROVED"
_DIRECTORY = "ASCEND_HOTRELOAD_COLD_DIRECTORY"
_PROFILE = "ASCEND_HOTRELOAD_COLD_PROFILE"
_LAUNCH = "ASCEND_HOTRELOAD_COLD_LAUNCH"
_FORMAT = "vllm-ascend-hotreload.worker-canary.v1"


def _hex(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) is not None


def _launch(argv):
    # Two otherwise identical services may use different HTTP ports.
    values = list(argv[2:])
    for i in range(1, len(values)):
        if values[i].startswith("--port="):
            values[i] = "--port=*"
        elif values[i - 1] == "--port":
            values[i] = "*"
    return digest(values)


def configure(env, session, native, boot, profile, receipt, workspace, *, native_dir=None):
    from .boot import MANIFEST, enroll
    for key in (_BOOT, _PROFILE, _LAUNCH, _APPROVED, _DIRECTORY, MANIFEST):
        env.pop(key, None)
    if boot and (workspace or receipt):
        raise ValueError("cold boot and live workspace approval must use separate services")
    if profile is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", profile):
        raise ValueError("use a stable release identifier for --restart-profile")
    if receipt and not (workspace and profile):
        raise ValueError("--restart-ref requires --workspace and --restart-profile")
    if not boot and not receipt:
        return {}
    launch = _launch(native)
    env[_LAUNCH] = launch
    if profile:
        env[_PROFILE] = profile
    if boot:
        from .source import Workspace
        from .restart import NeedsRebuild, analyze, freeze, materialize
        tree = Workspace(boot, session, {})
        if native_dir is not None:
            tree.enroll_native(native_dir)
        frozen = freeze(tree, str(tree.root), complete=True)
        dest = materialize(frozen, session / "cold", workspace=tree)
        files = enroll(env, frozen)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(dest), env.get("PYTHONPATH"))))
        blockers = []
        artifacts = {}
        try:
            edits = analyze(frozen)
        except NeedsRebuild as exc:
            from .changes import analyze_group
            try:
                edits, bundle = analyze_group(frozen)
                artifacts = {symbol: {k: v for k, v in row.items() if k != "inputs"}
                             for symbol, row in bundle.get("artifacts", {}).items()}
            except NeedsRebuild:
                blockers = exc.report["blockers"]
                edits = []
        identities = [{**edit.identity(), "before": edit.after, "file_hash": file["target"],
                       "dependencies": file["dependencies"]}
                      for edit, file in edits]
        if identities and profile:
            env[_BOOT] = encode({"snapshot": frozen.id, "identities": identities,
                                 **({"artifacts": artifacts} if artifacts else {})}).decode()
        return {"mode": "cold_boot", "snapshot": frozen.id, "profile": profile, "_files": files,
                **({"blockers": blockers} if blockers else {}),
                "calibratable": _BOOT in env, "launch": launch}

    path = Path(receipt).resolve(strict=True)
    root = Path(workspace).resolve(strict=True)
    if path.is_relative_to(root):
        raise ValueError("keep the approval store outside the editable source tree")
    info = {"profile": profile, "launch": launch}
    if path.is_dir():
        store = _store(path)
        env[_DIRECTORY] = encode(store).decode()
        return {**info, "mode": "cold_directory", "_store": store}
    data = _read(path, info)
    meta = data["evidence"]
    env[_APPROVED] = encode({"pin": data["pin"], "evidence": meta}).decode()
    return {**info, "mode": "approved_cold_target", "snapshot": meta["snapshot"],
            "approved_pin": data["pin"], "receivers": meta["receivers"]}


def _store(path):
    info = path.stat()
    if (path.resolve(strict=True) != path or not stat.S_ISDIR(info.st_mode)
            or (os.name == "posix" and (info.st_uid not in (0, os.getuid()) or info.st_mode & 0o022))):
        raise ValueError("use a private operator-owned directory for cold references")
    return {"root": str(path), "dev": info.st_dev, "ino": info.st_ino}


def _read(path, info, *, private=False):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or (private and os.name == "posix"
            and (st.st_uid not in (0, os.getuid()) or st.st_mode & 0o022)):
        raise ValueError("invalid cold receipt file or permissions")
    with path.open("rb") as stream:
        if not os.path.samestat(os.fstat(stream.fileno()), st):
            raise ValueError("cold reference was replaced during validation")
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("cold reference exceeds 64 KiB")
    record = decode(raw)
    if not isinstance(record, dict):
        raise ValueError("expected a cold target receipt")
    data = record.get("evidence")
    if (record.get("code") != "REFERENCE" or type(record.get("revision")) is not int
            or record["revision"] != 0 or record.get("profile") != info["profile"]
            or not confirmed(data, info) or record.get("pin") != data["pin"]):
        raise ValueError("invalid or incompatible cold target receipt")
    return data


def _lookup(store, snapshot, info):
    root = Path(store["root"])
    if not _hex(snapshot) or _store(root) != store:
        raise ValueError("cold reference directory changed since launch")
    return _read(root / (snapshot + ".json"), {**info, "snapshot": snapshot}, private=True)


def authorized(info, snapshot, targets):
    """Read only operator-selected references. A plan never takes a path from an agent."""
    if info.get("mode") == "cold_directory":
        try:
            data = _lookup(info["_store"], snapshot, info)
        except FileNotFoundError as exc:
            error = Rejected("REFERENCE_REQUIRED", "missing independent cold target for this snapshot")
            error.report = {"snapshot": snapshot, "filename": snapshot + ".json",
                            "next_action": "restart-reference"}
            raise error from exc
        except (OSError, ValueError, RecursionError) as exc:
            raise Rejected("TARGET_MISMATCH", "invalid or incompatible cold reference") from exc
        pin, meta = data["pin"], data["evidence"]
    else:
        pin, meta = info.get("approved_pin"), info
    if not pin or meta.get("snapshot") != snapshot or meta.get("receivers") != digest(targets):
        raise Rejected("TARGET_MISMATCH", "cold target source or receivers differ")
    return pin


def confirmed(reply, info):
    if not isinstance(reply, dict) or reply.get("code") != "REFERENCE":
        return False
    meta = reply.get("evidence")
    if not isinstance(meta, dict) or meta.get("format") != _FORMAT or digest(meta) != reply.get("pin"):
        return False
    if (meta.get("deployment") != info["profile"] or meta.get("launch") != info["launch"]
            or not _hex(meta.get("snapshot")) or meta["snapshot"] != info.get("snapshot", meta["snapshot"])
            or not _hex(meta.get("receivers")) or not _hex(meta.get("model"))
            or type(meta.get("tp")) is not int or not 1 <= meta["tp"] <= 256
            or type(reply.get("receiver_count")) is not int
            or not 1 <= reply["receiver_count"] <= MAX_DEFINITION_RECEIVERS):
        return False
    dp, width = meta.get("dp", 1), meta.get("width", meta["tp"])
    if (type(dp) is not int or type(width) is not int or dp < 1 or width < meta["tp"]
            or width % meta["tp"] or dp * width > 256):
        return False
    sample = reply.get("first")
    return (isinstance(sample, dict) and set(sample) == {"output", "logits"}
            and sample == reply.get("repeat") == meta.get("canary") and _hex(sample["output"])
            and type(sample["logits"]) is list and len(sample["logits"]) == dp * width
            and all(_hex(s) for s in sample["logits"]))


def _coverage(counts, shapes):
    return (isinstance(counts, dict) and set(counts) == shapes
            and all(type(n) is int and n > 0 for n in counts.values()))


def _branch_checks(result, rows, *, undo=False, custom_logprobs=False, sampling_penalties=False,
                   compare_only=False, original=None):
    if not rows:
        return not result.get("branches") and custom_logprobs is False and sampling_penalties is False
    proof = result.get("branches") or {}
    expected = {"custom_logprobs": custom_logprobs, "sampling_penalties": sampling_penalties}
    if any(type(enabled) is not bool or proof.get(k, False) is not enabled
           or (result.get("plan") or {}).get(k, False) is not enabled for k, enabled in expected.items()):
        return False
    limit = proof.get("limit", rows[-1])
    if (not 1 <= len(rows) <= MAX_PROBE_ROWS or not all(type(n) is int and n > 0 for n in rows)
            or list(rows) != sorted(set(rows)) or type(limit) is not int or not 0 < limit <= rows[-1]
            or proof.get("rows") != sorted({min(n, limit) for n in rows})
            or any(type(n) is not int for n in proof["rows"])):
        return False
    before = proof.get("before")
    from ..live.branch_calls import consistent
    after = proof.get("after")
    if compare_only:
        if undo:
            if not original or before != original.get("unwrapped") or after != original.get("before"):
                return False
        elif proof.get("compare_only") is not True:
            return False
    elif before != after:
        return False
    return (_hex(before) and _hex(after) and (undo or after == proof.get("unwrapped")
            and consistent(proof.get("execution", {}), "after", "unwrapped") is not False))


def _same_branch_checks(previous, restored):
    # The observation phase names differ on undo. Only output digests and
    # input policy belong to the rollback contract.
    return all(previous.get(k) == restored.get(k) for k in ("before", "after", "rows", "limit", *SAMPLING_PROBES))


def _verified_rows(engine, plan, action, prior=None):
    """A retry may add inputs only, with the original revision restored on every rank."""
    source = plan["source"]
    active = prior.get("engine", prior) if action == "rollback" else engine
    cold = source.get("validation") == "cold_target"
    rows = [] if cold else list(plan["runtime"].get("probe_rows", ()))
    retries = active.get("retries", [])
    graph = active.get("graph_expansion")
    reused = active.get("reused_inputs")
    seed = active.get("first_wave")
    undo = engine.get("restoration", {}) if action == "trial" else engine if action == "rollback" else {}
    if (undo.get("retries") or undo.get("graph_expansion") or undo.get("reused_inputs")
            or undo.get("first_wave") is not None or not isinstance(retries, list)
            or len(retries) + int(graph is not None) > 2):
        raise ValueError("invalid coverage attempts")
    # Graph and input expansions share one sequence. Graph evidence is
    # checked separately in verified_transition, including rank identity.
    if graph is not None and (type(graph["attempt"]) is not int
                              or not 1 <= graph["attempt"] <= len(retries) + 1):
        raise ValueError("invalid graph expansion order")
    if not retries and reused is None and seed is None:
        return rows
    if cold or source.get("owner", "worker") != "worker" or not active["workers"]:
        raise ValueError("unexpected coverage expansion")
    def expand(proposed):
        if (not isinstance(proposed, list) or not 0 < len(proposed) <= MAX_PROBE_ROWS
                or any(type(n) is not int or n <= 0 or n > 2048 and n not in rows for n in proposed)
                or proposed != sorted(set(proposed)) or not set(rows) < set(proposed)):
            raise ValueError("invalid expanded inputs")
        return proposed

    if seed is not None:
        if rows or reused is not None:
            raise ValueError("unexpected first-wave override")
        rows = expand(first_wave(seed))
    if reused is not None:
        if not isinstance(reused["request_id"], str) or not reused["request_id"]:
            raise ValueError("missing input source")
        rows = expand(reused["probe_rows"])
    original = {key: active["before"][key] for key in ("output", "logits")}
    for index, retry in enumerate(retries, 1):
        # A later graph expansion adds baseline requests, changing its digest.
        baseline = original
        if graph is not None:
            if graph["attempt"] <= index:
                index += 1
            else:
                baseline = graph["before"]
        if (type(retry["attempt"]) is not int or retry["attempt"] != index or retry["outcome"] != "NOT_HIT"
                or not isinstance(retry["missing"], list) or not retry["missing"]
                or not all(isinstance(s, str) and s for s in retry["missing"])
                or retry["before"] != baseline or retry["restored"] != baseline):
            raise ValueError("invalid retry history")
        aborted = retry["aborted"]["worker"]
        if (len(aborted) != len(active["workers"])
                or any(a["rank"] != w["rank"] or a["pid"] != w["pid"] or a["stage"] != "clean"
                       or a["epoch"] + 1 != w["epoch"] or a["lineage"] != source.get("parent_lineage", [])
                       for a, w in zip(aborted, active["workers"]))):
            raise ValueError("unverified retry restoration")
        rows = expand(retry["probe_rows"])
    if active["plan"]["probe_rows"] != rows or undo and undo["plan"]["probe_rows"] != rows:
        raise ValueError("retry inputs do not match final verification")
    return rows


def _checkpoint_ok(engine, action):
    """Bind the saved baseline to the same workers, trial and graph generation."""
    key = engine.get("trial_graphs")
    workers = engine.get("workers", ())
    if key is None:
        return not any(w.get("graph", {}).get("retained_baseline") for w in workers)
    if (action != "trial" or not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key)
            or not workers or not engine["plan"].get("recapture")):
        return False
    restored = engine["restoration"]["workers"]
    if len(restored) != len(workers):
        return False
    for a, b in zip(workers, restored):
        old, new = a["graph"], b["graph"]
        if (old.get("retained_baseline") != key or new.get("restored_baseline") != key
                or old.get("restored_baseline") or new.get("retained_baseline")
                or a["pid"] != b["pid"] or a["rank"] != b["rank"]
                or old["kind"] != "full" or new["kind"] != "full"
                or old["rebuilds"] != new["rebuilds"] or old["descriptors"] != new["descriptors"]
                or old.get("pending_retirements") or new.get("pending_retirements")):
            return False
    return True


def verified(engine, plan, action, prior=None, *, compare_only=False, pending=False):
    """A success code alone cannot certify restored or uninstrumented execution."""
    from ..live.family import evidence_groups, local_targets, matches_owner, source_owner
    source, spec = plan["source"], plan["spec"]
    owner = source.get("owner", "worker")
    parents = source.get("parent_lineage", [])

    def sample(data):
        value, scores = data["output"], data["logits"]
        if not (_hex(value) and worker_count and type(scores) is list and len(scores) == worker_count
                and all(_hex(s) for s in scores)):
            raise ValueError("incomplete canary")
        return {"output": value, "logits": scores}

    def recording_keys(graph, removed):
        owners = source.get("parent_capture_owners") if removed else plan["runtime"].get("capture_owners")
        return capture_keys(graph, owners)

    def joint_ok(stats, graph, removed):
        from ..live.branch_calls import direct_branches, peer_kernels, peers_reached, unselected
        from .changes import _closure, driver_helpers, verified_parameters
        from ..live.graph_runtime import CAPTURE_DRIVER
        item = stats["joint"]
        if item.get("restored_bindings", {}) != source.get(
                "parent_restored_bindings" if removed else "restored_bindings", {}):
            return False
        from .owned_state import verified as scratch_verified
        if not scratch_verified({} if removed else source.get("owned_state", {}), item.get("workspaces", [])):
            return False
        roots = {d["module"] + "." + d["qualname"] for d in source["definitions"]}
        helpers = {d["symbol"] for d in source["changes"]
                   if d["kind"] == "python" and d["operation"] in ("add", "modify")} - roots
        artifacts = source.get("parent_artifacts" if removed else "artifacts", {})
        parent = source.get("parent_joint") if removed else None
        native = {d["symbol"] for d in source["changes"] if d["kind"] == "native"}
        launches = source["launches"]
        if parent:
            helpers, native, launches = set(parent["helpers"]), set(parent["native"]), parent["launches"]
        pinned = (parent or source).get("helper_digests", {})
        if item.get("helper_digests", {}) != pinned or not pinned.keys() <= helpers:
            return False
        skipped = unselected(item)
        for name in skipped & artifacts.keys():
            row = artifacts[name]
            image = item.get("host_images", {}).get(name, {})
            if (row.get("binding") != "pybind11" or "program" in row
                    or image.get("host_sha256") != row["sha256"]
                    or any(image.get(k) != row[k] for k in ("module", "entry"))):
                return False
        if (item.get("native", {}) != {k: row["sha256"] for k, row in artifacts.items() if k not in skipped}
                or native != artifacts.keys()
                or not parent and bool(artifacts) != ("L3" in plan["runtime"]["levels"])):
            return False
        helpers.update(artifacts)
        sites = source.get("parent_executor_sites" if removed else "executor_sites", ())
        expected_executors = {path + "@executor" for path in sites}
        helpers.update(expected_executors)
        specializations = item.get("executor_specializations", {})
        compiled = item.get("compiled_programs", 0)
        if (specializations.keys() != expected_executors
                or any(type(n) is not int or n < 1 for n in specializations.values())
                or type(compiled) is not int or not 0 <= compiled <= sum(specializations.values())
                or bool(compiled) != bool(expected_executors)):
            return False
        expected_views = [(key.rpartition(".")[0], view["tensor"], view["array"])
                          for method in source.get("private_methods", {}).values()
                          for key in method["receivers"] for view in method["views"]]
        views = item.get("cpu_mirrors", [])
        if ([(v["owner"], v["tensor"], v["array"]) for v in views] != expected_views
                or any(v["dtype"] not in ("int32", "int64") or type(v["nbytes"]) is not int or v["nbytes"] <= 0
                       for v in views) or sum(v["nbytes"] for v in views) > 4 * 1024**2):
            return False
        calls = item["launches"]
        parameters = source["parent_parameters"] if removed else source.get("parameters", {})
        if item.get("branch_reads"):
            eligible = parent.get("branch_sites", ()) if parent else direct_branches(
                source, eager=bool(source.get("jit_observers")) and not plan["runtime"].get("recapture"))
            peers = parent.get("branch_peers", {}) if parent else peer_kernels(source)
            if not item["branch_reads"].keys() <= set(eligible) or not peers_reached(peers, calls, skipped):
                return False
        if skipped and (owner != "worker" or source.get("validation") == "cold_target"
                        or "recompile_aot" in plan["runtime"].get("actions", ()) and not removed):
            return False
        if (set(item["helpers"]) != helpers or set(calls) != set(launches)
                or not verified_parameters(parameters, item.get("parameters", {})) or item.get("parameter_misses", 0)
                or any(type(n) is not int or n <= 0 for name, n in calls.items() if name not in skipped)
                or any(type(n) is not int or n <= 0 for name, n in item["helpers"].items() if name not in skipped)
                or item["probes"] != 0 or item["retired_calls"] != 0 or item["unidentified"] != 0
                or sum(item["binaries"].values()) != sum(calls.values())):
            return False
        captured = set(plan["runtime"].get("capture_targets", []))
        graph_roots = {d["module"] + "." + d["qualname"] for d in source["definitions"]
                       if captured.intersection(d["receivers"])}
        drivers = {d["module"] + "." + d["qualname"] for d in source["definitions"]
                   if CAPTURE_DRIVER in captured and CAPTURE_DRIVER in d["receivers"]}
        controls = (set(parent.get("driver_helpers", ())) if parent else
                    driver_helpers(source["dependencies"], graph_roots, drivers, pinned))
        observed = item.get("driver_helpers", {})
        if (observed.keys() != controls or controls and stats.get("driver_calls") != 1
                or any(type(n) is not int or not 0 < n <= item["helpers"][name] or item["captures"][name] != 0
                       for name, n in observed.items())):
            return False
        expected = (set(parent.get("in_graph", ())) if parent else
                    _closure(source["dependencies"], graph_roots) & (helpers | calls.keys()) - controls)
        if not removed and "recompile_aot" in plan["runtime"].get("actions", ()):
            if (set(pinned) != helpers or helpers - expected or native or sites or controls
                    or stats["aot"].get("helpers", {}) != item["helpers"]):
                return False
            expected -= helpers
        if parent:
            captured = set(source.get("parent_capture_targets", ()))
        expected.update(path + "@executor" for path in sites if path in captured)
        if set(item["in_graph"]) != expected:
            return False
        if item.get("boundary_kernels"):
            from ..live.paths import boundary_kernels
            allowed = parent.get("boundary_kernels", []) if parent else boundary_kernels(source)
            if allowed != item["boundary_kernels"]:
                return False
        if expected:
            from ..live.paths import recording_scope
            recording_scope(item, recording_keys(graph, removed), graph["rebuilds"], skipped=skipped)
        return True

    def workers(result, removed=False):
        from ..live.branch_calls import skipped_on_all
        from ..live.device_probe import verified as device_verified
        publication = prior.get("engine", prior) if action == "rollback" else engine
        scope = publication.get("operator_only", ())
        if owner == "worker" and (parents if removed else source.get("strategy") == "joint_update"):
            skipped = skipped_on_all(result["workers"])
            if not removed and result.get("unexercised", []) != skipped:
                return False
        elif result.get("unexercised"):
            return False
        if scope and (owner != "worker" or plan["runtime"].get("recapture")
                      or source.get("validation") == "cold_target"):
            return False
        for rank, w in enumerate(result["workers"]):
            if removed and source.get("owned_state"):
                from .owned_state import retired
                held = publication["workers"][rank]
                if (held["pid"] != w["pid"] or not retired(source["owned_state"],
                        held["active"]["stats"]["joint"]["workspaces"], w.get("retired_workspace"))):
                    return False
            if removed and scope:
                checks = publication["workers"][rank]["active"]["stats"]["device_checks"]
                if (w["pid"] != publication["workers"][rank]["pid"] or sorted(checks) != list(scope)
                        or w.get("device_restored") != {k: r["before"] for k, r in checks.items()}):
                    return False
            elif not removed and not device_verified((w.get("active") or {}).get("stats", {}),
                                                      w.get("receivers", []), scope, sealed=True):
                return False
        if owner == "engine":
            if (plan["runtime"].get("owner") != "engine" or len(result["workers"]) != worker_count
                    or any(w["rank"] != i or w["ok"] is not True or w["stage"] != "clean"
                           or w["lineage"] or w["active"] is not None for i, w in enumerate(result["workers"]))):
                return False
        if plan["runtime"].get("recapture"):
            from ..live.graph_runtime import verified_transition
            if not verified_transition(result, plan["runtime"], publication if removed else None):
                return False
            targets = local_targets(spec["targets"], False)
            capture = set(plan["runtime"].get("capture_targets", targets))
            if removed:
                targets = local_targets(sorted(key for group in source.get("parent_receivers", [])
                                               for key in group), False)
                capture = set(source.get("parent_capture_targets", ()))
            probes = result["after"] if removed else result["unwrapped"]
            if not removed and "recompile_aot" in plan["runtime"].get("actions", ()):
                from ..live.aot_shapes import consistent
                if not consistent(result["workers"], (result.get("branches") or {}).get("rows", ())):
                    return False
            for i, row in enumerate(result["workers"]):
                graph = row["graph"]
                shapes = evidence_keys(graph)
                if (not shapes or graph["ready"] is not True or graph["kind"] not in ("full", "segmented", "mixed")
                        or not _coverage(graph["replays"], shapes) or graph["replays"] != probes["replay"][i]
                        or not _coverage(result["after"]["replay"][i], shapes)
                        or (not removed or capture) and not capture_ok(
                            row, targets, recording_keys(graph, removed), capture,
                            aot=not removed and "recompile_aot" in plan["runtime"].get("actions", ()))):
                    return False
        return (result["validation"]["snapshot"] == source["snapshot"] and
                all(group_ok(result[role], role == "engines", count, size, removed)
                    for role, (count, size) in groups.items()))

    def group_ok(rows, core, count, size, removed):
        if not count or not size or not isinstance(rows, list) or len(rows) != count:
            return False
        for rank, row in enumerate(rows):
            if (row["ok"] is not True or type(row["rank"]) is not int or row["rank"] != rank
                    or row["stage"] != "clean" or not matches_owner(plan, row, core, restored=removed)):
                return False
            if owner == "mixed" and removed:
                prior_result = engine if action == "trial" else prior.get("engine", prior)
                previous = prior_result["engines" if core else "workers"][rank]
                same_process = (previous["pid"], previous["epoch"] + 1) == (row["pid"], row["epoch"])
                # Retained successors can have advanced and rolled back between
                # a publication and an explicit undo. Trials have no such gap.
                if action == "trial" and not same_process:
                    return False
                if row["pid"] != previous["pid"] or row["epoch"] <= previous["epoch"]:
                    return False
            active = row["active"]
            if removed and not parents:
                if active is not None or row["lineage"]:
                    return False
                continue
            stats = active["stats"]
            hits = stats["member_calls"]
            inactive = stats.get("member_recordings", {}).get("inactive", {})
            isolated = stats.get("member_recordings", {}).get("capture_only")
            if isolated and not removed:
                from ..live.branch_calls import direct_branches
                branches = direct_branches(source)
                declarations = {d["module"] + "." + d["qualname"] for d in source["definitions"]
                                if list(d["receivers"]) == [isolated]}
                symbols = stats["joint"]["in_graph"]
                if (core or len(declarations) != 1 or not symbols
                        or any(k not in branches or branches[k][0] not in declarations for k in symbols)):
                    return False
            watched = source.get("parent_jit_observers" if removed else "jit_observers", {})
            if watched or stats.get("jit_observers"):
                from ..live.jit_scope import verified_observers
                from ..live.branch_calls import dormant_entry
                if (core or inactive or watched != stats.get("jit_observers")
                        or not verified_observers(stats, watched)
                        or len(hits) != len(watched) or not (any(hits) or dormant_entry(stats))):
                    return False
            if inactive:
                # Reconcile the live probe group with the signed source
                # partition. A hit in another function cannot justify a skip.
                groups_by_def = (source["parent_receivers"] if removed else
                                 [d["receivers"] for d in source["definitions"]])
                if (core or not plan["runtime"].get("recapture") or not isinstance(inactive, dict)
                        or any(not any(site in g and peer in g for g in groups_by_def)
                               for site, peer in inactive.items())):
                    return False
                ordered = local_targets(sorted(s for group in groups_by_def for s in group), False)
                if len(ordered) != len(hits) or any(not value and key not in inactive
                                                    for key, value in zip(ordered, hits)):
                    return False
            strategy = "swap_definition" if core else source.get("parent_strategy" if removed else "strategy",
                                                                 "swap_definition")
            expected_site = source["parent_site"] if removed else spec["site"]
            expected_lineage = parents if removed else [*parents, spec["variant"]]
            definitions = source["parent_definitions"] if removed else len(source["definitions"])
            targets = source["parent_targets"] if removed else size
            if owner == "mixed":
                members = source["parent_receivers"] if removed else [m["receivers"] for m in source["definitions"]]
                owned = [paths for paths in members if paths and local_targets(paths, core) == tuple(paths)]
                definitions = len(owned)
                if not owned or (not removed and sum(map(len, owned)) != size):
                    return False
                targets = sum(map(len, owned))
            if (strategy not in ("swap_definition", "joint_update") or stats["strategy"] != strategy
                    or strategy == "joint_update" and not joint_ok(stats, row["graph"], removed)
                    or active["site"] != expected_site or active["digest"] != expected_lineage[-1]
                    or row["lineage"] != expected_lineage
                    or stats["sealed"] is not True or stats["installed"] is not True
                    or stats["current"] is not True or stats["errors"] != 0
                    or stats["definitions"] != definitions or len(hits) != targets
                    or not all(type(v) is int and (v > 0 or v == 0 and (inactive or watched)) for v in hits)
                    or stats["calls"] != sum(hits)):
                return False
        return True

    def restored(result, baseline):
        check = result["validation"]
        return (check["basis"] == ("previous" if parents else "startup") and check["matches_baseline"] is True
                and check["matches_target"] is None and sample(result["after"]) == baseline
                and workers(result, removed=True))

    try:
        if not _checkpoint_ok(engine, action):
            return False
        if "native_build" in source:
            from .native_build import verified_build
            if not verified_build(source):
                return False
        if owner != source_owner(spec) or plan["runtime"].get("owner", "worker") != owner:
            return False
        if pending and (action != "apply" or engine.get("code") != "VERIFIED_PENDING"):
            return False
        if not pending and source.get("history_policy") == "single" and action != "trial":
            from ..live.definition_history import check_retirement
            roles = [k[:-1] for k in evidence_groups(plan)]
            publication = prior.get("engine", prior) if action == "rollback" else engine
            try:
                check_retirement(publication, [*parents, spec["variant"]], roles)
            except RuntimeError:
                return False
            if action == "rollback":
                parents = parents[-1:]
        contract = plan.get("verification")
        if contract and contract.get("mode") == "LIGHT":
            from ..verifier.application import confirm, reverses
            if (not confirm(engine, trial=action == "trial", contract=contract)
                    or action == "rollback" and not reverses(engine, prior)):
                return False
            applied = engine["verification"]["plan"]
            if (applied["spec"] != spec or applied["undo"] != (action == "rollback")
                    or engine["validation"]["snapshot"] != source["snapshot"]
                    or (applied["parent"] if action == "rollback" else applied["candidate"]) != spec["variant"]
                    or (applied["candidate"] if action == "rollback" else applied["parent"])
                    != (parents[-1] if parents else "base") or source.get("approved_pin")):
                return False
            groups = evidence_groups(plan)
            for side, removed in [(engine, action == "rollback")] + (
                    [(engine["restoration"], True)] if action == "trial" else []):
                for role, (count, size) in groups.items():
                    if not group_ok(side[role], role == "engines", count, size, removed):
                        return False
                    for row in side[role]:
                        if (not matches_owner(plan, row, role == "engines", restored=removed)
                                or row["lineage"] != (parents if removed else [*parents, spec["variant"]])):
                            return False
            return True
        if contract and action in ("apply", "trial"):
            from ..verifier.session import confirm
            if not confirm(engine, trial=action == "trial", contract=contract):
                return False
        groups = evidence_groups(plan)
        worker_count = (groups["workers"][0] if "workers" in groups else
                        sum(label.startswith("worker:") for label in plan["verify"]))
        rows = _verified_rows(engine, plan, action, prior)
        # Independent cold references have their own fixed workload. They do
        # not authorize a proof for additional, unmeasured input branches.
        probes = ({} if source.get("validation") == "cold_target" else
                  {key: plan["runtime"].get(key, False) for key in SAMPLING_PROBES})
        if engine.get("compare_only", False) is not compare_only or compare_only and action != "trial":
            return False
        if not _branch_checks(engine, rows, undo=action == "rollback", compare_only=compare_only, **probes):
            return False
        if action == "rollback":
            if rows and not _same_branch_checks(prior.get("engine", prior)["branches"], engine["branches"]):
                return False
            return restored(engine, sample(prior.get("engine", prior)["before"]))
        baseline, candidate = sample(engine["before"]), sample(engine["after"])
        check = engine["validation"]
        tolerance = bool(contract and contract["accuracy"]["mode"] == "tolerant"
                         and engine.get("verification") and engine["after"].get("numeric_window")
                         and check.get("accuracy", {}).get("status") == "PASS"
                         and check.get("exact_match") == (candidate == baseline))
        if (check["basis"] != source["validation"] or check["pin"] != source.get("approved_pin")
                or check["matches_baseline"] is not (candidate == baseline or tolerance)
                or sample(engine["unwrapped"]) != candidate or not workers(engine)):
            return False
        if check["basis"] == "cold_target":
            meta = check["reference"]
            if (check["matches_target"] is not True or digest(meta) != check["pin"]
                    or meta["snapshot"] != source["snapshot"] or meta["receivers"] != digest(spec["targets"])
                    or engine.get("graph_transition") and not matches_graph_target(meta, engine["workers"])
                    or candidate != meta["canary"]):
                return False
        elif check["matches_target"] is not None or candidate != baseline and not tolerance:
            return False
        if action == "trial":
            restore = engine["restoration"]
            if (not _branch_checks(restore, rows, undo=True, compare_only=compare_only,
                                   original=engine.get("branches"), **probes) or rows and not compare_only and
                    not _same_branch_checks(engine["branches"], restore["branches"])):
                return False
            return sample(restore["before"]) == candidate and restored(restore, baseline)
        return action == "apply"
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError, RecursionError):
        return False


def context(c, workers, snapshot, targets):
    from ..live.reference import _version
    cfg = c.client.vllm_config
    model = cfg.model_config
    hf = getattr(model, "hf_config", None)
    group = getattr(c, "group", None)
    ranks = {"dp": group.dp, "width": group.width} if group else {}
    return {
        "format": _FORMAT, "deployment": os.environ[_PROFILE], "launch": os.environ[_LAUNCH],
        **ranks,
        "snapshot": snapshot, "receivers": digest(targets),
        "model": digest(json.loads(hf.to_json_string(use_diff=False)) if hf else None),
        "tp": c.tp, "dtype": str(getattr(model, "dtype", None)), "max_model_len": model.max_model_len,
        "graph": workers[0]["graph"].get("kind"), "shapes": workers[0]["graph"]["shapes"],
        **({"descriptors": workers[0]["graph"]["descriptors"]} if workers[0]["graph"].get("descriptors") else {}),
        "task_queue": os.getenv("TASK_QUEUE_ENABLE"),
        "versions": {k: _version(k) for k in
                     ("vllm", "vllm-ascend", "torch", "torch-npu", "vllm-ascend-hotreload")},
    }


def matches_graph_target(meta, workers):
    """Every rebuilt graph must match the separately booted target, including its padding."""
    return bool(workers and meta.get("graph") == "full" and meta.get("descriptors") and all(
        w["graph"].get("kind") == "full" and w["graph"].get("shapes") == meta["shapes"]
        and w["graph"].get("descriptors") == meta["descriptors"] for w in workers))


def _driver_extension(actual, meta, targets):
    from ..live.graph_runtime import CAPTURE_DRIVER
    if (CAPTURE_DRIVER not in targets or actual.get("receivers") != digest(targets)
            or meta.get("receivers") != actual["receivers"]
            or actual.get("graph") != "full" or meta.get("graph") != "full"
            or not actual.get("descriptors") or type(meta.get("descriptors")) is not dict
            or type(meta.get("shapes")) is not list or not all(type(n) is int and n > 0 for n in meta["shapes"])):
        return False
    # Only a strict superset admits the exact same canonical workload as
    # the independent reference. Existing descriptors must not be redefined.
    return (set(actual["shapes"]) < set(meta["shapes"])
            and all(meta["descriptors"].get(k) == row for k, row in actual["descriptors"].items()))


def expected(c, workers, spec):
    from ..live.transaction import _require
    parts = spec["site"].split(".")
    if os.getenv(_DIRECTORY):
        try:
            data = _lookup(decode(os.environ[_DIRECTORY].encode()), parts[1],
                           {"profile": os.environ[_PROFILE], "launch": os.environ[_LAUNCH]})
        except (OSError, ValueError, RecursionError):
            _require(False, "cold target is unavailable or invalid")
    elif os.getenv(_APPROVED):
        data = decode(os.environ[_APPROVED].encode())
    else:
        _require(len(parts) == 3, "cold target approval missing")
        return None
    meta = data["evidence"]
    actual = context(c, workers, parts[1], spec["targets"])
    extension = _driver_extension(actual, meta, spec["targets"])
    if extension:
        # Recheck the deferred fields on *every* rank before running a canary.
        actual.update(shapes=meta["shapes"], descriptors=meta["descriptors"])
    _require(not c.history and not getattr(c, "pair_probe", None)
             and len(parts) == 4 and parts[3] == data["pin"]
             and digest(meta) == data["pin"] and meta == {**actual, "canary": meta["canary"]},
             "cold source, runtime or receivers differ")
    return {"pin": data["pin"], "evidence": meta, **({"graph_extension": True} if extension else {})}


def boot_targets(runner, worker=None, *, compiled=False, graphs=False):
    from ..live.definitions import _compiled_body
    from ..live.discovery import discover_definition
    from .source import _definition
    from .ipc import MANAGED
    import inspect
    root = Path(os.environ[MANAGED]) / "cold"
    data = decode(os.environ[_BOOT].encode())
    if data.get("artifacts"):
        from .boot import inspect_worker
        from ..live.cold_program import check
        from ..live.extensions import entry_point
        import sys
        status = inspect_worker()
        for symbol, row in data["artifacts"].items():
            owner, _, alias = symbol.rpartition(".")
            name = row["module"]
            if (status["snapshot"] != data["snapshot"] or status["modules"].get(name) != "loaded"
                    or status["modules"].get(owner) != "loaded"
                    or vars(sys.modules[owner]).get(alias) is not (
                        check(sys.modules[name], row) if "program" in row
                        else entry_point(sys.modules[name], row, symbol))):
                raise ValueError("cold extension differs from the pinned snapshot: " + symbol)
    targets = set()
    checked = set()
    for identity in data["identities"]:
        sites, row = discover_definition(runner, identity, worker=worker, compiled=compiled, graphs=graphs)
        keys = row["matches"]
        if not keys or targets.intersection(keys):
            raise ValueError(f"missing or ambiguous cold Worker method: {row.get('diagnostics', [])[:1]}")
        for key in keys:
            f = _definition(sites[key].method)
            if f in checked:
                continue
            if not Path(inspect.getsourcefile(f)).resolve().is_relative_to(root):
                raise ValueError("cold Worker did not import the private snapshot")
            _compiled_body(f, identity)
            checked.add(f)
        targets.update(keys)
    return {"snapshot": data["snapshot"], "targets": sorted(targets)}


async def calibrate(c, *, on_busy):
    from ..live import transaction as tx
    from . import progress

    tx._require(os.getenv(_BOOT) and os.getenv(_PROFILE) and not c.history and not c.epoch
                and not c.code_epoch and not getattr(c, "pair_probe", None),
                "requires an independent cold Worker deployment")
    if on_busy == "refuse" and (c.gate.requests or getattr(c.client, "get_num_unfinished_requests", lambda: 0)()):
        raise tx.Refused("BUSY: service has outstanding requests")
    progress.mark(c, "drain", phase="admission")
    if c.group:
        await tx.sched(c)  # establish every core identity before touching admission
    settings = await tx._drain(c)
    try:
        workers = await tx.ranks(c, "status")
        tx._healthy(c, workers)
        tx._graph_scope(c, workers)
        rows = await tx.ranks(c, "boot_targets")
        targets = rows[0]["targets"]
        snapshot = decode(os.environ[_BOOT].encode())["snapshot"]
        tx._require(targets and all(r["targets"] == targets and r["snapshot"] == snapshot for r in rows),
                    "cold Worker inventories differ")
        meta = context(c, workers, snapshot, targets)
        workload = tx.verification_plan(c, workers[0]["graph"], settings)
        samples = []
        for step in ("first_sample", "repeat_sample"):
            progress.mark(c, step, phase="reference")
            measured = await tx.verify(c, workload)
            samples.append({k: measured[k] for k in ("output", "logits")})
        tx._require(samples[0] == samples[1], "unstable cold target")
        tx._healthy(c, await tx.ranks(c, "status"))
        await tx._confirm_drain(c)
    except tx.Refused:
        await tx._release(c)
        c.gate.open = True
        raise
    await tx._release(c)
    c.gate.open = True
    meta["canary"] = samples[0]
    return {"code": "REFERENCE", "evidence": meta, "first": samples[0], "repeat": samples[1],
            "pin": digest(meta), "receiver_count": len(targets)}

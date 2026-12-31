"""Validate rank acknowledgements, execution proof, tokens and post-seal identities."""
from .model import FAIL, PASS, VERSION, digest


def _binding(row):
    active = row["active"]
    if row["probe_active"] is not False:
        raise ValueError("observation window is still open")
    if active is None:
        return {"digest": "base", "receivers": []}
    stats = active["stats"]
    joint = stats.get("joint", {})
    if (stats["current"] is not True or stats["installed"] is not True or stats["sealed"] is not True
            or stats.get("errors") or joint.get("probes") or stats.get("probes")):
        raise ValueError("binding is incomplete or instrumented")
    return {"digest": active["digest"], "site": active["site"], "variant": active["variant"],
            "receivers": row["receivers"], "parameters": joint.get("expected_parameters", {})}


def _graph(row):
    if row["role"] != "worker":
        return None
    state = row["graph"]
    if state["ready"] is not True or type(state["rebuilds"]) is not int:
        raise ValueError("graph is not ready")
    return {"generation": state["rebuilds"],
            "layout": digest([state.get(k) for k in ("kind", "shapes", "descriptors", "owners")]),
            "entries": digest(state.get("entries"))}


def matching_replays(graph, expected, terminal=None):
    """Compare actual per-descriptor receipts. Totals or missing keys are not proof."""
    from .session import _graphs

    labels = set(_graphs(graph))
    dispatch = graph.get("replays")
    values = [dispatch, expected]
    if graph.get("kind") == "full":
        values.append(graph.get("terminal_replays"))
        if terminal is not None:
            values.append(terminal)
    return bool(labels) and all(
        isinstance(counts, dict) and set(counts) == labels
        and all(type(value) is int and value > 0 for value in counts.values())
        and counts == dispatch for counts in values
    )


def _identity(row):
    if (row["ok"] is not True or type(row["rank"]) is not int or type(row["pid"]) is not int
            or row["pid"] <= 0 or type(row["epoch"]) is not int):
        raise ValueError("invalid participant")
    return {k: row[k] for k in ("role", "rank", "pid")}


def _requirements(proposals, initial, parent):
    items = []
    for role, proposal in proposals.items():
        for rank, start in enumerate(initial[role]):
            if (start["rank"] != rank or start["role"] != role or start["stage"] != "clean"
                    or start["verification_tx"] is not None or _binding(start)["digest"] != parent):
                raise ValueError("unconfirmed starting publication")
            items.append({**_identity(start), "epoch": start["epoch"], "graph": _graph(start),
                          "lineage": start["lineage"], "rebuild": bool(proposal["recapture"]),
                          "binding": _binding(start),
                          **({"capture_owners": proposal["capture_owners"]} if proposal.get("capture_owners") else {}),
                          **({"decode_layers": proposal["decode_layers"]} if proposal.get("decode_layers") else {})})
    if not items:
        raise ValueError("empty application scope")
    return items


def _evidence(plan, groups, *, committed=False, recovery=False):
    observed = []
    counts = {}
    for expected in plan["participants"]:
        role, rank = expected["role"], expected["rank"]
        if rank != counts.get(role, 0):
            raise ValueError("incomplete rank set")
        counts[role] = rank + 1
        row = groups[role][rank]
        who = _identity(row)
        if (any(expected[k] != v for k, v in who.items()) or row["epoch"] != expected["epoch"] + int(committed)
                or row["stage"] != ("clean" if committed or recovery else "built")
                or row["verification_tx"] != (None if committed or recovery else plan["tx"])):
            raise ValueError("participant identity, epoch, stage or transaction mismatch")
        lineage = expected["lineage"]
        if not recovery:
            lineage = lineage[:-1] if plan["undo"] else [*lineage, plan["candidate"]]
        binding = _binding(row)
        if ((committed or recovery) and row["lineage"] != lineage
                or recovery and binding != expected["binding"]
                or binding["digest"] != (lineage[-1] if lineage else "base")):
            raise ValueError("wrong installed version or parent")
        if not recovery:
            if binding["digest"] != plan["candidate"]:
                raise ValueError("candidate digest mismatch")
            if not plan["undo"]:
                spec = plan["spec"]
                targets = [k for k in spec.get("targets", ()) if k.startswith("engine.scheduler.") == (role == "engine")]
                if (binding["site"] != spec["site"] or binding["variant"] != spec["variant"]
                        or targets and targets != binding["receivers"]):
                    raise ValueError("candidate scope mismatch")
        graph, start = _graph(row), expected["graph"]
        if graph is not None:
            delta = graph["generation"] - start["generation"]
            if (graph["layout"] != start["layout"] or delta < 0 or not delta and graph != start
                    or not recovery and delta != int(expected["rebuild"])
                    or recovery and plan.get("building") and expected["rebuild"] and delta < 1):
                raise ValueError("wrong graph layout, entries or generation")
        if expected.get("decode_layers") and (not recovery or plan.get("building")):
            from ..contracts import gdn_route
            gdn_route.verify(expected["decode_layers"], plan["spec"], row)
        observed.append({**who, "graph": graph, "binding": binding})
    if counts != {role: len(rows) for role, rows in groups.items()}:
        raise ValueError("unexpected participants")
    return observed


def check(data, parent, candidate, plans, initial, rows, *, recovery=False):
    plan = {"version": VERSION, "tx": data["tx"], "parent": parent, "candidate": candidate,
            "undo": data["undo"], "spec": data["spec"], "building": data.get("building", False),
            "participants": _requirements(plans, initial, parent)}
    evidence = _evidence(plan, rows, recovery=recovery)
    return {"version": VERSION, "mode": "LIGHT", "scope": "execution", "plan": plan,
            "plan_id": digest(plan), "evidence": evidence, "clean": True,
            "status": FAIL if recovery else PASS, "candidate": FAIL if recovery else PASS,
            "recovery": PASS if recovery or plan["undo"] else None, "first_failure": None,
            "active_version": parent if recovery else candidate,
            "execution": None, "accuracy": None, "performance": None}


def proof_id(result):
    return digest([result[k] for k in ("plan_id", "evidence", "execution", "accuracy", "cleanup", "parent_id")])


def _valid_sample(engine, plan, actual):
    from .workloads import Wave
    recipes = engine["light"]["recipes"]
    replicas = engine["light"]["replicas"]
    ranks = actual["selected_ranks"]
    if (not recipes or type(replicas) is not int or replicas < 1 or len(actual["ids"]) != len(recipes)
            or len(ranks) != len(recipes) or digest(actual["ids"]) != actual["tokens"]
            or actual["waves"] != [Wave(**r).key for r in recipes]):
        return False
    raw = []
    for row, wave, values in zip(actual["ids"], recipes, ranks):
        if (not row or not wave["prompts"] or len(row) != replicas * len(wave["prompts"])
                or type(wave["count"]) is not int or not 1 <= wave["count"] <= 3
                or any(len(ids) != wave["count"] or any(type(t) is not int or t < 0 for t in ids) for ids in row)):
            return False
        if wave["scores"]:
            if (len(values) != len(row) or any(len(scores) != wave["count"] or
                    any(type(r) is not int or r <= 0 for r in scores) for scores in values)):
                return False
            raw.append(list(zip(row, values)))
        elif values is not None or plan["spec"]["site"] in ("sample.token_ranks", "sample.log_softmax"):
            return False
        else:
            raw.append(row)
    if digest(raw) != actual["output"]:
        return False
    return True


def _execution(result, engine, groups):
    from . import recovery
    from .report import audit
    plan = result["plan"]
    proof = result["execution"]
    accuracy = result["accuracy"]
    if (not proof or result["proof_id"] != proof_id(result) or not result["parent_id"]
            or result["parent_id"] != engine["light"]["parent_id"]
            or digest(accuracy["expected"]) != digest(engine["before"])
            or digest(accuracy["actual"]) != digest(engine["after"])
            or digest(accuracy["expected"]) != digest(accuracy["actual"])):
        return False
    actual = accuracy["actual"]
    if not _valid_sample(engine, plan, actual):
        return False
    if result["cleanup"] == "rechecked":
        if digest(engine["unwrapped"]) != digest(actual):
            return False
    elif result["cleanup"] != "identity_verified":
        return False
    participants = {(p["role"], p["rank"]): p for p in plan["participants"]}
    if plan["undo"]:
        from .session import _capture_graphs, _graphs, _roots
        recovery.validate(proof, plan["tx"])
        if recovery.identity(proof, groups) != result["parent_id"]:
            return False
        for r in proof["rows"]:
            role, rank = r["role"], r["rank"]
            worker = groups[role][rank]
            graph = worker.get("graph", {})
            must_rebuild = participants[role, rank]["rebuild"]
            if (r["generation"] != graph.get("rebuilds") or r["entries"] != digest(graph.get("entries"))
                    or r["rebuilt"] != must_rebuild or set(r["graphs"]) != (set(_graphs(graph)) if must_rebuild else set())
                    or must_rebuild and set(r.get("capture_graphs", r["graphs"])) != set(
                        _capture_graphs(graph, participants[role, rank]))
                    or must_rebuild and not matching_replays(graph, r["replays"])
                    or plan["spec"]["kind"] == "python" and
                    not set(_roots(plan["spec"], role)).issubset(r["required"])):
                return False
        return {(r["role"], r["rank"], r["pid"], r["epoch"] + 1) for r in proof["rows"]} == {
            (role, r["rank"], r["pid"], r["epoch"]) for role, rows in groups.items() for r in rows}
    if (proof["kind"] != "candidate" or not proof["clean"] or audit(proof)["status"] != PASS
            or any(proof["plan"][key] != plan[key] for key in ("tx", "candidate", "parent"))):
        return False
    identities = {(r["role"], r["rank"], r["pid"], r["epoch"]) for r in proof["plan"]["targets"]}
    expected = {(r["role"], r["rank"], r["pid"], r["epoch"]) for r in plan["participants"]}
    if identities != expected:
        return False
    from .adapters.triton import obligations
    from .session import _capture_graphs, _graphs, _roots
    replay = {tuple(r["key"][:2]): r["replay"] for r in proof["evidence"]["records"] if r["key"][2] == "graph"}
    required = set()
    for identity, participant in participants.items():
        role, rank = identity
        row = groups[role][rank]
        proposal = engine["plan"]
        graph = row.get("graph", {})
        labels = _graphs(graph) if participant["rebuild"] else ()
        if labels:
            required.add((*identity, "graph", "replay", labels, ()))
            if not matching_replays(graph, replay.get(identity)):
                return False
        if labels:
            labels = _capture_graphs(graph, participant)
        if plan["spec"]["kind"] == "python":
            roots = _roots(plan["spec"], role)
            capture = proposal.get("capture_targets", roots)
            required.update((*identity, "python", name, labels if name in capture else (), ()) for name in roots)
        if proposal["kind"] == "triton" or row["active"]["stats"].get("joint"):
            for name, kind, capture, params in obligations(proposal, row["active"]["stats"]):
                required.add((*identity, kind, name, labels if capture else (), tuple(sorted(params.items()))))
    observed = {(t["role"], t["rank"], t["kind"], t["name"], tuple(t["graphs"]),
                 tuple(map(tuple, t["parameters"]))) for t in proof["plan"]["targets"]}
    if required != observed:
        return False
    for target in proof["plan"]["targets"]:
        row = groups[target["role"]][target["rank"]]
        if (target["generation"] != row.get("graph", {}).get("rebuilds", 0)
                or target["sample"] != digest(actual["waves"])):
            return False
    return True


def confirm_recovery(engine):
    """Audit an abort after an attempted installation, including a failed explicit rollback.

    The correct target on abort is the version serving immediately before
    *this* attempt, even if a rollback was about to move to an older layer.
    """
    from . import recovery
    from .session import _capture_graphs, _graphs, _roots

    try:
        report = engine["verification"]
        plan = report["plan"]
        proof = report["recovery_execution"]
        groups = engine["recovered_participants"]
        detail = engine["light"]
        actual = engine["restored"]
        if (not groups or report["version"] != VERSION or report["mode"] != "LIGHT"
                or report["plan_id"] != digest(plan) or report["status"] != FAIL
                or report["candidate"] != FAIL or report["recovery"] != PASS or report["clean"] is not True
                or report["active_version"] != plan["parent"] or plan["candidate"] is not None
                or report["evidence"] != _evidence(plan, groups, recovery=True)
                or digest(actual) != digest(engine["before"]) or not _valid_sample(engine, plan, actual)
                or report["accuracy"] != {"expected": engine["before"], "actual": actual}
                or not detail["abort_id"] or detail["recovered_id"] != detail["abort_id"]
                or recovery.identity(proof, groups) != detail["abort_id"]):
            return False
        recovery.validate(proof, plan["tx"])
        goals = {(s["role"], s["rank"]):s for s in plan["participants"]}
        if set(goals) != {(r["role"],r["rank"]) for r in proof["rows"]}:
            return False
        for item in proof["rows"]:
            role, rank = item["role"], item["rank"]
            owner, row = goals[role, rank], groups[role][rank]
            graph = row.get("graph", {})
            wanted = owner["rebuild"]
            if (item["pid"] != row["pid"] or item["epoch"] != row["epoch"]
                    or row["observation_tx"] != plan["tx"] or row["synced"] is not True
                    or item["generation"] != graph.get("rebuilds") or item["entries"] != digest(graph.get("entries"))
                    or item["rebuilt"] != (wanted and plan["building"])
                    or set(item["graphs"]) != (set(_graphs(graph)) if wanted else set())
                    or wanted and set(item.get("capture_graphs", item["graphs"])) != set(_capture_graphs(graph, owner))
                    or wanted and not matching_replays(graph, item["replays"])
                    or plan["spec"]["kind"] == "python" and
                    not set(_roots(plan["spec"], role)).issubset(item["required"])):
                return False
        if any(row["recheck"] for group in groups.values() for row in group):
            return (detail.get("recovery_cleanup") == "rechecked"
                    and digest(engine["recovered_unwrapped"]) == digest(actual))
        return detail["recovery_cleanup"] == "identity_verified"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return False


def recovery_id(engine):
    """Bind the admission acknowledgement to the exact recovered participants and sample."""
    return digest(["recovery", engine["verification"], engine["light"]["recovered_id"],
                   engine["recovered_participants"], engine["restored"]])


def recovered_decision(engine, rid, instance, epoch, *, undo):
    return (engine.get("code") == "REJECTED" and engine.get("release_pending") is True
            and engine.get("request_id") == rid and engine.get("instance") == instance
            and engine.get("epoch") == epoch and confirm_recovery(engine)
            and engine["verification"]["plan"]["undo"] is undo)


def reverses(engine, published):
    """An explicit rollback must reverse that publication, even after nested layers."""
    try:
        original = published.get("engine", published)
        first = original["verification"]
        restored = engine["verification"]
        a, b = first["plan"], restored["plan"]
        return (first["mode"] == restored["mode"] == "LIGHT" and not a["undo"] and b["undo"]
                and a["tx"] != b["tx"] and a["spec"] == b["spec"]
                and first["status"] == restored["status"] == PASS
                and first["parent_id"] == restored["parent_id"]
                and a["parent"] == b["candidate"] and a["candidate"] == b["parent"]
                and restored["active_version"] == a["parent"]
                and engine["light"]["reference_id"] == original["light"]["reference_id"]
                and digest(engine["after"]) == digest(original["before"])
                and [(p["role"], p["rank"], p["pid"]) for p in a["participants"]]
                == [(p["role"], p["rank"], p["pid"]) for p in b["participants"]]
                and all(p["epoch"] < q["epoch"] for p,q in zip(a["participants"], b["participants"])))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return False


def confirm(engine, *, trial=False, contract=None):
    """Reconcile the installed evidence against the clean commit acknowledgements."""
    try:
        result = engine["verification"]
        plan = result["plan"]
        roles = {p["role"] for p in plan["participants"]}
        groups = {role: engine[role + "s"] for role in roles}
        if (not groups or result["mode"] != "LIGHT" or result["version"] != VERSION
                or result["plan_id"] != digest(plan) or result["status"] != PASS
                or result["candidate"] != PASS or result["clean"] is not True
                or result["scope"] != "execution" or result.get("first_failure") is not None
                or result["active_version"] != plan["parent" if trial else "candidate"]
                or result["performance"] is not None or not _execution(result, engine, groups)
                or result["evidence"] != _evidence(plan, groups, committed=True)):
            return False
        if contract:
            spec = plan["spec"]
            expected = {role: sum(label.split(":")[0] == role for label in contract["participants"])
                        for role in ("engine", "worker")}
            if (contract["version"] != VERSION or contract["mode"] != "LIGHT"
                    or contract["objects"] != (spec.get("targets") or [spec["site"]])
                    or {k: v for k, v in expected.items() if v} != {k: len(v) for k, v in groups.items()}):
                return False
        if trial:
            restored = engine["restoration"]
            reverse = restored["verification"]["plan"]
            if (not engine["baseline_restored"] or result["recovery"] != PASS or not reverse["undo"]
                    or reverse["parent"] != plan["candidate"] or reverse["candidate"] != plan["parent"]
                    or reverse["spec"] != plan["spec"] or reverse["tx"] == plan["tx"]
                    or engine["light"]["reference_id"] != restored["light"]["reference_id"]
                    or result["parent_id"] != restored["verification"]["parent_id"]
                    or digest(engine["before"]) != digest(restored["after"])
                    or [(p["role"], p["rank"], p["pid"], p["epoch"] + 1) for p in plan["participants"]]
                    != [(p["role"], p["rank"], p["pid"], p["epoch"]) for p in reverse["participants"]]
                    or not confirm(restored, contract=contract)):
                return False
        return True
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return False

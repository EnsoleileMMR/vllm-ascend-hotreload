"""Short-lived observation window owned by the executor while admission is closed."""
from __future__ import annotations

from time import monotonic

from .accuracy import compare_sample
from .model import EvidenceBundle, FAIL, INCONCLUSIVE, PASS, VERSION, digest
from .planning import configured, plan
from .report import audit, package


def _graphs(graph):
    return tuple(sorted(graph.get("descriptors", {}))) or tuple(map(str, graph.get("shapes", ())))


def _capture_graphs(graph, proposal):
    """Only recorded calls may be scoped to a proven receiver tree."""
    if not proposal.get("capture_owners"):
        return _graphs(graph)
    from ..live.graph_runtime import capture_keys
    return tuple(sorted(capture_keys(graph, proposal["capture_owners"])))


def _roots(proposal, role):
    if not proposal.get("targets"):
        return [proposal["site"]]
    return [k for k in proposal["targets"] if k.startswith("engine.scheduler.") == (role == "engine")]


def _brief(sample):
    return {k: sample[k] for k in ("basis", "output", "tokens", "sample_scores", "logits", "values", "values_id",
                                   "numeric", "numeric_window") if k in sample}


class Session:
    """Requirements come from the resolver, never from a list of successful hits."""

    def __init__(self, tx, parent, candidate, plans, initial, built, sample, *, custom=None, started=None, light=False):
        self.started = monotonic() if started is None else started
        self.plans = plans
        self.built = built
        self.sample = digest(sample)
        self.custom = custom
        requirements = []
        deployment = {"plans": plans, "waves": sample, "custom": custom, "graphs": []}
        for role, proposal in plans.items():
            if len(initial[role]) != len(built[role]):
                raise ValueError("participant set changed")
            for before, row in zip(initial[role], built[role]):
                if any(before[k] != row[k] for k in ("rank", "pid", "epoch")):
                    raise ValueError("participant identity changed")
                graph = row.get("graph", {})
                labels = _graphs(graph)
                generation = before.get("graph", {}).get("rebuilds", 0) + int(proposal["recapture"])
                owner = dict(role=role, rank=before["rank"], pid=before["pid"], epoch=before["epoch"],
                             generation=generation)
                if labels and (not light or proposal["recapture"]):
                    deployment["graphs"].append([role, before["rank"], graph.get("descriptors"), graph.get("entries")])
                    requirements.append(dict(**owner, name="replay", kind="graph", graphs=labels, sample=self.sample))
                labels = _capture_graphs(graph, proposal) if labels else ()
                stats = row["active"]["stats"]
                roots = _roots(proposal, role)
                captures = proposal.get("capture_targets", roots) if proposal["recapture"] else ()
                if proposal["kind"] == "python":
                    for key in roots:
                        expected = labels if key in captures else ()
                        routes = stats.get("member_recordings")
                        if expected and routes and routes.get("warmup"):
                            # v0.2 dispatch can select a single receiver in a
                            # subset of buckets. Never infer absence from a
                            # missed capture. Require the independent warmup
                            # and the generation-bound, rank-local matrix.
                            from ..live.graph_runtime import capture_ok
                            if not capture_ok(row, roots, set(labels), set(captures)):
                                raise ValueError("unproven capture scope")
                            i = routes["sites"].index(key)
                            expected = tuple(k for k in labels if routes["warmup"][k][i])
                            if not expected:
                                raise ValueError("receiver absent from warmup")
                        requirements.append(dict(**owner, name=key, kind="python", graphs=expected,
                                                 sample=self.sample if key in captures else custom or self.sample))
                if "link_revision" in proposal["actions"] or proposal["kind"] == "triton":
                    from .adapters.triton import obligations
                    for name, kind, capture, parameters in obligations(proposal, stats):
                        requirements.append(dict(**owner, name=name, kind=kind, graphs=labels if capture else (),
                                                 parameters=parameters, sample=self.sample if capture else custom or self.sample))
        policy, budget = configured()
        self.plan = plan(dict(tx=tx, parent=parent, candidate=candidate, deployment=deployment),
                         requirements, policy, budget)

    def collect(self, snapshot, actual, prior=None):
        entries = []
        for t in self.plan.targets:
            role, rank = t.role, t.rank
            proposal = self.plans[role]
            row = snapshot[role][rank]
            if (row["rank"], row["role"]) != (rank, role):
                raise ValueError("unexpected process identity")
            graph = row.get("graph", {})
            active = row["active"]
            stats = active["stats"]
            window = prior if self.custom and t.sample == self.custom else self.built
            base = window[role][rank]["active"]["stats"]
            observed = dict(tx=row["verification_tx"], key=list(t.key), candidate=active["digest"],
                            pid=row["pid"], epoch=row["epoch"], generation=graph.get("rebuilds", 0),
                            current=stats.get("current") is True and active["site"] == proposal["site"]
                            and active["variant"] == proposal["variant"], errors=stats.get("errors", 0))
            if role == "worker":
                observed["synchronized"] = row.get("probe_active") is False and row.get("synced") is True
            if t.kind == "graph":
                observed["replay"] = actual["replay"][rank]
                observed["generation"] = actual["graph_generations"][rank]
                start = self.built[role][rank]["graph"].get("entries")
                if start != actual["graph_entries"][rank] or graph.get("entries") != start:
                    raise ValueError("replay did not use the rebuilt graph entries")
            elif t.kind == "python":
                roots = _roots(proposal, role)
                if proposal.get("targets"):
                    index = roots.index(t.name)
                    observed["delta"] = stats["member_calls"][index] - base["member_calls"][index]
                    if t.graphs:
                        observed["recordings"] = {k: values.get(t.name, 0)
                                                  for k, values in row["member_recordings"].items()
                                                  if k in t.graphs or values.get(t.name, 0)}
                else:
                    observed["delta"] = stats["calls"] - base["calls"]
                    if t.graphs:
                        observed["recordings"] = row["recordings"]
                # Definitions update the original function (including saved bound methods).
                # Instance bindings own one slot, and can intentionally call the original.
                observed["retired"] = stats.get("retired_calls", 0) if observed["current"] else None
            else:
                from .adapters.triton import observe
                observed.update(observe(t, proposal, stats, base, row))
            entries.append(observed)
        p = self.plan
        return EvidenceBundle(p.id, p.tx, p.candidate, tuple(entries))

    def check(self, rows, expected, actual, prior=None):
        proof = self.collect(rows, actual, prior)
        reference = {"expected": _brief(expected), "actual": _brief(actual)}
        result = package(self.plan, proof, reference, elapsed_s=monotonic()-self.started, clean=False)
        return {**result, "mode": "FULL", "scope": "execution"}


def finish(report, sealed, unwrapped, actual):
    """No evidence from an instrumented revision can authorize publication on its own."""
    clean = all(row["active"]["stats"].get("sealed") is True and row["active"]["stats"]["current"]
                and not row["active"]["stats"].get("joint", {}).get("probes")
                and not row.get("probe_active") for group in sealed.values() for row in group)
    stable = _brief(unwrapped)
    exact = all(stable.get(k) == actual.get(k) for k in ("output", "logits", "tokens", "sample_scores"))
    report.update(clean=clean and exact, unwrapped=stable)
    if not report["clean"]:
        report.update(status=FAIL, candidate=FAIL, first_failure={"reason": "SEAL_MISMATCH", "status": FAIL})
        raise ValueError("temporary probes remain installed or unwrapped answers differ")


def unconfirmed(report, reason):
    """A local pass before an uncertain commit cannot certify the live state."""
    report.update(status=INCONCLUSIVE, recovery=INCONCLUSIVE, clean=False, active_version=None)
    if not report.get("first_failure"):
        report["first_failure"] = {"reason": str(reason)[:250], "status": INCONCLUSIVE}


def reject(out, why, restored=False):
    result = out.setdefault("verification", {"version": VERSION, "status": FAIL, "candidate": FAIL})
    if result.get("candidate") == PASS:
        result["candidate"] = FAIL
    result.update(status=result["candidate"], recovery=PASS if restored else INCONCLUSIVE)
    if not result.get("first_failure"):
        result["first_failure"] = {"reason": str(why)[:250], "status": FAIL}


def publication(engine, plan, action, previous=None):
    """Independent controller-side validation of a FULL Worker publication."""
    try:
        contract = plan["verification"]
        spec = plan["spec"]
        current = engine["plan"]
        if (contract["mode"] != "FULL" or contract["version"] != VERSION or
                any(current.get(k) != spec.get(k) for k in ("kind", "site", "variant", "targets")) or
                current["recapture"] != plan["runtime"]["recapture"]):
            return False
        if action == "rollback":
            prior = previous.get("engine", previous)
            if not confirm(prior, contract=contract):
                return False
            parent = prior["verification"]["plan"]["parent"]
            for k in ("output", "logits", "tokens", "sample_scores"):
                if prior["before"][k] != engine["after"][k]:
                    return False
            for role in ("worker", "engine"):
                key = role + "s"
                if len(prior.get(key, [])) != len(engine.get(key, [])):
                    return False
                for first, row in zip(prior.get(key, []), engine.get(key, [])):
                    if (first["rank"] != row["rank"] or first["pid"] != row["pid"] or row["probe_active"]
                            or row["stage"] != "clean" or row["epoch"] <= first["epoch"]
                            or (row["active"] or {}).get("digest", "base") != parent
                            or row["lineage"] != first["lineage"][:-1]):
                        return False
            return True
        if action not in ("trial", "apply") or not confirm(engine, trial=action == "trial", contract=contract):
            return False
        targets = engine["verification"]["plan"]["targets"]
        for role in ("worker", "engine"):
            expected = sum(p.split(":")[0] == role for p in contract["participants"])
            if {t["rank"] for t in targets if t["role"] == role} != set(range(expected)):
                return False
        return True
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return False


def confirm(engine, *, trial=False, contract=None):
    """Check observations and cleanup again before releasing an outer fence."""
    try:
        report = engine["verification"]
        if report.get("mode") == "LIGHT":
            from .application import confirm as applied
            return applied(engine, trial=trial, contract=contract)
        if contract and contract["mode"] != "FULL":
            return False
        if report["status"] != PASS or not report["clean"] or audit(report)["status"] != PASS:
            return False
        plan = report["plan"]
        if contract and any((contract["version"] != plan["version"], contract["accuracy"] != plan["policy"],
                             contract["budget"] != plan["budget"])):
            return False
        if (report["reference"]["actual"] != _brief(engine["after"])
                or report["unwrapped"] != _brief(engine["unwrapped"])):
            return False
        if engine["after"].get("numeric_window"):
            if report["reference"]["expected"] != _brief(engine["before"]):
                return False
            from .model import Policy
            quality = compare_sample(engine["before"], engine["after"], Policy.parse(plan["policy"]))
            if quality["status"] != PASS or engine["validation"].get("accuracy") != quality:
                return False
        if not all(engine["after"][k] == engine["unwrapped"][k] for k in ("output", "tokens", "logits", "sample_scores")):
            return False
        if engine.get("plan", {}).get("decode_layers"):
            from ..contracts import gdn_route
            for side in (engine, engine["restoration"]) if trial else (engine,):
                for worker in side["workers"]:
                    gdn_route.verify(engine["plan"]["decode_layers"], engine["plan"], worker)
        for t in plan["targets"]:
            row = engine[t["role"] + "s"][t["rank"]]
            if (row["pid"] != t["pid"] or row["epoch"] != t["epoch"] + 1 or row["rank"] != t["rank"]
                    or row["active"]["digest"] != plan["candidate"] or not row["active"]["stats"]["sealed"]
                    or row["probe_active"] or row["stage"] != "clean"):
                return False
        if trial:
            restored = engine["restoration"]
            if report["recovery"] != PASS or not engine["baseline_restored"]:
                return False
            if not all(engine["before"][k] == restored["after"][k] for k in ("output", "logits")):
                return False
        return True
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False

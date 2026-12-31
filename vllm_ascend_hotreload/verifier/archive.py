"""Immutable, serving-session evidence independent of the trial LRU and receipt history."""

from dataclasses import dataclass
import hashlib
import json
import os

from . import application, workloads
from .model import digest, encode, VERSION


class Missing(ValueError):
    """A trustworthy decision cannot be derived from this archive."""


def require(value, reason):
    if not value:
        raise Missing(reason)


@dataclass(frozen=True)
class Record:
    data: bytes
    checksum: str

    @classmethod
    def seal(cls, value):
        data = encode(value)
        return cls(data, hashlib.sha256(data).hexdigest())

    def read(self):
        require(hashlib.sha256(self.data).hexdigest() == self.checksum, "verification record checksum mismatch")
        return json.loads(self.data)


def deployment(c):
    config = c.client.vllm_config
    compilation = getattr(config, "compilation_config", None)
    options = ("mode", "cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size",
               "cudagraph_num_of_warmups", "use_inductor", "use_cudagraph", "backend", "splitting_ops")
    # Exclude mutable compilation counters, input buffers and module instances.
    fields = {name: str(getattr(compilation, name, None)) for name in options}
    return digest([c.instance, os.getenv("ASCEND_HOTRELOAD_SESSION"), workloads.model_key(c), fields,
                   bool(config.cache_config.enable_prefix_caching), c.tp, c.history_policy])


def settings_id(settings):
    return digest([settings.get(k) for k in ("epoch", "max_num_active_reqs", "max_num_scheduled_tokens",
                                              "long_prefill_token_threshold", "capacity")])


def version(c):
    from ..live.definition_history import target

    return dict(instance=c.instance, revision=c.epoch, worker=c.active_digest, engine=c.engine_code.active_digest,
                lineage=list(c.code_stack), engine_lineage=list(c.engine_code.code_stack),
                publications=digest(c.history), rollback_target=target(c))


def physical(groups):
    """Compare physical bindings and graph programs, never call counts."""
    facts = []
    for role in sorted(groups):
        for rank, row in enumerate(groups[role]):
            who = application._identity(row)
            require(who["role"] == role and who["rank"] == rank and row["stage"] == "clean"
                    and row["verification_tx"] is None and not row["probe_active"], "unclean rank")
            bound = application._binding(row)
            slots = row.get("active_slots", [] if row["active"] is None else None)
            require(isinstance(slots, list) and
                    (slots[-1]["digest"] if slots else "base") == bound["digest"], "missing active binding evidence")
            graph = row.get("graph", {})
            facts.append(dict(**who, epoch=row["epoch"], storage=digest(row.get("resources")), slots=slots,
                              graph=application._graph(row), keys=sorted(graph.get("entries", {})),
                              kind=graph.get("kind"), binding=bound))
    return facts


def identity(facts):
    # Restoration can rebuild physical programs and advance the code epoch.
    # Owners, effective code, deployment layout and storage must still match.
    return digest([{k: v for k, v in f.items() if k not in ("graph", "epoch")} |
                   {"layout": (f["graph"] or {}).get("layout")} for f in facts])


def _cases(light, expected):
    recipes = light["recipes"]
    require(len(recipes) == len(expected["ids"]) == len(expected["selected_ranks"]) == len(expected["waves"]) > 0,
            "missing deterministic recipes")
    data = {}
    for r, key, ids, ranks in zip(recipes, expected["waves"], expected["ids"], expected["selected_ranks"]):
        wave = workloads.Wave(**r)
        require(wave.key == key and key not in data and (ranks is not None) == wave.scores, "wrong wave identity")
        def matches(rows, lower):
            return bool(rows) and len(rows) == len(wave.prompts) and all(
                len(row) == wave.count and all(type(t) is int and t >= lower for t in row) for row in rows)
        require(matches(ids, 0) and (not wave.scores or matches(ranks, 1)), "incomplete parent token sample")
        data[key] = dict(wave=r, ids=ids, ranks=ranks)
    # A sealed JSON object is sorted by key. Preserve the checked wave order
    # explicitly so that graph replay order and aggregate token digests agree.
    return list(data.items())


def _steps(result):
    return result["steps"] if "steps" in result else [result]


def _rows(result):
    return {role: result[role + "s"] for role in ("worker", "engine") if result.get(role + "s")}


def _key(fact):
    return fact["role"] + ":" + str(fact["rank"])


def _bind(slot):
    return digest([slot["digest"], slot["site"], slot["identities"]])


def _source_events(slot, row):
    if not slot["scope"]["parameters"]:
        return []
    stats = (row["active"] or {}).get("stats", {})
    return stats.get("joint", stats).get("observations", [])


def capture_sites(slot):
    layers = slot.get("decode_layers")
    if not layers:
        return slot["scope"]["graphs"]
    from ..live import gdn_route
    require(type(layers) is int and 0 < layers <= 8192 and slot["site"] == gdn_route.SITE
            and not slot["scope"]["graphs"], "ambiguous fused decode path")
    return [gdn_route.label(i) for i in range(layers)]


def _capture(row, slot, before, proof, *, fresh):
    graph = row.get("graph", {})
    entries = graph.get("entries", {})
    names = capture_sites(slot)
    if not slot["replay"]:
        return None
    if not fresh:
        require(before and before["graph"] == application._graph(row), "unwitnessed graph replacement")
        return before
    require(graph.get("kind") == "full" and entries and names, "no per-object decode capture proof")
    if slot.get("decode_layers"):
        from ..live import gdn_route
        gdn_route.verify(slot["decode_layers"], slot, row)
    records = row.get("member_recordings") or {}
    joint = (row["active"] or {}).get("stats", {}).get("joint", {})
    programs = {}
    for label, program in entries.items():
        counts = dict(records.get(label, {}))
        # A scalar recording delta is attributable only for a single root.
        if not records and len(names) == len(slot["scope"]["required"]) == 1:
            if proof is None:
                require((row.get("active") or {}).get("digest") == slot["digest"],
                        "cannot transfer a recording from a different binding")
            else:
                require(set(proof["in_graph"]) == set(names), "unrelated restoration recording")
            scalar = row.get("recordings") or {}
            require(scalar.keys() == entries.keys() and all(type(n) is int and n > 0 for n in scalar.values())
                    and sum(scalar.values()) <= row["capture_hits"], "invalid single-root recording")
            counts[names[0]] = scalar[label]
        if proof is None:
            counts.update(joint.get("recordings", {}).get(label, {}))
        require(all(type(counts.get(n)) is int and counts[n] > 0 for n in names),
                "missing original capture for a live target")
        require(graph["replays"].get(label, 0) > 0
                and graph["terminal_replays"].get(label) == graph["replays"][label], "unproven decoded program")
        programs[label] = dict(program=digest(program), calls={n: counts[n] for n in names})
    return dict(graph=application._graph(row), programs=programs)


def specialization(event):
    return digest([event["binary"], event["parameters"], event.get("grid")])


def _direct_targets(fact, slot, execution):
    """Demand fresh dispatch when the published request also exercised prefill."""
    names = set(slot["scope"]["required"])
    graph = set(slot["scope"]["graphs"])
    if not graph:
        return sorted(names)
    require(execution.get("kind") == "candidate", "missing publication observation window")
    hits = {}
    for record in execution["evidence"]["records"]:
        role, rank, kind, name, _ = record["key"]
        if (role, rank) != (fact["role"], fact["rank"]) or kind == "graph" or name not in graph:
            continue
        count = record["delta"]
        require(type(count) is int and count >= 0 and name not in hits,
                "ambiguous post-capture execution evidence")
        hits[name] = count
    require(set(hits) == graph, "missing post-capture execution evidence")
    # A capture-only target can be proved by replay of the recorded program.
    # An earlier direct dispatch on the very same recipe must still occur.
    return sorted(names - graph | {name for name, count in hits.items() if count})


def _slot_evidence(groups, facts, old, result):
    """Preserve unchanged slots. A new graph needs the actual recorder for its generation."""
    verification = result["verification"]
    undo = verification.get("recovery_execution") or verification.get("execution") or {}
    witnesses = {}
    if undo.get("kind") == "parent":
        witnesses = {_key(entry): entry["proof"] for entry in undo["rows"]}
    collection = {}
    for f in facts:
        address = _key(f)
        row = groups[f["role"]][f["rank"]]
        prior = old.get(address, {})
        items = collection[address] = {}
        for s in f["slots"]:
            key = _bind(s)
            require(key not in items, "duplicate running slot")
            saved = prior.get(key, {})
            proof = witnesses.get(address)
            last_capture = saved.get("capture")
            fresh = not saved or bool(last_capture and last_capture["graph"] != f["graph"])
            capture = _capture(row, s, last_capture, proof, fresh=fresh)
            if not fresh:
                items[key] = saved
                continue
            events = proof["observations"] if proof is not None else _source_events(s, row)
            kernels, recorded = {}, {}
            for name, wanted in s["scope"]["parameters"].items():
                seen = [e for e in events if e["symbol"] == name]
                require(seen and all(e["binary"] and not e["warmup"] and e["count"] > 0
                                     and type(e["capture"]) is bool
                                     and all(type(e["parameters"].get(k)) is int and e["parameters"][k] == v
                                             for k, v in wanted.items()) for e in seen),
                        "missing verified kernel specialization")
                kernels[name] = sorted({specialization(e) for e in seen if not e["capture"]})
                recorded[name] = sorted({specialization(e) for e in seen if e["capture"]})
                if name in s["scope"]["graphs"]:
                    require(recorded[name], "missing captured kernel specialization")
            if saved:
                # Rebuilding the parent gives it new physical programs. Do not
                # let an abnormal rebuild authorize a new expected binary.
                require(recorded == saved["recorded_kernels"], "changed restored graph specialization")
                kernels, direct = saved["kernels"], saved["direct"]
            else:
                direct = _direct_targets(f, s, undo)
            require(all(kernels[name] for name in direct if name in kernels), "unwitnessed live kernel")
            items[key] = dict(capture=capture, kernels=kernels, recorded_kernels=recorded,
                              capture_events=[event for event in events if event["capture"]],
                              direct=direct, source_tx=verification["plan"]["tx"])
    return collection


def _stable_cases(old, current, facts, result):
    # Complete snapshots re-verify every receiver. For independent slots keep
    # their original checked recipes, coalescing identical request identities.
    previous = (old or {}).get("recipes", {})
    recipe = _cases(result["light"], result["before"])
    merged = {}
    for fact in facts:
        for slot in fact["slots"]:
            owner = slot["digest"]
            prior = previous.get(owner)
            require(prior or owner == current, "unaccounted live object")
            merged[owner] = prior or recipe
    if not merged:
        merged["base"] = previous.get("base") or recipe
    return merged


def requests(doc):
    cases = {}
    for part in doc["recipes"].values():
        for key, case in part:
            require(key not in cases or digest(cases[key]) == digest(case), "conflicting trusted references")
            cases[key] = case
    require(cases, "no trusted reference")
    return cases


def _refresh(c, result, old, *, restoring, groups=None):
    if groups is None:
        groups = _rows(result)
    facts = physical(groups)
    require(len(groups.get("worker", ())) == c.tp, "incomplete worker set")
    if c.engine_code.active_digest != "base":
        require(len(groups.get("engine", ())) == 1, "missing scheduler owner")
    elif "engine" in groups and restoring:
        # The first scheduler edit may have introduced a previously unobserved
        # EngineCore. Only forget that owner after proving a return to base.
        require(len(groups["engine"]) == 1 and not c.engine_code.code_stack
                and not groups["engine"][0]["active"] and not groups["engine"][0]["lineage"],
                "unexpected scheduler binding after restoration")
        facts = [f for f in facts if f["role"] != "engine"]
    require(result["light"]["model"] == workloads.model_key(c), "model changed")
    if restoring:
        require(old, "no prior stable archive")
        if old.get("bootstrap"):
            require(not c.history and all(not row["slots"] for row in facts), "unexpected bootstrap version")
        else:
            require(identity(old["facts"]) == identity(facts), "restored physical owner mismatch")
        require(old["deployment"] == deployment(c), "different restored deployment")
    active = result["verification"].get("active_version")
    recipes = _stable_cases(old, active, facts, result)
    doc = dict(version=version(c), deployment=deployment(c), settings=result["light"]["settings_id"],
               facts=facts, recipes=recipes, evidence=_slot_evidence(groups, facts, (old or {}).get("evidence", {}),
                                                                    result),
               basis=(old or {}).get("basis", "verified_parent") if restoring else "verified_parent")
    requests(doc)
    return Record.seal(doc)


class Registry:
    """Assignments replace the stable pair only after the final commit barrier."""

    def __init__(self):
        self.pair = (None, None)
        self.recent = None
        self.established = False
        self.issue = None

    def read(self, c):
        current = self.pair[0]
        if current is None:
            require(not self.established and c.epoch == 0 and not c.history
                    and not c.code_epoch and not getattr(c.engine_code, "code_epoch", 0)
                    and not c.code_stack and not c.engine_code.code_stack, self.issue or "no trusted publication")
            return None
        doc = current.read()
        require(doc["version"] == version(c) and doc["deployment"] == deployment(c), "stale version or deployment")
        parent = self.pair[1]
        if doc["version"]["rollback_target"] is not None:
            require(parent and parent.checksum == doc.get("parent_id"), "missing or unrelated parent archive")
            require(parent.read()["deployment"] == doc["deployment"], "stale parent deployment")
        else:
            require(parent is None and not doc.get("parent_id"), "unexpected parent archive")
        return doc

    @staticmethod
    def _pair(current, parent):
        if parent is None:
            return current, None
        # Link by checksum only. A rotating parent never retains the
        # grandparent's recipes, bindings or graph objects.
        return Record.seal(dict(current.read(), parent_id=parent.checksum)), parent

    def bootstrap(self, c, groups, settings, wave, expected):
        require(self.read(c) is None, "cannot replace a trusted archive by self-sampling")
        facts = physical(groups)
        require(all(not r["slots"] for r in facts), "unknown initial publication")
        initial = dict(version=version(c), deployment=deployment(c), settings=settings_id(settings), facts=facts,
                       recipes={"base": _cases(dict(recipes=[wave]), expected)}, evidence={}, basis="repeatability")
        self.pair = Record.seal(initial), None
        self.established = True

    def advance(self, c, result, undo):
        current, parent = self.pair
        try:
            steps = _steps(result)
            require(steps, "no verified steps")
            for step in steps:
                verdict = step.get("verification") or {}
                require(verdict.get("mode") == "LIGHT" and verdict.get("clean") is True
                        and verdict.get("status") == "PASS" and step.get("before")
                        and digest(step["before"]) == digest(step.get("after")),
                        "no complete LIGHT proof for this publication")
            if undo:
                parent_doc = parent.read() if parent else None
                updated = _refresh(c, steps[-1], parent_doc, restoring=True), None
            else:
                old = current.read() if current else None
                # Compose intermediate observations locally, then publish only
                # the last effective state and the single pre-batch parent.
                point = current
                for step in steps:
                    point = _refresh(c, step, old, restoring=False)
                    old = point.read()
                if not current and c.epoch == 1 and not self.established:
                    # C0 was sampled *before* publication, never from the new code.
                    current = Record.seal(dict(bootstrap=True, deployment=deployment(c), basis="verified_parent",
                                               recipes={"base": _cases(steps[0]["light"], steps[0]["before"])}))
                require(current is not None, "missing verified pre-publication archive")
                updated = self._pair(point, current)
            self.issue = None
        except (Missing, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            # An unsupported archive never authorizes an active check or
            # replaces the independent transaction rollback credential.
            self.issue = str(exc)[:240]
            updated = None, None if undo else current
        self.established = True
        self.pair = updated

    def restored(self, c, result):
        # Trials and rejections must not shift the undo slot. A fresh graph
        # identity requires evidence from the *restoring* capture.
        current, parent = self.pair
        if not current and (self.established or parent or c.epoch or c.history):
            return
        try:
            restoration = result.get("restoration") or {}
            reverted = result.get("compensation") or (_steps(restoration) if restoration else [])
            restore = reverted[-1] if reverted else _steps(result)[-1]
            groups = restore.get("recovered_participants")
            if not reverted and not groups:
                return
            if restore.get("verification", {}).get("mode") != "LIGHT":
                return
            if current:
                old = self.read(c)
            else:
                # The first operation can be a trial or a rejected update.
                # Use its pre-write sample after proven restoration of V0.
                self.established = True
                first = _steps(result)[0]
                expected = first["before"]
                require(expected and not c.code_stack and not c.engine_code.code_stack
                        and digest(expected) == digest(restore.get("restored" if groups else "after")),
                        "no confirmed startup recovery sample")
                old = dict(bootstrap=True, deployment=deployment(c), basis="repeatability",
                           recipes={"base": _cases(first["light"], expected)})
            if groups:
                require(restore["verification"].get("recovery") == "PASS"
                        and restore["verification"].get("clean") is True, "unverified abort recovery")
                if set(groups) == {"engine"}:
                    groups = dict(groups, worker=restore["workers"])
            else:
                require(restore["verification"].get("status") == "PASS"
                        and restore["verification"].get("clean") is True, "unverified restoration")
            self.pair = self._pair(_refresh(c, restore, old, restoring=True, groups=groups), parent)
            self.issue = None
        except (Missing, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            self.issue = str(exc)[:240]
            self.pair = None, parent

    def complete(self, c, action, out):
        checks = [s["verification"] for s in _steps(out) if s.get("verification")]
        if action not in ("trial", "apply", "rollback") or not checks or out["code"] == "VERIFIED_PENDING":
            return
        check = checks[-1]
        decision = out["code"]
        if decision in ("TRIAL_RESTORED", "REJECTED"):
            self.restored(c, out)
        restores = out.get("compensation") or _steps(out.get("restoration") or {})
        recovered = [s["verification"] for s in restores if s.get("verification")]
        recovery = recovered[-1] if recovered else {}
        details = {k: out[k] for k in ("verification", "before", "after", "restored", "light", "outcome",
                                         "admission_closed_ns") if k in out}
        if "steps" in out:
            details["checks"] = checks
        if recovered:
            details["restoration"] = recovery if len(recovered) == 1 else recovered
        plan = check.get("plan") or {}
        step = next(s for s in reversed(_steps(out)) if s.get("verification"))
        detail = step.get("light", {})
        tested = plan.get("candidate") or detail.get("tested_digest")
        if not tested and action != "rollback":
            tested = (step.get("plan") or {}).get("variant")
        if action == "rollback" and decision == "ROLLED_BACK":
            tested = check.get("active_version") or tested
        clean = all(x.get("clean") is True for x in (*checks, *recovered)) and decision != "QUARANTINED"
        actual = None if c.quarantined else version(c)
        status = ("PASS" if decision in ("COMMITTED", "ROLLED_BACK", "TRIAL_RESTORED")
                  else "FAIL" if decision == "REJECTED" else "INCONCLUSIVE")
        self.recent = Record.seal(dict(
            version=VERSION, action={"trial": "try", "apply": "reload", "rollback": "rollback"}[action],
            id=out.get("request_id"), mode=check.get("mode"), decision=decision, status=status,
            tested=tested, active=actual, clean=clean,
            recovery=check.get("recovery") or (recovery.get("status") if recovered else None),
            cleanup=check.get("cleanup") or detail.get("recovery_cleanup"),
            reason=out.get("reason"), evidence=details))

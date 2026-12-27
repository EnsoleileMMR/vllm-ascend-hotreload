"""Offline consistency checks across independently collected restart receipts.

All inputs must come from the trusted operator. Hashes detect mixing of sessions
and source versions. They cannot authenticate files provided by another party.
"""
from ..live.transaction import _digest as score_digest
from .ipc import MAX_OUT, decode
from .planner import Rejected, digest
from .restart_reference import confirmed, verified


def _require(condition, message):
    if not condition:
        raise Rejected("EVIDENCE_MISMATCH", message)


def _engine(record, expected, revision, change):
    outer = record["evidence"]
    engine = outer.get("engine", outer)
    number = revision + change
    _require(record["code"] == outer["code"] == engine["code"] == expected
             and record["request_id"] == outer["request_id"] == engine["request_id"]
             and record["revision"] == outer["epoch"] == number
             and record["base_revision"] == revision, "receipt outcome or revision differs")
    return engine


def _sample(data):
    return {key: data[key] for key in ("output", "logits")}


def _identity(engine):
    return [(w["rank"], w["resources"], w["graph"]["shapes"]) for w in engine["workers"]]


def _positive(value):
    return type(value) is int and value > 0


def _coverage(counts, shapes):
    return isinstance(counts, dict) and set(counts) == shapes and all(map(_positive, counts.values()))


def _wave(data, shapes, count):
    steps = data["steps"]
    _require(len(steps) == len(data["replay"]) == count
             and all(isinstance(s, list) and s and "nonfinite" not in s for s in steps)
             and [score_digest(s) for s in steps] == data["logits"]
             and all(_coverage(row, shapes) for row in data["replay"]),
             "logit steps or per-rank graph replays are incomplete")


def _capture(worker, targets, shapes, capture):
    stats = worker["active"]["stats"]
    by_site = stats["member_captures"]
    recorded = worker["recordings"]
    _require(shapes and capture and capture <= set(targets) and len(by_site) == len(targets)
             and all(type(n) is int and 0 <= n <= calls and (n >= len(shapes) if key in capture else n == 0)
                     for n, key, calls in zip(by_site, targets, stats["member_calls"]))
             and _positive(worker["capture_hits"]) and _coverage(recorded, shapes)
             and sum(recorded.values()) <= min(worker["capture_hits"], stats["capture_calls"])
             and sum(by_site) == stats["capture_calls"], "incomplete capture at a receiver or graph shape")


def _execution(meta, plan, trial, live, undo):
    """The public revision, EngineCore epoch and Worker code epoch advance separately."""
    runtime = plan["runtime"]
    cores = runtime.get("cores")
    # In-process Worker plans can use tuples, whereas IPC represents them as JSON arrays.
    inner = {k: v for k, v in runtime.items() if k not in ("scope", "cores", "engine_revision")}
    plan_digest = digest(inner)
    first = runtime.get("engine_revision", plan["base_revision"])
    count = len(plan["modify"])
    shapes = {str(x) for x in meta["shapes"]}
    for result, start, end in ((trial, first, first), (live, first, first+1), (undo, first+1, first+2)):
        _require(result["expected_epoch"] == start and result["epoch"] == end and result.get("cores") == cores,
                 "a core identity or engine epoch changed")
    restore = trial["restoration"]
    _require(restore["request_id"] == trial["request_id"], "unrelated trial restoration")
    previous = None
    for result, active in ((trial, True), (restore, False), (live, True), (undo, False)):
        rows = result["workers"]
        epoch = rows[0]["epoch"]
        _require(digest(result["plan"]) == plan_digest and _identity(result) == _identity(live)
                 and _positive(epoch) and all(w["epoch"] == epoch for w in rows),
                 "execution plan, resources or Worker epoch differ")
        for key in (("before", "after", "unwrapped") if active else ("before", "after")):
            _wave(result[key], shapes, count)
        sample = result["unwrapped" if active else "after"]
        for i, row in enumerate(rows):
            resources = row["resources"]
            _require(_positive(resources["pid"]) and all(
                _positive(resources[k]["count"]) and resources[k]["hash"] for k in ("weights", "kv")),
                "missing Worker, weight or KV allocation identity")
            graph = row["graph"]
            _require(graph["ready"] is True and graph["kind"] == meta["graph"]
                     and graph["shapes"] == meta["shapes"] and graph["replays"] == sample["replay"][i]
                     and type(graph["rebuilds"]) is int and graph["rebuilds"] >= int(inner["recapture"]),
                     "Worker graph state disagrees with cold configuration or final probe")
            if active and inner["recapture"]:
                targets = plan["spec"]["targets"]
                capture = set(inner.get("capture_targets", [s for s in targets if s.startswith("model.")]))
                _capture(row, targets, shapes, capture)
            if previous:
                prior = previous[i]
                # Additional completed or rejected trials may precede publication.
                builds = graph["rebuilds"] - prior["graph"]["rebuilds"]
                _require(epoch > prior["epoch"] and builds >= int(inner["recapture"])
                         and (active or (epoch == prior["epoch"] + 1 and builds == int(inner["recapture"]))),
                         "missing Worker transition or graph rebuild")
        previous = rows


def _audit(cold, trial, apply, rollback):
    proof = cold["evidence"]
    meta = proof["evidence"]
    info = {"profile": cold["profile"], "launch": meta["launch"]}
    _require(cold["code"] == "REFERENCE" and cold["revision"] == 0 and confirmed(proof, info)
             and cold["pin"] == proof["pin"], "invalid or unstable cold reference")

    plan = apply["plan"]
    rev = plan["base_revision"]
    _require(trial["plan"] == plan and plan["plan_id"] == digest({k: v for k, v in plan.items() if k != "plan_id"}),
             "the trial and publication must use the same immutable plan")
    source = plan["source"]
    _require(source["scope"] == "complete_worktree" and source["excluded_files"] == 0
             and source["snapshot"] == meta["snapshot"] == digest({"tree": source["base_tree"],
                                                                    "files": source["files"]})
             and source["validation"] == "cold_target" and source["approved_pin"] == cold["pin"]
             and proof["receiver_count"] == len(plan["spec"]["targets"]),
             "the source snapshot, receiver set or approval differs")
    tests = _engine(trial, "TRIAL_RESTORED", rev, 0)
    live = _engine(apply, "COMMITTED", rev, 1)
    undo = _engine(rollback, "ROLLED_BACK", rev+1, 1)
    _require(trial["baseline_restored"] is True and tests["baseline_restored"] is True
             and len({r["request_id"] for r in (trial, apply, rollback)}) == 3
             and undo["target_request_id"] == apply["request_id"], "unrelated trial, commit or rollback")
    _require(all(r["evidence"]["instance"] == plan["instance"] for r in (trial, apply, rollback))
             and tests["instance"] == live["instance"] == undo["instance"], "engine identity changed")
    _require(verified(tests, plan, "trial") and verified(live, plan, "apply")
             and verified(undo, plan, "rollback", live), "incomplete activation or restoration evidence")
    _execution(meta, plan, tests, live, undo)
    _require(_sample(tests["before"]) == _sample(live["before"]) == _sample(undo["after"])
             and _sample(undo["before"]) == meta["canary"]
             and tests["validation"]["reference"] == live["validation"]["reference"] == meta,
             "the observed V1 or V2 behavior drifted")
    return {"code": "OK", "basis": "worker_canary", "snapshot": meta["snapshot"],
            "approval": cold["pin"], "plan_id": plan["plan_id"], "topology": plan["topology"],
            "workers": len(live["workers"]), "methods": len(source["definitions"]),
            "receivers_per_worker": proof["receiver_count"], "levels": plan["runtime"]["levels"],
            "matches_cold_target": True, "changed_from_baseline": not live["validation"]["matches_baseline"],
            "baseline_restored": True, "resources_unchanged": True, "temporary_probes_removed": True,
            "elapsed_s": {name: row.get("elapsed_s") for name, row in (
                ("trial", tests), ("apply", live), ("rollback", undo))}}


def audit(cold, trial, apply, rollback):
    try:
        return _audit(cold, trial, apply, rollback)
    except (KeyError, IndexError, AttributeError, TypeError, RecursionError, ValueError, OverflowError) as exc:
        raise Rejected("EVIDENCE_MISMATCH", "invalid or incomplete restart receipts") from exc


def files(args):
    def load(path):
        with path.open("rb") as stream:
            data = stream.read(MAX_OUT + 1)
        _require(len(data) <= MAX_OUT, "receipt exceeds the management transport limit")
        return decode(data)
    return audit(*(load(getattr(args, name)) for name in ("cold", "trial", "apply", "rollback")))

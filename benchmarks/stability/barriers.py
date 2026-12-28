"""A disposable rollback-failure and lost-commit exercise on the default policy.

No fault selector or fixture is loaded in the timing, stability or AISBench jobs.
"""

import argparse
from pathlib import Path
import time
from uuid import uuid4

from .. import a5_matrix as lab
from ..a5_recovery import Run, restored
from ..verify_traffic import query
from . import exercise, proof, sensors
from .policy import CFG, POLICY, check, hash_json, label_dir, lines, load, save, sha
from .run import ROOT, environment, identity
from vllm_ascend_hotreload.verifier.full import idle, runner, variants


def broken_undo(reply, mode, rid, session, revision, chain, generation, current, n):
    e = restored(reply, rollback=True)
    check(
        reply["code"] == "REJECTED"
        and reply["session"] == session
        and reply["request_id"] == rid == e["request_id"]
        and not reply.get("replayed")
        and e["target_request_id"] == current["request_id"]
        and e["failure_at"]["first_error"]["step"] == "rebuild"
        and reply["revision"] == reply["base_revision"] == revision
        and e["verification"]["active_version"] == chain[-1]
        and e["before"] == current["evidence"]["after"],
        "failed explicit rollback did not recover the original child",
    )
    graph = mode == "graph"
    generation += 2 * int(graph)
    proof._observed_workers(e["recovered_participants"]["worker"], graph, chain, generation, recovery=True)
    proof._observation(e["tx_profile"]["events"], "restore", n, failed=True)
    return generation


def replay(path):
    mode = path.name
    start = load(path / "start.json")
    session = start["session"]
    first = sensors.admission(start, session, 0)
    check(first["history_policy"] == "single" and not start["transactions_started"], "not a fresh single service")
    fixture = (ROOT / "benchmarks" / "a5_faults.py").read_bytes().replace(b"\r\n", b"\n")
    check(load(path / "fixture.json")["sha256"] == sha(fixture), "different isolated failure hook")
    events = lines(path / "test-hooks" / "observed.jsonl")
    check([x["point"] for x in events] == ["rebuild", "commit"], "missing or extra fault")
    output = {}
    revision = generation = 0
    versions, current, token = [], None, None
    origin = load(path / "initial.json")
    participants = sensors.participants(origin["before"])
    reference = origin["answer"]["choice"]
    check(len(reference["token_ids"]) == CFG["http"]["queued"], "wrong business request")
    for event in events:
        check(event["rank"] == 1 and event["pid"] == participants[1][1], "fault on the wrong rank")
    ids = set()

    def sample(name):
        point = load(path / (name + ".json"))
        before, after = point["before"], point["after"]
        for pair in (before, after):
            sensors.verify_state(pair, mode, revision, versions, generation)
            check(
                participants == sensors.participants(pair)
                and pair["state"]["instance"] == first["instance"]
                and pair["state"]["target"] == (current["request_id"] if current else None)
                and pair["approved"]["files"] == 0,
                "lost original version or recovery point",
            )
        sensors.compare_off(before, after, mode, revision)
        check(point["answer"]["choice"] == reference, "ordinary inference after failure changed")
        if name in ("initial", "v3", "kept", "returned"):
            weights = load(path / (name + "-weights.json"))
            check(
                weights["source"]["instance"] == first["instance"] and weights["source"]["revision"] == revision,
                "wrong byte audit instance",
            )
            signature = idle.weight_signature(weights["result"], weights["source"])
            check(
                signature == output.setdefault("weights", signature)
                and sum(r["bytes"] for r in signature) == 60179925640,
                "weight drift",
            )

    def read(name):
        req = load(path / name / "request.json")
        reply = load(path / name / "receipt.json")
        e = reply["evidence"]
        check(
            req["id"] not in ids
            and req["id"] == reply["request_id"] == e["request_id"]
            and req["revision"] == revision
            and reply["session"] == session
            and not reply.get("replayed")
            and e["instance"] == first["instance"]
            and e["verification"]["mode"] == "LIGHT",
            "stale attempt",
        )
        ids.add(req["id"])
        return reply

    sample("initial")
    for n in range(1, 4):
        reply = read("apply" + str(n))
        versions, generation, observed = proof.transition(
            reply, "publish", n, mode, reply["request_id"], session, revision, versions, generation
        )
        check(token is None or token == observed, "publication tokens changed")
        token = observed
        revision = reply["revision"]
        current = reply
        sample("v" + str(n))
    broken = read("broken")
    check(
        events[0]["tx"] == broken["evidence"]["verification"]["plan"]["tx"]
        and events[0]["generation"] == generation + int(mode == "graph"),
        "failure was not after switching the graph",
    )
    generation = broken_undo(broken, mode, broken["request_id"], session, revision, versions, generation, current, 3)
    sample("kept")
    undo = read("retry")
    versions, generation, observed = proof.transition(
        undo, "rollback", 3, mode, undo["request_id"], session, revision, versions, generation, published=current
    )
    check(observed == token, "successful retry changed tokens")
    current = None
    revision = undo["revision"]
    sample("returned")
    check(load(path / "consumed.json")["code"] == "NO_HISTORY", "grandparent became reachable")
    sample("consumed-off")
    lost = read("missing")
    e = lost["evidence"]
    check(
        lost["code"] == "RECOVERY_REQUIRED"
        and e["code"] == "QUARANTINED"
        and events[1]["tx"] == e["verification"]["plan"]["tx"]
        and e["verification"]["status"] == "INCONCLUSIVE"
        and e["verification"]["active_version"] is None
        and not e.get("baseline_restored"),
        "lost commit treated as success",
    )
    offline = load(path / "isolation.json")
    state = offline["status"]
    (ingress,) = state["frontends"]
    check(
        state["code"] == "RECOVERY_REQUIRED"
        and offline["http"] == 503
        and state["session"] == session
        and not ingress["admission"]["open"]
        and ingress["admission"]["quarantined"],
        "not isolated after a missing acknowledgement",
    )
    return dict(
        **output,
        mode=mode,
        status="PASS",
        session=session,
        revisions=revision,
        graph=generation,
        failed_undo=broken["code"],
        preserved="V3",
        retried="V2",
        second="NO_HISTORY",
        isolation=503,
        off=7,
        token=token,
        receipts=[hash_json(x) for x in (broken, undo, lost)],
    )


def exercise_group(case, service, cache):
    start = runner._request(lab.EDITOR, "status")
    save(case.base / "start.json", start)
    case.session = start["session"]
    monitor = sensors.Sensors(lab.EDITOR, service, case.mode, case.env, case.session, cache)
    versions = []
    generation = 0
    graph = int(case.mode == "graph")

    def sample(name):
        def one():
            return monitor.sample(case.revision, versions, generation)

        a = one()
        result = query(CFG["http"]["queued"])
        b = one()
        sensors.compare_off(a, b, case.mode, case.revision)
        save(case.base / (name + ".json"), dict(before=a, after=b, answer=result))
        check(
            result["choice"] == reference.setdefault("answer", result["choice"]),
            "serving changed while testing failure handling",
        )
        if name in ("initial", "v3", "kept", "returned"):
            weights = case.audit(name)
            check(weights == reference.setdefault("weights", weights), "parameter bytes changed")

    reference = {}
    sample("initial")
    for n in range(1, 4):
        done = case.submit("apply" + str(n), "model", expected="COMMITTED", edits=[exercise.change(n)])
        versions = (versions + [done["plan"]["spec"]["variant"]])[-2:]
        generation += graph
        sample("v" + str(n))
    case.submit("broken", None, expected="REJECTED", fault="rebuild")
    generation += 2 * graph
    sample("kept")
    case.submit("retry", None, expected="ROLLED_BACK")
    versions = versions[:-1]
    generation += graph
    sample("returned")
    denied = variants.invoke(
        case.base / "consumed.json",
        "rollback",
        "--target",
        lab.EDITOR,
        "--request-id",
        "consumed-" + uuid4().hex,
        "--session",
        case.session,
        "--full",
        env=case.env,
        cwd=lab.WORKSPACE,
    )
    check(denied.get("code") == "NO_HISTORY", "a stale rollback was possible")
    sample("consumed-off")
    case.submit("missing", "model", expected="RECOVERY_REQUIRED", fault="commit", edits=[exercise.change(4)])
    case.isolated()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("label")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--modes", nargs="+", choices=CFG["modes"], default=CFG["modes"])
    args = parser.parse_args()
    if args.verify:
        for mode in args.modes:
            check(replay(args.verify / mode) == load(args.verify / (mode + ".json")), "modified result")
            print(mode, "PASS")
        return
    env, cache = environment()
    base = label_dir(args.label)
    base.mkdir(mode=0o700)
    save(base / "lab.json", dict(policy=POLICY, lab=identity(env, cache), start_ns=time.time_ns()))
    cfg = dict(tp=CFG["tp"], fixtures=dict(model={}))
    for mode in args.modes:
        folder = base / mode
        case = Run(folder, cfg, env.copy(), mode, args.label, "faults")
        service = lab.launch("sf" + args.label + mode[0], mode, ROOT, case.env)
        try:
            exercise_group(case, service, cache)
        finally:
            if service.poll() is None:
                lab.stop(service)
        save(base / (mode + ".json"), replay(folder))
        print(mode, "PASS", flush=True)


if __name__ == "__main__":
    main()

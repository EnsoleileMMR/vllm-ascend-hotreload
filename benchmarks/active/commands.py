"""Fresh A5 lifetimes for verify and verify --last. No fault hook in the positive runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from .. import a5_matrix as lab
from ..stability import linked, sensors
from ..stability.policy import CFG, POLICY, check, hash_json, label_dir, load, save
from ..stability.run import ROOT, environment, identity
from ..verify_traffic import query
from vllm_ascend_hotreload.verifier import recovery
from vllm_ascend_hotreload.verifier.model import VERSION
from vllm_ascend_hotreload.verifier.full import runner, variants

TARGET = lab.EDITOR
KERNEL = linked.KERNEL


def invoke(folder, name, env, *, last=False, detail=True):
    cmd = ["hr", "verify", "--target", TARGET]
    if last:
        cmd.append("--last")
    if detail:
        cmd.append("--full")
    start = time.time_ns()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300, cwd=lab.WORKSPACE)
    reply = json.loads(p.stdout)
    save(folder / (name + ".json"), dict(start=start, end=time.time_ns(), argv=cmd, rc=p.returncode, reply=reply))
    print(folder.name, name, reply.get("code"), (reply.get("report") or {}).get("reason"), flush=True)
    return reply


def cli(folder, name, code, *, last=False, full=True):
    record = load(folder / (name + ".json"))
    args = ["hr", "verify", "--target", TARGET] + (["--last"] if last else []) + (["--full"] if full else [])
    result = record["reply"]
    check(
        record["argv"] == args
        and record["start"] < record["end"]
        and record["rc"] == int(code not in ("PASS", "BASELINE_ESTABLISHED", "LAST_REPORT"))
        and result.get("code") == code
        and result.get("target") == TARGET,
        (name, code, str(result)[:400]),
    )
    if "report" in result:
        check(("evidence" in result["report"]) == full, "wrong detail level")
    return result


def ordinary(ck, mon, folder, name):
    view = {"before": mon.sample(*ck.state()), "answer": query(CFG["http"]["queued"]),
            "after": mon.sample(*ck.state())}
    ck.ordinary(view)
    save(folder / (name + "-off.json"), view)


def active_identity(item, ck):
    state = item["active"]
    check(
        state["revision"] == ck.revision
        and state["instance"] == ck.instance
        and state["lineage"] == ck.chain
        and state["worker"] == (ck.chain[-1] if ck.chain else "base")
        and state["rollback_target"] == (ck.current["request_id"] if ck.current else None),
        "wrong current code or rollback target",
    )


def state_pair(a, b, ck, *, last):
    for snap in (a, b):
        sensors.verify_state(snap, ck.mode, *ck.state())
        check(ck.participants == sensors.participants(snap) and snap["state"]["instance"] == ck.instance,
              "verify changed process, storage or service")
        check(snap["state"]["target"] == (ck.current["request_id"] if ck.current else None),
              "lost undo credential")
    check(a["admission"] == b["admission"], "unexpected traffic loss")
    check(a["controller"] == b["controller"], "publications changed")
    if last:
        sensors.compare_off(a, b, ck.mode, ck.revision)
    else:
        def fixed(view):
            return {**view["state"], "workers": [
                {k: v for k, v in worker.items() if k != "counters"} for worker in view["state"]["workers"]]}
        check(fixed(a) == fixed(b), "physical program, binding or history changed")


def inspect(folder, name, ck, previous, block):
    base = not ck.chain
    verified = cli(folder, name + "-verify", "BASELINE_ESTABLISHED" if base else "PASS")
    item = verified["report"]
    check(
        verified["session"] == ck.session
        and item["instance"] == ck.instance
        and item["action"] == "verify"
        and item["mode"] == "LIGHT"
        and item["clean"] and not item["isolated"]
        and item["tested_version"] == item["active"]
        and item["status"] == verified["code"]
        and not item["native_equivalence"]
        and item["admission_closed_ns"] > 0,
        "active verification contract",
    )
    active_identity(item, ck)
    latest = cli(folder, name + "-latest", "LAST_REPORT", last=True)
    check(latest["report"] == item and latest["active_matches"] and latest["tested_matches"],
          "last changed the report")
    record = load(folder / (name + "-states.json"))
    state_pair(record["before"], record["verified"], ck, last=False)
    state_pair(record["verified"], record["after"], ck, last=True)
    state_pair(record["initial"], record["before"], ck, last=True)
    if previous is not None:
        audit_recent(folder, name, ck, previous)
    e = item["evidence"]
    count = sum(len(row["keys"]) for row in e["waves"])
    check(count == item["inference_waves"] > 0, "no inference")
    observed = []
    if base:
        check(e["first"] == e["second"] and count == 2, "startup must establish repeatability only")
    else:
        expected, sample = e["expected"], e["observed"]
        # Canonical serialization can change the order, never the reference.
        check(len(sample["waves"]) == len(expected)
              and set(sample["waves"]) == set(expected) and sample == ck.token, "wrong trusted requests or order")
        for index, key in enumerate(sample["waves"]):
            old = ck.token["waves"].index(key)
            check(sample["ids"][index] == expected[key]["ids"] == ck.token["ids"][old]
                  and sample["selected_ranks"][index] == expected[key]["ranks"] == ck.token["selected_ranks"][old],
                  "short token mismatch or untrusted reference")
        check([row["rank"] for row in e["execution"]] == [0, 1], "missing rank")
        for row in e["execution"]:
            proof = row["observed"]
            names = set(proof["required"])
            check(
                row["role"] == "worker" and row["digest"] == ck.chain[-1] and CFG["target"] in names
                and set(row["identities"]) == names and row["source_tx"] != item["id"]
                and row["rank"] in (0, 1), "unverified target")
            replayed = row["replays"]
            witness = dict(role="worker", rank=row["rank"], pid=ck.participants[row["rank"]][1], epoch=ck.revision,
                           tx=item["id"], required=proof["required"], start=dict.fromkeys(names, 0),
                           proof=proof, graphs=sorted(replayed), replays=replayed, rebuilt=False)
            recovery.validate(dict(kind="parent", status="PASS", rows=[witness], version=VERSION), item["id"])
            check(not any(proof["captures"].values()) and set(row["required_direct"]) == names
                  and all(proof["calls"][n] > 0 for n in names) and not row["replay_only"],
                  "missing observed prefill path or unexpected capture")
            if ck.mode == "graph":
                programs = row["recorded"]["programs"]
                physical = record["before"]["devices"][row["rank"]]["graph"]["entries"]
                check(
                    set(replayed) == set(programs) == set(physical) == set(map(str, CFG["shapes"]))
                    and all(n > 0 for n in replayed.values())
                    and row["recorded"]["graph"]["generation"] == ck.generation,
                    "unwitnessed graph generation",
                )
                for key, r in programs.items():
                    check(r["program"] == hash_json(physical[key])
                          and all(r["calls"].get(site, 0) > 0 for site in proof["in_graph"]),
                          "unproven physical capture")
            else:
                check(not replayed and not row["recorded"], "unexpected graph")
            if block:
                hits = proof["observations"]
                check(
                    KERNEL in names and hits and proof["expected_parameters"][KERNEL]["BLOCK_SIZE"] == block
                    and bool(row["recorded_kernels"][KERNEL]) == (ck.mode == "graph")
                    and all(o["symbol"] == KERNEL and not o["capture"] and o["binary"] and not o["warmup"]
                            and o["parameters"]["BLOCK_SIZE"] == block for o in hits),
                    "expected a real prefill launch with the published block",
                )
            observed.append(dict(rank=row["rank"], targets=sorted(names), graphs=len(replayed),
                                 hits=proof["calls"], block=block))
    return dict(name=name, code=verified["code"], revision=ck.revision, generation=ck.generation,
                active=ck.chain.copy(), id=item["id"], batches=count, prompts=item["requested_prompts"],
                closed_ms=item["admission_closed_ns"] / 1e6, elapsed_ms=item["elapsed_ns"] / 1e6,
                latest_ms=latest["seconds"] * 1000, observed=observed)


def audit_recent(folder, name, ck, previous):
    op, rid, decision = previous
    latest = cli(folder, name + "-previous", "LAST_REPORT", last=True)
    report = latest["report"]
    active_identity(report, ck)
    check(
        latest["session"] == ck.session and latest["active_matches"] and report["id"] == rid
        and report["action"] == op and report["decision"] == decision and report["mode"] == "LIGHT"
        and latest["tested_matches"] == (decision in ("COMMITTED", "ROLLED_BACK"))
        and report["clean"] and report["status"] == ("FAIL" if decision == "REJECTED" else "PASS"),
        "incorrect historical report",
    )
    if decision in ("TRIAL_RESTORED", "REJECTED", "ROLLED_BACK"):
        check(report["recovery"] == "PASS", "missing restoration status")


def check_one(ck, mon, folder, env, name, previous, block=None):
    states = {"initial": mon.sample(*ck.state())}
    if previous:
        invoke(folder, name + "-previous", env, last=True)
    else:
        invoke(folder, "empty", env, last=True, detail=False)
        cli(folder, "empty", "NO_REPORT", last=True, full=False)
    states["before"] = mon.sample(*ck.state())
    # An uncommitted edit is kept on disk even during the active check.
    changes = [linked.exercise.change(9999)] if name != "boot" else []
    with variants.edited(lab.WORKSPACE, changes) as manifest:
        states["dirty"] = manifest
        response = invoke(folder, name + "-verify", env)
        check(response["code"] in ("BASELINE_ESTABLISHED", "PASS"), str(response)[:1800])
        states["verified"] = mon.sample(*ck.state())
        invoke(folder, name + "-latest", env, last=True)
    states["after"] = mon.sample(*ck.state())
    save(folder / (name + "-states.json"), states)
    inspect(folder, name, ck, previous, block)
    ordinary(ck, mon, folder, name)


def group(folder, mode, env, proc, cache):
    status = runner._request(TARGET, "status")
    save(folder / "start.json", status)
    ck = linked.Check(mode, status)
    monitor = sensors.Sensors(TARGET, proc, mode, env, ck.session, cache)
    ordinary(ck, monitor, folder, "baseline")
    check_one(ck, monitor, folder, env, "boot", None)
    for i, (name, op, block) in enumerate(linked.STEPS):
        rid = "act-" + name + "-" + uuid4().hex
        command = "reload" if op == "fault" else op
        args = [command, "--target", TARGET, "--request-id", rid, "--expected-revision", str(ck.revision),
                "--session", ck.session, "--full"]
        # Keep V1's exact Python source in V2, add only the HC change.
        with variants.edited(lab.WORKSPACE, linked.edits(0 if i == 1 else i, op, block)) as manifest:
            req = dict(name=name, id=rid, operation=op, revision=ck.revision, changes=manifest)
            save(folder / (name + "-request.json"), req)
            reply = variants.invoke(folder / (name + "-receipt.json"), *args, env=env, cwd=lab.WORKSPACE)
        print(mode, name, reply.get("code"), flush=True)
        ck.action(req, reply)
        if op == "rollback":
            ck.block = block
        previous = (command, rid, reply["code"])
        check_one(ck, monitor, folder, env, name, previous, ck.block)
    concurrent(ck, folder, env)
    ordinary(ck, monitor, folder, "concurrent")


def observe(predicate, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = runner._request(TARGET, "status")
        member = state["frontends"][0]
        if predicate(member):
            return state
        time.sleep(.03)
    raise TimeoutError("missing expected admission state")


def concurrent(ck, folder, env):
    reference = query(96)
    same = query(6)
    with ThreadPoolExecutor(max_workers=3) as pool:
        flight = pool.submit(query, 96)
        started = observe(lambda x: x["requests"] > 0)
        invoke(folder, "busy-read", env, last=True, detail=False)
        after = observe(lambda x: x["requests"] > 0 and x["admission"]["open"])
        work = pool.submit(invoke, folder, "busy-active", env, detail=False)
        closed = observe(lambda x: not x["admission"]["open"] and x["requests"] > 0)
        wait = pool.submit(query, 6)
        queue = observe(lambda x: x["admission"]["waiting"] > 0)
        invoke(folder, "busy-last", env, last=True)
        invoke(folder, "busy-collision", env)
        done, report, resumed = flight.result(), work.result(), wait.result()
    final = runner._request(TARGET, "status")
    save(folder / "traffic.json", dict(reference=reference, short=same, started=started, after=after, closed=closed,
                                       queue=queue, done=done, resumed=resumed, final=final, result=report))


def traffic(folder, ck):
    record = load(folder / "traffic.json")
    prior = cli(folder, "undo-latest", "LAST_REPORT", last=True)["report"]
    live = cli(folder, "busy-read", "LAST_REPORT", last=True, full=False)
    during = cli(folder, "busy-last", "LAST_REPORT", last=True)
    cli(folder, "busy-collision", "BUSY")
    verified = cli(folder, "busy-active", "PASS", full=False)
    check(live["report"]["id"] == prior["id"] and during["report"] == prior and during["current"] is None
          and verified["report"]["id"] != prior["id"], "in-flight verification leaked over last")
    states = [record[k] for k in ("started", "after", "closed", "queue", "final")]
    check(all(s["session"] == ck.session and s["transactions_started"] == len(ck.ids) for s in states),
          "verify changed write count or session")
    before, after, closed, queue, final = [s["frontends"][0] for s in states]
    check(before["requests"] and after["requests"] and before["admission"] == after["admission"]
          and not closed["admission"]["open"] and queue["admission"]["waiting"] > 0
          and final["admission"]["held"] == before["admission"]["held"] + 1,
          "admission contention mismatch")
    sensors.admission(states[-1], ck.session, ck.revision)
    check(record["reference"]["choice"] == record["done"]["choice"]
          and record["short"]["choice"] == record["resumed"]["choice"], "request lost or result drift")
    return dict(last_during_off=True, active_drained=True, collision="BUSY", queue_held=1, matching=2)


def replay(folder):
    ck = linked.Check(folder.name, load(folder / "start.json"))
    ck.ordinary(load(folder / "baseline-off.json"))
    cli(folder, "empty", "NO_REPORT", last=True, full=False)
    report = [inspect(folder, "boot", ck, None, None)]
    ck.ordinary(load(folder / "boot-off.json"))
    for name, op, block in linked.STEPS:
        req = load(folder / (name + "-request.json"))
        reply = load(folder / (name + "-receipt.json"))
        ck.action(req, reply)
        if op == "rollback":
            ck.block = block
        command = "reload" if op == "fault" else op
        report.append(inspect(folder, name, ck, (command, req["id"], reply["code"]), ck.block))
        check(load(folder / (name + "-states.json"))["dirty"], "missing unpublished edit")
        ck.ordinary(load(folder / (name + "-off.json")))
    check(len(set(x["id"] for x in report)) == len(report), "reused proof")
    ck.ordinary(load(folder / "concurrent-off.json"))
    return dict(status="PASS", session=ck.session, positive=report, contention=traffic(folder, ck))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("label")
    p.add_argument("--modes", nargs="+", choices=CFG["modes"], default=CFG["modes"])
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        for mode in args.modes:
            check(replay(args.verify / mode) == load(args.verify / (mode + ".json")), "changed replay")
            print(mode, "PASS")
        return
    env, cache = environment()
    base = label_dir(args.label)
    base.mkdir()
    save(base / "lab.json", dict(policy=POLICY, lab=identity(env, cache), start_ns=time.time_ns()))
    for mode in args.modes:
        folder = base / mode
        folder.mkdir()
        proc = lab.launch("ac" + args.label + mode[0], mode, ROOT, env)
        try:
            group(folder, mode, env, proc, cache)
        finally:
            if proc.poll() is None:
                lab.stop(proc)
        save(base / (mode + ".json"), replay(folder))
        print(mode, "PASS", flush=True)


if __name__ == "__main__":
    main()

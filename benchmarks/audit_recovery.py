"""Independently audit A5 negative trials, explicit undo and quarantine receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from vllm_ascend_hotreload.verifier import application
from vllm_ascend_hotreload.verifier.full import deploy, idle, runner
from vllm_ascend_hotreload.verifier.model import digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected(stage, mode, cfg):
    names = []
    states = ["initial"]
    if stage == "clean":
        states.append("after-traffic")
        for name in ("sample", "rank", "hc", "logprob", "gdn"):
            if name in cfg["fixtures"]:
                names.extend([name, name+"-duplicate", name+"-undo", name+"-undo-duplicate"])
                states.extend([name+"-active", name+"-restored"])
        names.extend(["joint", "joint-undo", "v2", "v3", "nested-reject", "v3-undo", "v2-undo"])
        states.extend(["joint-active", "joint-restored", "v2-active", "v3-active", "nested-recovered", "v2-restored", "base-restored"])
    elif stage == "faults":
        points = ["install", "missing", "tile"]
        if mode == "graph":
            points.extend(["rebuild", "stale", "graph", "fusion"])
        names = ["supplement", "supplement-undo"]
        states.extend(["supplement-active", "supplement-restored"])
        names += ["reject-"+p for p in points]+["keep", "broken-rollback", "retry-rollback", "unknown-parent"]
        states.extend(["restored-"+p for p in points]+["keep-active", "kept-after-failure", "after-retry"])
    elif stage == "commit":
        names.append("missing-commit")
    else:
        raise ValueError("unrecognized scenario")
    return names, states


def status(folder, state_names, info, cfg):
    stamps = {}
    sample = None
    layout = None
    for name in state_names:
        api = deploy.load(folder/(name+"-status.json"))
        audit = deploy.load(folder/(name+"-off.json"))
        current = audit["before"]
        expected_state = idle.compare(current, audit["after"], tp=cfg["tp"], revision=api["revision"], mode=info["mode"])
        gate = api["frontends"][0]["admission"]
        require(api["session"] == info["session"] and api["code"] == "READY" and not api["pending_recovery"]
                and gate["open"] and not any(gate[k] for k in ("expired","rejected","waiting","quarantined"))
                and audit["audit"] == expected_state, "dirty service at "+name)
        boundary = [current["instance"], [[owner[k] for k in ("rank","pid","resources","layout","shapes","kind")]
                                          for owner in current["workers"]]]
        answer = audit["answer"]["choice"]
        if name == "initial":
            sample, layout = answer, boundary
            require(len(answer["token_ids"]) == 6 and answer["logprobs"], "missing ordinary request")
        require(answer == sample and boundary == layout, "wrong output, process, weight, KV or graph layout at "+name)
        stamps[name] = current
    return stamps, sample


def traffic(folder, session, answer):
    report = deploy.load(folder/"traffic"/"traffic.json")
    trial = report["trial"]
    evidence = trial["evidence"]
    require(report["status"] == "PASS" and trial["code"] == "REJECTED"
            and trial["request_id"] == evidence["request_id"] and trial["revision"] == 0
            and evidence["instance"] == report["start"]["frontends"][0]["instance"]
            and evidence["outcome"] == "ACCURACY_FAILED" and evidence["baseline_restored"]
            and evidence["before"] != evidence["after"] and application.confirm_recovery(evidence),
            "missing real negative sample")
    a, b = report["start"], report["end"]
    left, right = (r["frontends"][0]["admission"] for r in (a,b))
    require(report["closed"]["requests"] > 0 and not report["closed"]["admission"]["open"]
            and report["waiting"]["admission"]["waiting"] > 0
            and report["inflight"]["choice"] == report["long_reference"]["choice"]
            and len(report["inflight"]["choice"]["token_ids"]) == 128
            and report["queued"]["choice"] == report["short_reference"]["choice"] == report["short_again"]["choice"]
            == answer and a["revision"] == b["revision"] == 0 and a["session"] == b["session"] == session
            and right["held"] > left["held"] and not right["waiting"] and right["open"]
            and all(left[k] == right[k] for k in ("expired", "rejected")), "admission or business output changed")
    return {"in_flight_tokens":128, "queued_tokens":6, "held_delta":right["held"]-left["held"],
            "gate_ms":evidence["admission_closed_ns"]/1e6, "recovery":evidence["verification"]["recovery"]}


def injections(folder, mode, stage, actions):
    checked = deploy.load(folder/"fixture.json")["sha256"]
    raw = Path(__file__).with_name("a5_faults.py").read_bytes().replace(b"\r\n",b"\n")
    require(checked == sha256(raw).hexdigest(), "wrong fault injection fixture")
    events = [json.loads(line) for line in (folder/"test-hooks/observed.jsonl").read_text().splitlines()]
    require(all(e["rank"] == 1 for e in events), "expected a single-rank failure")
    points = [e["point"] for e in events]
    expected_points = ["commit"]
    if stage == "faults":
        expected_points = ["first-miss","install","missing","tile","launch"]
        added = actions["supplement"]["evidence"]
        light = added["light"]
        require(events[0]["tx"] == added["verification"]["plan"]["tx"] and events[0]["actual"] == 1
                and [w["count"] for w in light["recipes"]] == [1,2] and light["supplementary"] == 1
                and [w["phase"] for w in light["waves"]].count("supplementary") == 1 and light["reserved"]
                and [w["active"]["stats"]["calls"] for w in added["workers"]] == [3,2],
                "incomplete or repeated supplementary execution")
        if mode == "graph":
            expected_points.extend(["rebuild","stale","graph","fusion"])
        expected_points.extend(["install","missing","uncertain"])
        for row in events:
            if row["point"] == "launch":
                require(row["misses"] and row["observations"] and
                        all(o["binary"] and o["parameters"]["TILE"] == 2048 for o in row["observations"]),
                        "wrong-parameter test did not actually issue the alternate kernel")
            elif row["point"] in ("graph","missing","uncertain","stale","fusion"):
                require(row["actual"] > 0, "expected actual evidence before fault")
        for name, reply in actions.items():
            if name.startswith("reject-") or name == "broken-rollback":
                tx = reply["evidence"]["verification"]["plan"]["tx"]
                point = "install" if name == "broken-rollback" else name.removeprefix("reject-")
                require(any(r["tx"] == tx and r["point"] == point for r in events), "fault in wrong transaction")
    require(points == expected_points, "incomplete injected faults")
    result = deploy.load(folder/"isolation.json")
    state = result["status"]
    gate = state["frontends"][0]["admission"]
    require(result["http"] == 503 and state["code"] == "RECOVERY_REQUIRED"
            and not gate["open"] and gate["quarantined"], "isolation not enforced")
    return {"points":points, "http":result["http"], "open":gate["open"]}


def audit_stage(folder, mode, stage, cfg):
    info = deploy.load(folder/"summary.json")
    names, states = expected(stage, mode, cfg)
    require(info["config"] == digest(cfg) and info["status"] == "PASS" and info["stage"] == stage
            and info["mode"] == mode and info["quarantined"] == (stage != "clean")
            and [a["name"] for a in info["actions"]] == names, "missing or different scenarios")
    snapshots, answer = status(folder, states, info, cfg)
    history, seen, actions = [], {}, {}
    revision = 0
    rejected = []
    for item in info["actions"]:
        name = item["name"]
        path = folder/name
        reply = actions[name] = deploy.load(path/"receipt.json")
        request = deploy.load(path/"request.json")
        rid, e = reply["request_id"], reply["evidence"]
        require(digest(reply) == item["receipt"] and rid == item["request_id"] == request["id"]
                and reply["session"] == info["session"] and reply["code"] == item["code"] == item["expected"]
                and request["revision"] == revision and request["action"] == item["op"], "wrong action "+name)
        if name.endswith("-duplicate"):
            require(reply["replayed"] and seen[rid]["evidence"] == e and reply["revision"] == revision,
                    "duplicate applied a second write")
            continue
        require(not reply.get("replayed") and rid not in seen, "receipt replay")
        seen[rid] = reply
        if name in ("missing-commit","unknown-parent"):
            require(reply["code"] == "RECOVERY_REQUIRED" and e["code"] == "QUARANTINED"
                    and not e.get("baseline_restored") and e["verification"]["status"] == "INCONCLUSIVE"
                    and e["verification"]["active_version"] is None, "false success on unknown state")
            continue
        if name.startswith("reject-") or name in ("broken-rollback", "nested-reject"):
            require(reply["code"] == "REJECTED" and reply["revision"] == revision and
                    application.confirm_recovery(e) and e["verification"]["first_failure"], "unverified abort "+name)
            if name == "nested-reject":
                require(e["outcome"] == "ACCURACY_FAILED", "wrong error in nested rejection")
            if name in ("reject-tile","reject-stale","reject-missing","reject-graph","reject-fusion"):
                require(e["before"] == e["after"], "a mere sample mismatch drove rejection")
            rejected.append({"name":name,"cause":e["verification"]["first_failure"],"active":e["verification"]["active_version"],
                             "duration_ms":e["admission_closed_ns"]/1e6})
        else:
            if item["op"] == "reload":
                require(reply["code"] == "COMMITTED", "unexpected publication verdict")
                original = reply
                history.append(reply)
            else:
                original = history.pop()
                require(reply["code"] == "ROLLED_BACK" and e["target_request_id"] == original["request_id"]
                        and application.reverses(e, original["evidence"]), "wrong predecessor")
            revision += 1
            require(revision == reply["revision"] and application.confirm(e, contract=original["plan"]["verification"]),
                    "wrong revision or failed verification")
        if name == "joint":
            targets = {t["name"] for t in e["verification"]["execution"]["plan"]["targets"]}
            expected_targets = {t for key in ("model","hc") for t in cfg["fixtures"][key]["targets"]}
            require(expected_targets <= targets and len(e["light"]["recipes"]) == (4 if mode == "graph" else 1),
                    "joint targets not covered by the minimal batch set")
        actual = history[-1]["evidence"]["verification"]["active_version"] if history else "base"
        require(actual == e["verification"]["active_version"], "unexpected version after "+name)
    require(not history and revision == info["revision"], "remaining publication")
    report = {"status":"PASS","actions":len(names),"off":len(states),"revision":revision,"rejections":rejected,
              "session":info["session"], "instance":snapshots["initial"]["instance"]}
    if stage != "commit":
        signatures = []
        for name in ("initial","restored"):
            raw = deploy.load(folder/(name+"-weights.json"))
            source = raw["source"]
            require(source["instance"] == report["instance"] and all(w["active"]=="base" for w in source["workers"]),
                    "weight audit on wrong version")
            idle.evaluate(source, tp=cfg["tp"], revision=revision if name=="restored" else 0, mode=mode)
            signatures.append(idle.weight_signature(raw["result"], source))
        require(signatures[0] == signatures[1], "parameter contents changed")
        report["weights"] = signatures[0]
    if stage == "clean":
        report["traffic"] = traffic(folder,info["session"],answer)
    else:
        report["isolation"] = injections(folder,mode,stage,actions)
    return report


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("acceptance")/"a5.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, _ = runner.configuration(args.config)
    results = {}
    for mode in cfg["modes"]:
        for stage in ("clean","faults","commit"):
            try:
                result = audit_stage(args.root/mode/stage,mode,stage,cfg)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
                result = {"status":"INCONCLUSIVE" if isinstance(exc,OSError) else "FAIL", "reason":str(exc)}
            results[mode+"/"+stage] = result
            print(mode,stage,result["status"],result.get("reason", ""))
    from vllm_ascend_hotreload.verifier.model import verdict
    state = verdict(r["status"] for r in results.values())
    if state == "PASS" and len({r["session"] for r in results.values()}) != 6:
        state = "FAIL"
    deploy.store(args.output, {"status":state, "stages":results, "config":digest(cfg)})
    return int(state != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

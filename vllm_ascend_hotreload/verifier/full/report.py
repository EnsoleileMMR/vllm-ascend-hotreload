"""Offline FULL replay. Each check reopens its original data, including AISBench output."""
from __future__ import annotations

import json
from pathlib import Path

from . import aisbench, compare, deploy, explore, idle, variants
from ..planning import contract as planning_contract
from ..application import reverses
from ..model import FAIL, PASS, INCONCLUSIVE, VERSION, digest, verdict
from ..session import confirm


def role_data(path, config, mode, role):
    data = deploy.load(path/"accuracy.json")
    meta = data["meta"]
    if (data["config"] != digest(config) or data["deployment"] != deploy.identity(meta, config, mode, role)
            or len(data["samples"]) != config["accuracy_repeats"]):
        raise ValueError("wrong configuration or incomplete capture")
    if data["before"] != data["after"] or data["before"]["service"] != meta["service"]:
        raise ValueError("deployment changed during scoring")
    if data["before"]["model"]["id"] != config["served_model"]:
        raise ValueError("model mismatch")
    if meta["managed"]:
        for name in ("before", "after"):
            off = data[name]["off"]
            idle.evaluate(off, tp=config["tp"], revision=meta["revision"], mode=mode)
            if off["instance"] != meta["instance"] or any(r["active"] != meta["active"] for r in off["workers"]):
                raise ValueError("wrong active revision during scoring")
    for group in data["samples"]:
        if len(group) != len(config["cases"]):
            raise ValueError("missing frozen accuracy case")
        for row, case in zip(group, config["cases"]):
            if (row["id"] != case["id"] or not isinstance(row["text"], str) or
                    type(row["input_tokens"]) is not int or row["input_tokens"] <= 0 or
                    len(row["scores"]) != len(row["ids"]) or
                    any(len(step) < config["wire"]["logprobs"] for step in row["scores"])):
                raise ValueError("incomplete or mislabeled accuracy evidence")
    repeated = [compare.accuracy(data["samples"][0], other, config["cases"], config["policy"])
                for other in data["samples"][1:]]
    if repeated != data["repeats"]:
        raise ValueError("saved accuracy verdict is not reproducible")
    return {"status": verdict([data["status"], *(r["status"] for r in repeated)]),
            "data": data, "repeats": repeated}


def performance(path, data, config):
    if data["after"] != deploy.load(path/"after-benchmark.json"):
        raise ValueError("post-benchmark deployment, observer or binding drift")
    perf = config["performance"]
    results = []
    identities = set()
    for index in range(perf["min_runs"]):
        base = path/"performance"/str(index)
        invocation = deploy.load(base/"invocation.json")
        if (invocation["dataset"] != config["dataset_sha256"] or invocation["warmups"] != perf["warmups"]
                or not invocation["version"] or invocation["version"] == "unresolved"):
            raise ValueError("dataset, warmups or tool version missing")
        cmd = invocation["command"]
        if (json.loads(cmd[cmd.index("--generation-kwargs")+1]) !=
                {"temperature": 0, "ignore_eos": True, "seed": config["wire"]["seed"]}):
            raise ValueError("incomparable benchmark sampling")
        if any(cmd.count(k) != 1 or cmd[cmd.index(k)+1] != str(v) for k,v in (
                ("--models","vllm_api_general_stream"), ("--mode","perf"), ("--model-name",config["served_model"]),
                ("--batch-size",perf["concurrency"]), ("--max-out-len",perf["output_length"]),
                ("--num-warmups",perf["warmups"]), ("--num-prompts",perf["measured_requests"]),
                ("--request-rate",0), ("--retry",1))):
            raise ValueError("AISBench command changed")
        identities.add(digest([invocation["version"], cmd[:cmd.index("-w")]]))
        row = aisbench.parse(base/"result", count=perf["measured_requests"], concurrency=perf["concurrency"],
                             output_length=perf["output_length"])
        if deploy.load(base/"metrics.json") != row:
            raise ValueError("normalized metrics differ from original report")
        results.append(row)
    if len(identities) != 1:
        raise ValueError("mixed AISBench settings")
    return results, identities.pop()


def registration(roles, config):
    meta = {role: v["data"]["meta"] for role, v in roles.items()}
    if len({m["runtime"] for m in meta.values()}) != 1:
        raise ValueError("different runtime or topology")
    if len({digest(roles[k]["data"]["before"]["model"]) for k in roles}) != 1:
        raise ValueError("incomparable model endpoints")
    v1, v2 = meta["native"]["source"], meta["cold"]["source"]
    for m in meta.values():
        if not m["files"] or m["source"] != digest(m["files"]):
            raise ValueError("unverified deployment source files")
    for left, right in config["comparisons"]:
        if ([s["input_tokens"] for s in roles[left]["data"]["samples"][0]]
                != [s["input_tokens"] for s in roles[right]["data"]["samples"][0]]):
            raise ValueError("different tokenization across deployments")
    if (v1 == v2 or meta["hot"]["source"] != v2 or any(meta[k]["source"] != v1 for k in ("plugin","restored"))
            or any(meta[k]["active"] != "base" for k in ("plugin","restored")) or meta["hot"]["active"] == "base"):
        raise ValueError("incorrect V1/V2 ownership")
    if (len({digest(meta[k]["service"]) for k in ("native","cold","plugin")}) != 3
            or len({digest([meta[k]["service"],meta[k]["instance"]]) for k in ("hot","restored","plugin")}) != 1):
        raise ValueError("expected independent cold processes and a single managed transaction")
    return {"status": PASS, "runtime": meta["plugin"]["runtime"], "v1": v1, "v2": v2}


def release(path, capture, config):
    candidate = deploy.load(path/"apply.json")
    duplicate = deploy.load(path/"duplicate.json")
    rollback = deploy.load(path/"rollback.json")
    if (candidate["code"] != "COMMITTED" or candidate.get("replayed") or candidate["revision"] != 1
            or duplicate["code"] != "COMMITTED" or duplicate["revision"] != 1 or duplicate["replayed"] is not True
            or candidate["request_id"] != duplicate["request_id"] or rollback["code"] != "ROLLED_BACK"
            or rollback["revision"] != 2 or rollback["evidence"]["target_request_id"] != candidate["request_id"]
            or duplicate["evidence"] != candidate["evidence"] or not all(
                r["session"] == candidate["session"] for r in (duplicate, rollback))):
        raise ValueError("incomplete publication, duplicate or rollback evidence")
    current, back = candidate["evidence"], rollback["evidence"]
    from ...managed.planner import digest as plan_id
    plan = candidate["plan"]
    contract = plan["verification"]
    if (plan["plan_id"] != plan_id({k:v for k,v in plan.items() if k != "plan_id"})
            or contract != planning_contract(plan, frozen=contract)
            or duplicate["plan"] != plan or plan["base_revision"] != 0
            or current["request_id"] != candidate["request_id"] or back["request_id"] != rollback["request_id"]):
        raise ValueError("publication plan or request identity changed")
    expected_files = {e["path"] for name in config["release"] for e in config["fixtures"][name]["edits"]}
    changes = plan["source"]["files"]
    before = {entry["path"]:entry["base"] for entry in changes}
    after = {entry["path"]:entry["target"] for entry in changes}
    if (set(before) != expected_files or len(before) != len(changes)
            or capture["native"]["data"]["meta"]["files"] != before
            or capture["cold"]["data"]["meta"]["files"] != after):
        raise ValueError("cold V2 or original V1 is not the published source pair")
    if (contract["mode"] != "LIGHT" or not reverses(back, current) or not confirm(current, contract=contract)
            or not confirm(back, contract=contract) or not back["verification"]["plan"]["undo"]
            or current["light"]["reference_id"] != back["light"]["reference_id"]
            or current["before"] != back["after"] or back["verification"]["active_version"] != "base"):
        raise ValueError("lossless LIGHT recovery was not demonstrated")
    active = capture["hot"]["data"]["meta"]
    initial = capture["plugin"]["data"]["before"]["off"]["workers"]
    restored = capture["restored"]["data"]["after"]["off"]["workers"]
    if (current["instance"] != active["instance"] or back["instance"] != current["instance"]
            or current["verification"]["active_version"] != active["active"]
            or any(not all(x[k] == y[k] for k in ("rank", "pid", "resources", "layout", "active", "lineage"))
                   for x, y in zip(initial, restored))):
        raise ValueError("active publication, Worker or parent resources changed")
    names = {t["name"] for t in current["verification"]["execution"]["plan"]["targets"]}
    for k in config["release"]:
        for name, params in config["fixtures"][k].get("parameters", {}).items():
            observed = [dict(t["parameters"]) for t in current["verification"]["execution"]["plan"]["targets"]
                        if t["name"] == name and t["kind"] == "triton"]
            if len(observed) != config["tp"] or any(p != params for p in observed):
                raise ValueError("release parameter changed: " + name)
    expected = set().union(*(config["fixtures"][k]["targets"] for k in config["release"]))
    if not expected <= names:
        raise ValueError("missing release target")
    return {"status": PASS, "candidate": current["verification"]["active_version"],
            "restored": back["verification"]["active_version"], "targets": sorted(names)}


def functions(path, config, mode):
    from .runner import templates
    start, end = (deploy.load(path/name) for name in ("initial.json", "final.json"))
    for state in (start, end):
        idle.evaluate(state, tp=config["tp"], revision=0, mode=mode)
    if (start["instance"] != end["instance"] or any(
            r["active"] != "base" or not all(r[k] == s[k] for k in ("pid", "active", "lineage", "resources", "layout"))
            for r,s in zip(start["workers"], end["workers"]))):
        raise ValueError("fixture service was replaced or left a change installed")
    inventory = deploy.load(path/"inventory.json")
    records = [json.loads(s) for s in (path/"workloads.jsonl").read_text().splitlines()]
    if ([r["id"] for r in records] != [w.key for w in templates(config["discovery"])]
            or any(r["world"] != config["tp"] or r["instance"] != start["instance"]
                   or r["layout"] != start["workers"][0]["layout"] for r in records)
            or explore.index(records) != deploy.load(path/"index.json") or not inventory):
        raise ValueError("coverage index not reproduced")
    checks, targets = {}, {}
    for case in config["required_cases"]:
        folder = path/case
        spec = config["fixtures"][case]
        fixture = deploy.load(folder/"manifest.json")
        result = deploy.load(folder/"trial.json")
        edits = spec.get("edits", [])
        plan = result["plan"]
        if (not fixture["test_only"] or digest(spec) != fixture["fixture"] or fixture["case"] != case
                or plan["instance"] != start["instance"] or result["evidence"]["instance"] != start["instance"]
                or set(fixture["files"]) != {e["path"] for e in edits}
                or edits and fixture["files"] != {r["path"]:{"before":r["base"],"after":r["target"]}
                                                    for r in plan["source"]["files"]}
                or not edits and plan["spec"]["variant"] != spec["spec"]["code"][0]["source"]):
            raise ValueError("trial fixture changed")
        audit = variants.check_trial(result, spec)
        if audit["ranks"] != config["tp"] or audit != deploy.load(folder/"audit.json"):
            raise ValueError("inconsistent per-object trial")
        checks[case] = audit
        targets[case] = {**audit, "site": plan["spec"]["site"]}
    from .inventory import coverage
    covered = coverage(inventory, records, targets)
    return {"status": PASS, "trials": checks, "registered_sources": len(inventory), "windows": len(records),
            "coverage": covered}


def evaluate(root, config):
    result = {"version": VERSION, "mode": "FULL", "config": digest(config), "name": config["name"], "modes": {}}
    gates = []
    for mode in config["modes"]:
        base = Path(root)/mode
        report = result["modes"][mode] = {"comparisons": {}, "checks": {}}

        def checked(name, fn):
            try:
                value = fn()
                state = value.get("status", PASS) if isinstance(value, dict) else PASS
                report["checks"][name] = {"status": state}
                gates.append(state)
                return value
            except (OSError, KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
                state = FAIL if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else INCONCLUSIVE
                report["checks"][name] = {"status": state, "reason": str(exc)[:320]}
                gates.append(state)
                return None

        report["functions"] = checked("functions", lambda: functions(base/"functions", config, mode))
        roles, repeats = {}, {}
        for role in compare.ROLES:
            checked_role = checked("capture/"+role, lambda: role_data(base/role, config, mode, role))
            if checked_role is not None:
                roles[role] = checked_role
                metrics = checked("performance/"+role, lambda: performance(base/role, checked_role["data"], config))
                if metrics:
                    repeats[role] = metrics
        if len(roles) == len(compare.ROLES):
            report["versions"] = checked("versions", lambda: registration(roles, config))
            report["publication"] = checked("publication", lambda: release(base, roles, config))
        if len({v[1] for v in repeats.values()}) > 1:
            report["checks"]["tool"] = {"status": INCONCLUSIVE, "reason":"benchmark commands differ"}
            gates.append(INCONCLUSIVE)
        for first, second in config["comparisons"]:
            pair = first+"-"+second
            detail = report["comparisons"][pair] = {}
            if first in roles and second in roles:
                detail["accuracy"] = checked(pair+"/accuracy", lambda: compare.accuracy(
                    roles[first]["data"]["samples"][0], roles[second]["data"]["samples"][0],
                    config["cases"], config["policy"]))
            if first in repeats and second in repeats:
                detail["performance"] = checked(pair+"/performance", lambda: compare.performance(
                    repeats[first][0], repeats[second][0], config["performance"]))
        report["status"] = verdict(row["status"] for row in report["checks"].values())
    result["status"] = verdict(gates)
    return result


def markdown(report):
    lines = ["# FULL 验收结果", "", "**"+report["status"]+"**", "", "配置摘要 `"+report["config"]+"`"]
    for mode, value in report["modes"].items():
        lines.extend(["", "## "+mode+" · "+value["status"], ""])
        for name,item in value["checks"].items():
            if item["status"] != PASS:
                lines.append("- "+name+" · "+item["status"]+" · "+item.get("reason","请查看逐项结果"))
        for name, detail in value["comparisons"].items():
            if "accuracy" in detail and detail["accuracy"]:
                accuracy = detail["accuracy"]
                lines.extend(["", "### "+name, "", "精度 "+accuracy["status"]+"，共 "+
                              str(accuracy.get("tokens",0))+" 个生成 Token。"])
            if detail.get("performance"):
                lines.extend(["", "| 指标 | 基准 | 对照 | 退化 | 上限 | 结论 |","|---|---:|---:|---:|---:|---|"])
                for metric, item in detail["performance"].get("metrics", {}).items():
                    lines.append(f"| {metric} | {item['reference']:.4f} | {item['candidate']:.4f} | "
                                 f"{item['regression']:.2%} | {item['threshold']:.2%} | {item['status']} |")
    return "\n".join(lines)+"\n"

"""Offline FULL acceptance and isolated collection phases for hr verify."""
from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
import uuid

from ..model import PASS, INCONCLUSIVE, Policy, digest
from ..workloads import Wave
from . import aisbench, compare, deploy, explore, idle, inventory, report, variants


def configuration(path):
    path = Path(path).resolve(strict=True)
    cfg = deploy.load(path)
    perf = cfg["performance"]
    compare.valid_performance(perf)
    Policy.parse(cfg["policy"])
    if (cfg["version"] != 1 or not cfg["name"] or not cfg["model"] or not cfg["served_model"]
            or sorted(cfg["modes"]) != ["eager", "graph"] or type(cfg["tp"]) is not int or cfg["tp"] < 1
            or sorted(map(tuple,cfg["comparisons"])) != sorted(compare.PAIRS)
            or cfg["wire"].get("temperature") != 0 or cfg["wire"].get("ignore_eos") is not True
            or type(cfg["wire"]["logprobs"]) is not int or not 1 <= cfg["wire"]["logprobs"] <= 32
            or type(cfg["wire"]["seed"]) is not int or cfg["accuracy_repeats"] < 2
            or not cfg["cases"] or len({t["id"] for t in cfg["cases"]}) != len(cfg["cases"])
            or any(not t["prompt"] or type(t["max_tokens"]) is not int or t["max_tokens"] <= 0 for t in cfg["cases"])
            or type(perf["measured_requests"]) is not int or perf["measured_requests"] < perf["min_completed"]
            or not cfg["required_cases"] or not cfg["release"] or not set(cfg["release"]) <= set(cfg["required_cases"])
            or set(cfg["fixtures"]) != set(cfg["required_cases"]) or
            any(not re.fullmatch(r"[A-Za-z][\w.-]{0,55}", k) or not spec["targets"]
                or bool(spec.get("spec")) == bool(spec.get("edits")) for k, spec in cfg["fixtures"].items())):
        raise ValueError("invalid modes, deployment, fixtures, sampling contract or required comparisons")
    data = (path.parent/cfg["dataset"]).resolve(strict=True)
    raw = data.read_bytes().replace(b"\r\n", b"\n")
    if (data.name != "requests.jsonl" or hashlib.sha256(raw).hexdigest() != cfg["dataset_sha256"]
            or len(raw.splitlines()) != perf["measured_requests"]
            or any(not json.loads(line)["question"] for line in raw.splitlines())):
        raise ValueError("AISBench input or digest changed")
    return cfg, data


def templates(profile):
    # Only synthetic token IDs. Never sample prompts from normal traffic.
    for size in profile["batches"]:
        yield Wave(tuple((101,103,109,117,195+i) for i in range(size)), 2)
    yield Wave(((101,103,109,117,195),), 1)
    yield Wave(((101,103,109,117,195),), 1, True)
    yield Wave(((117,)*16,), 3, True)
    for n in profile["long_inputs"]:
        yield Wave((tuple(101+(i*217)%3107 for i in range(n)),), 1)


def _request(target, action, **params):
    from ...managed.cli import request
    return asyncio.run(request(target, action, **params))


def collect_functions(args, cfg, base):
    status = _request(args.target, "status")
    root = args.workspace.resolve(strict=True)
    if (status["code"] != "READY" or status["revision"] or Path(status["workspace"]).resolve() != root
            or status.get("fixtures_only") is not True):
        raise ValueError("require a clean enrolled FULL service with ASCEND_HOTRELOAD_FULL_FIXTURES=1")
    start = deploy.state(args.target)
    idle.evaluate(start, tp=cfg["tp"], revision=0, mode=args.mode)
    base.mkdir(parents=True, exist_ok=False)
    deploy.store(base/"initial.json", start)
    profile = cfg["discovery"]
    windows = []
    with (base/"workloads.jsonl").open("x", encoding="utf-8") as log:
        for wave in templates(profile):
            result = _request(args.target, "verification-explore", wave=asdict(wave), sites=profile["sites"])
            log.write(json.dumps(result, allow_nan=False)+"\n")
            log.flush()
            if result.get("code") != "OK" or result["instance"] != start["instance"]:
                raise ValueError("unverified discovery wave: "+str(result)[:260])
            windows.append(result)
    index = explore.index(windows)
    deploy.store(base/"index.json", index)
    rows = inventory.summarize(inventory.source(root), windows)
    deploy.store(base/"inventory.json", rows)
    completed = {}
    try:
        for case in cfg["required_cases"]:
            completed[case] = variants.trial(root, base/case, case, cfg["fixtures"][case], target=args.target,
                                             session=status["session"], request_id="fixture-"+uuid.uuid4().hex)
    finally:
        with (base/"coverage.csv").open("x",newline="",encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["target","available_on_disk","loaded_on_all_ranks","discovery_waves","verified_trials"])
            for row in rows:
                if not row["in_inspected_modules"] and not row["adapter"]:
                    continue
                name = row["symbol"]
                matches = [case for case,value in completed.items()
                           if name in value["targets"] or name.split(".")[-1] in value["targets"]]
                writer.writerow([name, bool(row["file"]), row["all_loaded"], len(row["workloads"]), ",".join(matches)])
            for case, value in completed.items():
                for name in value["targets"]:
                    if name != "replay" and not any(item["symbol"].endswith("."+name) or
                                                   item["symbol"] == name for item in rows):
                        writer.writerow([name, True, True, sum(name in w["hits"] for w in index["waves"]), case])
    end = deploy.state(args.target)
    idle.evaluate(end, tp=cfg["tp"], revision=0, mode=args.mode)
    if start["instance"] != end["instance"] or any(r["active"] != "base" for r in end["workers"]):
        raise ValueError("function trials did not restore the same instance")
    deploy.store(base/"final.json", end)
    return {"status": PASS, "trials": len(completed), "waves": len(windows)}


def execute(args):
    cfg, data = configuration(args.config)
    if args.check:
        return {"status": PASS, "scope":"configuration", "config":digest(cfg),
                "cases":len(cfg["cases"]), "objects":cfg["required_cases"], "modes":cfg["modes"]}
    if args.check_aisbench:
        tool = aisbench.discover(args.executable)
        return {"status": PASS, "scope":"AISBench", "executable":tool.argv[0], "version":tool.version}
    if args.functions:
        if not args.mode or not args.workspace or not args.target:
            raise ValueError("--functions requires --mode, --workspace and --target")
        return collect_functions(args, cfg, args.output/args.mode/"functions")
    if args.capture or args.performance or args.seal:
        if not args.role or not args.mode:
            raise ValueError("expected --mode and --role")
        path = args.output/args.mode/args.role
        if args.capture:
            if not args.metadata:
                raise ValueError("--capture requires --metadata")
            record = deploy.capture(path, args.url, args.target, cfg, args.mode, args.role, deploy.load(args.metadata))
            return {"status":record["status"], "scope":"accuracy", "deployment":record["deployment"]}
        data_record = deploy.load(path/"accuracy.json")
        if data_record["config"] != digest(cfg) or data_record["status"] != PASS:
            raise ValueError("the expected accuracy capture is unavailable")
        if args.seal:
            stamp = deploy.anchor(args.url, args.target, data_record["meta"], cfg)
            deploy.store(path/"after-benchmark.json", stamp)
            if stamp != data_record["after"]:
                raise ValueError("OFF or deployment drift")
            return {"status":PASS,"scope":"deployment"}
        if args.tokenizer is None:
            raise ValueError("--performance requires --tokenizer")
        host = urlsplit(args.url)
        perf = cfg["performance"]
        metrics = []
        for i in range(perf["min_runs"]):
            if deploy.active_model(args.url, cfg["served_model"]) != data_record["after"]["model"]:
                raise ValueError("model endpoint changed")
            metrics.append(aisbench.run(path/"performance"/str(i), dataset=data, model=cfg["served_model"],
                                tokenizer=args.tokenizer, host=host.hostname, port=host.port,
                                count=perf["measured_requests"], concurrency=perf["concurrency"],
                                output_length=perf["output_length"], warmups=perf["warmups"],
                                seed=cfg["wire"]["seed"], executable=args.executable))
        return {"status":PASS, "scope":"collection", "runs":len(metrics)}
    result = report.evaluate(args.output, cfg)
    target = args.report_dir or args.output
    target.mkdir(parents=True, exist_ok=True)
    (target/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (target/"report.md").write_text(report.markdown(result), encoding="utf-8")
    return {"status":result["status"], "scope":"FULL", "report":str(target/"report.json")}


def main(argv):
    parser = argparse.ArgumentParser(prog="hr verify", allow_abbrev=False, description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("verification"))
    parser.add_argument("--report-dir", type=Path, help="write a separate offline report")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--check", action="store_true", help="validate config and dataset without any connection")
    choices.add_argument("--check-aisbench", action="store_true")
    choices.add_argument("--functions", action="store_true", help="use only on a dedicated FULL fixture deployment")
    choices.add_argument("--capture", action="store_true", help="freeze role identity and deterministic completions")
    choices.add_argument("--performance", action="store_true", help="measure one isolated role using AISBench")
    choices.add_argument("--seal", action="store_true", help="confirm OFF and process identity after the benchmark")
    parser.add_argument("--mode", choices=("graph","eager"))
    parser.add_argument("--role", choices=compare.ROLES)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--executable", help="explicit AISBench executable or installation directory")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    try:
        value = execute(args)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, OSError,
            RuntimeError, subprocess.SubprocessError, asyncio.TimeoutError) as exc:
        value = {"status": INCONCLUSIVE, "reason": type(exc).__name__+": "+str(exc)[:450]}
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))
    return 0 if value["status"] == PASS else 1


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))

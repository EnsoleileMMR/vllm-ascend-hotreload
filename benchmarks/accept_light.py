"""Offline verification of the frozen four-arm A5 experiment.

Run from a checkout with python -m benchmarks.accept_light ROOT LABEL... --output DEST.
Read each original reply. A summary CSV alone cannot establish a passing run.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path, PurePosixPath
import re

from . import agent_loop
from .compare_light import process, read, require, summarize


GATES = Path(__file__).with_name("acceptance") / "light.json"
GATE_DIGEST = "2236d0d0ce0279280fa7f566493aadcc26e719a08bd2c81e7e65039a34b65f87"
SITES = {
    "sample": "runner.sample_tokens",
    "model": "model.language_model.model.forward",
    "hc": "runner.function.vllm_ascend.ops.triton.qwen4_exp.hc._hc_combine_final",
}
TOPOLOGY = dict(api=1, nodes=1, dp=1, tp=2, ep=False, pp=1, pcp=1, dcp=1)


def fingerprint(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def gate_config(path=GATES):
    # Changing a gate requires a new, pre-registered experiment.
    require(fingerprint(path) == GATE_DIGEST, "unregistered experiment policy")
    cfg = read(path)
    require(fingerprint(Path(agent_loop.__file__)) == cfg["policy_sha256"], "wrong agent policy")
    return cfg


def candidate(row, reply, base):
    plan = reply["plan"]
    case = row["case"]
    recapture = row["mode"] == "graph" and case in ("hc", "model")
    require(plan["runtime"]["recapture"] is recapture and plan["topology"] == TOPOLOGY, "mode or TP changed")
    require(row["controller_ns"] == reply["controller_ns"] and
            0 < row["gate_ns"] <= row["controller_ns"] <= row["cli_ns"] and
            row["patch_loop_ns"] == row["loop_ns"] - row["planner_ns"], "clock does not match receipt")
    if case == "rank":
        variant = ("tile4096", "tile2048")[row["actual_index"] % 2]
        spec = dict(kind="triton", site="sample.token_ranks", variant=variant)
        payload = {"code": [dict(kind="triton", target=spec["site"], source=variant)]}
        require(plan["spec"] == spec and row["variant"] == sha256(json.dumps(payload).encode()).hexdigest(),
                "wrong rank kernel")
    else:
        source = plan["source"]
        file, = source["files"]
        require(plan["spec"]["targets"] == [SITES[case]] and file["path"] == agent_loop.FILES[case][0]
                and file["target"] == row["variant"] and file["target"] != file["base"], "wrong source or no edit")
        sig = (source["base_commit"], source["base_tree"], file["base"])
        require(sig == base.setdefault(case, sig), "base source drifted")


def decision(row, previous, cfg):
    i = row["index"]
    req = row["agent"]
    group = row["arm"], row["case"]
    last = previous.get(group)
    require(i == (-1 if last is None else last["index"]+1) and -1 <= i < cfg["measured_per_block"]
            and row["warmup"] is (i == -1), "missing, duplicated or reordered iteration")
    options = [0, 1] if i < 0 or i%2 == 0 else [1 - last["agent"]["choice"]]
    require(req["policy"] == cfg["policy"] and req["choice"] in options and req["options"] == options
            and req["token_ids"] == [15+req["choice"]] and req["tokens"]["completion_tokens"] == 1
            and req["tokens"]["prompt_tokens"] > 0 and row["planner_ns"] > 0
            and re.fullmatch("[a-f0-9]{64}", req["prompt_sha256"]), "missing Qwen decision")
    if last is None:
        require(req["feedback"] == "none", "stale agent state")
    else:
        require(req["feedback"].endswith(" verified=True restored=True verdict="+last["decision"]),
                "previous result was not consumed")
    if i >= 0:
        expected = row["block"] * cfg["measured_per_block"] + i - i%2 + req["choice"]
        require(expected == row["actual_index"], "paired variant index mismatch")
    previous[group] = row


def manifest(root, labels, cfg):
    seen = Counter()
    plugins = {}
    base = {}
    files = {}
    for label in labels:
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,23}", label), "invalid block name")
        folder = root / label
        meta = read(folder/"session.json")
        args, state = meta["args"], meta["deployment"]
        require(args["label"] == label and args["series"] is True and args["policy"] == cfg["policy"]
                and args["rounds"] == cfg["measured_per_block"] and args["warmups"] == cfg["warmups"]
                and args["cases"] == cfg["cases"] and meta["script_sha256"] == cfg["policy_sha256"],
                label+": different protocol")
        require(state["limits"] == dict(max_num_active_reqs=8, max_num_scheduled_tokens=2048,
                                         long_prefill_token_threshold=0) and state["topology"] == TOPOLOGY
                and state["revision"] == 0 and state["code"] == "READY" and not state["pending_recovery"],
                label+": wrong initial state")
        arms = args["arms"]
        require(arms in (["A0","A1"], ["B0"], ["B1"]), label+": unexpected arm")
        role = arms[0][0]
        require(PurePosixPath(meta["plugin"]) ==
                PurePosixPath(args["plugin"])/"vllm_ascend_hotreload"/"__init__.py"
                and plugins.setdefault(role, args["plugin"]) == args["plugin"], label+": mixed package versions")
        logs = ["session.json", "iterations.jsonl", "complete.json"]
        files[label] = {name:fingerprint(folder/name) for name in logs}
        prev = {}
        for line in (folder/"iterations.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            require(row["case"] in args["cases"] and row["mode"] == args["mode"] and
                    row["arm"] in arms and row["block"] == args["block"], "unexpected run assignment")
            require(re.fullmatch(re.escape(label) + r"-[AB][01]-[a-z]+-r\d+", row["id"]), "invalid run id")
            decision(row, prev, cfg)
            candidate(row, read(folder/(row["id"]+".json")), base)
            seen[row["mode"],row["case"],row["arm"],row["block"],row["warmup"]] += 1
    counts = Counter()
    for key in product(cfg["modes"], cfg["cases"], cfg["arms"], range(cfg["blocks"])):
        counts[(*key, False)] = cfg["measured_per_block"]
        counts[(*key, True)] = cfg["warmups"]
    require(seen == counts, "incomplete four-arm matrix or missing warm-ups")
    require(plugins["A"] != plugins["B"] and len({s[:2] for s in base.values()}) == 1, "ambiguous reference")
    return {"packages":plugins, "base_edits":base, "blocks":files}


def judge(summary, cfg):
    expected = cfg["blocks"] * cfg["measured_per_block"]
    checks = {}
    failures = []
    for mode, case in product(cfg["modes"], cfg["cases"]):
        prefix = mode+"/"+case+"/"
        for arm in cfg["arms"]:
            group = summary["groups"][prefix+arm]
            require(group["samples"] == expected and group["blocks"] ==
                    {b:cfg["measured_per_block"] for b in range(cfg["blocks"])}, prefix+arm+": incomplete samples")
            for field in cfg["metrics"]:
                require(group[field]["n"] == expected, "missing primary latency")
        for arm in ("A0", "A1", "B0"):
            key = prefix+arm+"-B1"
            change = summary["comparisons"][key]
            for field in cfg["metrics"]:
                v = change[field]
                require(v["n"] == expected and v["block_ci"] and v["paired"]["n"] == expected, key+": invalid pairs")
                if arm != cfg["primary"][0]:
                    continue
                ok = (v["mean_saving_ms"] > cfg["mean_saving_ms_gt"] and
                      v["p95_saving_ms"] > cfg["p95_saving_ms_gt"] and
                      v["block_ci"][0] > cfg["paired_block_bootstrap"]["lower_95_ms_gt"])
                checks[key+"/"+field] = {"passed":ok, "mean_ms":v["mean_saving_ms"],
                                        "p95_ms":v["p95_saving_ms"], "mean_ci95_ms":v["block_ci"]}
                if not ok:
                    failures.append(key+"/"+field)
    return {"status":"FAIL" if failures else "PASS", "failures":failures, "checks":checks}


def run(root, labels, output):
    cfg = gate_config()
    evidence = manifest(root, labels, cfg)
    rows = process(root, labels)
    require(all(r["policy"] == "qwen" and r["recovered"] for r in rows), "not an actual restored Qwen trial")
    summary = summarize(rows, complete=True)
    result = judge(summary,cfg)
    result.update(version="ascend.agent-loop/1", labels=labels, iterations=len(rows),
                  warmup=sum(r["warmup"] for r in rows), policy=cfg, policy_id=GATE_DIGEST,
                  manifest=evidence, **summary)
    with (output/"iterations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result["csv_sha256"] = fingerprint(output/"iterations.csv")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("labels", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report = run(args.root, args.labels, args.output)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, ArithmeticError, OSError) as exc:
        report = {"status":"INCONCLUSIVE", "reason":str(exc), "labels":args.labels}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["status"], report.get("reason", report.get("failures", [])))
    return {"PASS":0, "FAIL":1, "INCONCLUSIVE":2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())

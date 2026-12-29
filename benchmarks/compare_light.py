"""Audit per-iteration receipts. Never replace a timeout or missing record with a zero."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as st


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aggregate(values):
    data = sorted(x for x in values if x is not None)
    if not data:
        return None
    return {"n": len(data), "mean": st.mean(data), "p50": st.median(data),
            "p95": data[math.ceil(.95 * len(data)) - 1], "max": data[-1], "min": data[0]}


def check(side, row, parent):
    graph = row["mode"] == "graph"
    l2 = graph and row["case"] in ("model", "hc")
    require([w["rank"] for w in side["workers"]] == [0, 1], "missing or duplicate rank")
    light = row["arm"].startswith("B")
    if light:
        report = side["verification"]
        require(report["status"] == "PASS" and report["mode"] == "LIGHT" and report["clean"], "no LIGHT verdict")
        require(report["plan"]["undo"] == parent, "direction")
        require(side["before"] == side["after"], "sample drift")
        require(not any(k in side["after"] for k in ("steps", "logits")), "unexpected full logits")
    for rank, w in enumerate(side["workers"]):
        g = w["graph"]
        require(w["ok"] and w["stage"] == "clean" and g["ready"] and not w.get("probe_active"), "dirty status")
        require(g["shapes"] == ([1, 2, 4, 8] if graph else []), "graph inventory or mode changed")
        require(g["kind"] == ("full" if graph else "eager"), "runtime graph mode changed")
        if l2:
            require(set(g["replays"]) == set(g["descriptors"]) and min(g["replays"].values()) > 0, "missing graph")
        if parent:
            require(not w["lineage"] and w["active"] is None, "wrong parent lineage")
            if light and row["case"] == "hc":
                witness = side["verification"]["execution"]["rows"][rank]["proof"]
                require(any(e["parameters"].get("BLOCK_SIZE") == 1024 for e in witness["observations"]),
                        "original parent tile not reached")
            continue
        s = w["active"]["stats"]
        require(s["current"] and s["installed"] and s["calls"] > 0, "candidate not executed")
        if l2:
            require(set(w["recordings"]) == set(g["descriptors"]) and min(w["recordings"].values()) > 0,
                    "capture gaps")
        if row["case"] == "hc":
            tile = (512, 256)[row["actual_index"] % 2]
            js = s["joint"]
            require(js["parameters"] and all(p["BLOCK_SIZE"] == tile for p in js["parameters"].values()),
                    "wrong effective kernel tile")
            require(not js["retired_calls"] and not js["parameter_misses"] and js["binaries"], "no compiler evidence")
        if row["case"] == "rank":
            require(s["jit"] and not s["unidentified_jit_launches"], "no JIT evidence")
            if light:
                tile = (4096, 2048)[row["actual_index"] % 2]
                require(s["observations"] and all(e["parameters"]["TILE"] == tile for e in s["observations"]),
                        "rank kernel parameters changed")


def audit(row, response, session, label):
    from vllm_ascend_hotreload.verifier.application import confirm
    e = response["evidence"]
    light = row["arm"].startswith("B")
    undo = e["restoration"]
    require(not response.get("replayed") and response["code"] == "TRIAL_RESTORED" and response["revision"] == 0
            and response["baseline_restored"] and e["baseline_restored"], "missing restored transaction")
    require(response["session"] == session and e["request_id"] == row["id"] == response["request_id"]
            and e["admission_closed_ns"] == row["gate_ns"], "wrong instance, receipt or clock")
    require(0 < row["gate_ns"] < row["loop_ns"] and row["loop_ns"] == sum(row[k] for k in (
        "planner_ns", "edit_ns", "cli_ns", "review_ns")), "incomplete loop intervals")
    require(("benchmark" in e) == (row["arm"] == "A0"), "unexpected benchmark")
    if light:
        require(confirm(e, trial=True, contract=response["plan"]["verification"]), "LIGHT receipt audit failed")
        require(row["arm"] != "B0" or all(c["result"] == "disabled" for c in e["light"]["cache"]), "wrong B0")
        require(row["arm"] != "B1" or row["warmup"] or e["before_source"] == "cache", "cold B1")
    else:
        for key in ("output", "logits"):
            require(e["before"][key] == e["after"][key] == undo["after"][key], "baseline output drift")
    check(e, row, False)
    check(undo, row, True)
    for a, b in zip(e["workers"], undo["workers"]):
        delta = int(response["plan"]["runtime"]["recapture"])
        require(a["pid"] == b["pid"] and a["resources"] == b["resources"] and a["epoch"] + 1 == b["epoch"]
                and b["graph"]["rebuilds"] - a["graph"]["rebuilds"] == delta, "resource or epoch drift")
    return measure(label, row, response)


def measure(label, row, response):
    e = response["evidence"]
    sides = (e, e["restoration"]) if "restoration" in e else (e,)
    events = e["tx_profile"]["events"]
    waves = [x for x in events if x["kind"] == "wave" and x["phase"] != "benchmark"]
    baseline = [x for x in waves if x.get("step") == "verify_baseline"]
    other = [x for x in waves if x not in baseline]
    rpc = [x for x in events if x["kind"] == "rpc"]
    queries = [x for x in rpc if x["action"] in ("collect", "scores", "seal") or
               (x["action"] == "status" and x.get("step") == "verify_candidate")]
    spans = [x for x in rpc if "local_spans" in x]

    def interval(items):
        return sum(e["ns"] for e in items) / 1e6

    def worst(key, phase=None):
        return sum(max(r.get(key, 0) for r in item["local_spans"]) for item in spans
                   if phase is None or item["phase"] == phase) / 1e6

    def comp(rank):
        return [v for item in spans for v in item["local_spans"][rank].get("compiler_events", [])]

    records = [comp(i) for i in range(2)]
    known = [r["compiler_available"] for item in spans for r in item["local_spans"] if "compiler_available" in r]
    clock_available = known and all(known)
    judges = sum(s.get("judge_ns", 0) for s in sides) / 1e6
    out = {k: row[k] for k in ("arm", "mode", "case", "block", "id", "actual_index", "warmup", "variant", "decision")}
    out.update(label=label, policy=row["agent"]["policy"], cache=e.get("before_source", "sampled"),
               recovered=True, lineage=e["workers"][0]["epoch"],
               order=row["index"], version=response["plan"]["spec"]["variant"])
    out.update({k[:-3] + "_ms": row[k] / 1e6 if row.get(k) is not None else None for k in (
        "planner_ns", "edit_ns", "cli_ns", "controller_ns", "gate_ns", "review_ns", "patch_loop_ns", "loop_ns")})
    out.update(baseline_ms=sum(s["timings"].get("baseline", 0) for s in sides) * 1000,
               baseline_batch_ms=interval(baseline), baseline_waves=len(baseline),
               baseline_requests=sum(x["requests"] for x in baseline),
               verification_ms=interval(other), validation_waves=len(other),
               validation_requests=sum(x["requests"] for x in other),
               total_waves=len(waves), total_requests=sum(x["requests"] for x in waves),
               prompt_tokens=sum(x["input_tokens"] for x in waves) if all("input_tokens" in x for x in waves) else None,
               generated_tokens=sum(x["requests"] * x["tokens"] for x in waves),
               probe_install_ms=worst("probe_install"), probe_clean_ms=worst("probe_clean"),
               binding_incl_observer_ms=worst("bind_including_probe"),
               prepare_ms=sum(s["timings"]["prepare"] for s in sides) * 1000,
               collection_ms=interval(queries), judge_ms=judges, collection_judge_ms=interval(queries) + judges,
               graph_ms=worst("graph"), graph_candidate_ms=worst("graph", "candidate"),
               graph_parent_ms=worst("graph", "restore"), rpc_calls=len(rpc), collection_calls=len(queries),
               reply_bytes=sum(x["reply_bytes"] for x in rpc) if all("reply_bytes" in x for x in rpc) else None,
               candidate_inference_ms=interval([x for x in other if x["phase"] == "candidate"]),
               restoration_inference_ms=interval([x for x in other if x["phase"] == "restore"]),
               controller_to_gate_ms=(row["controller_ns"] - row["gate_ns"])/1e6 if row.get("controller_ns") else None,
               engine_ms=e["elapsed_s"]*1000,
               compile_ms=max(sum(k["ns"] for k in r if not k["hit"]) for r in records)/1e6 if clock_available else None,
               jit_disk_ms=max(sum(k["ns"] for k in r if k["hit"]) for r in records)/1e6 if clock_available else None,
               compilations=sum(not k["hit"] for r in records for k in r) if clock_available else None,
               disk_hits=sum(k["hit"] for r in records for k in r) if clock_available else None)
    return out

def block_interval(pairs):
    blocks = defaultdict(list)
    for block, delta in pairs:
        blocks[block].append(delta)
    if len(blocks) < 3:
        return None
    means = [st.mean(x) for x in blocks.values()]
    rng = random.Random(20261228)
    data = sorted(st.mean(rng.choices(means, k=len(means))) for _ in range(5000))
    return [data[124], data[4874]]


def summarize(data, complete=False):
    groups = defaultdict(list)
    lookup = defaultdict(dict)
    for row in data:
        if row["warmup"]:
            continue
        group = (row["mode"], row["case"], row["arm"])
        key = (row["block"], row["actual_index"], row["variant"])
        require(key not in lookup[group], "duplicate paired key: " + row["id"])
        lookup[group][key] = row
        groups[group].append(row)
    report = {}
    for group, rows in sorted(groups.items()):
        fields = [k for k in rows[0] if k.endswith("_ms") or k in (
            "validation_waves", "validation_requests", "baseline_requests", "baseline_waves", "total_waves",
            "total_requests", "rpc_calls", "collection_calls", "reply_bytes", "generated_tokens", "prompt_tokens",
            "compilations", "disk_hits")]
        item = {k: aggregate([x[k] for x in rows]) for k in fields}
        block_counts = Counter(r["block"] for r in rows)
        if complete:
            require(block_counts == Counter({i: 20 for i in range(5)}), "expected 5x20: " + str(group))
        item.update(samples=len(rows), blocks=dict(block_counts), cache=dict(Counter(x["cache"] for x in rows)),
                    valid_loops_per_hour=3600000/item["loop_ms"]["mean"],
                    decision=dict(Counter(x["decision"] for x in rows)))
        report["/".join(group)] = item
    comparisons = {}
    for mode in ("eager", "graph"):
        for case in ("sample", "rank", "model", "hc"):
            new = lookup[(mode, case, "B1")]
            for name in ("A1", "A0", "B0"):
                base = lookup[(mode, case, name)]
                if complete:
                    require(new and new.keys() == base.keys(), f"unmatched {mode}/{case}/{name}")
                if not new or base.keys() != new.keys():
                    continue
                item = {}
                for field in ("gate_ms", "loop_ms", "patch_loop_ms", "controller_ms"):
                    if any(v[field] is None for v in (*base.values(), *new.values())):
                        continue
                    a = aggregate([r[field] for r in base.values()])
                    b = aggregate([r[field] for r in new.values()])
                    diffs = [(k[0],base[k][field]-new[k][field]) for k in sorted(new)]
                    item[field] = dict(n=len(new), mean_saving_ms=a["mean"]-b["mean"],
                                       p95_saving_ms=a["p95"]-b["p95"],
                                       mean_reduction_pct=100*(1-b["mean"]/a["mean"]),
                                       p95_reduction_pct=100*(1-b["p95"]/a["p95"]),
                                       speedup=a["mean"]/b["mean"],
                                       paired=aggregate([d for _, d in diffs]), block_ci=block_interval(diffs))
                comparisons[f"{mode}/{case}/{name}-B1"] = item
    return {"groups": report, "comparisons": comparisons}


def process(root, labels):
    data = []
    ids = set()
    sessions = set()
    for label in labels:
        folder = root/label
        meta = read(folder/"session.json")
        session = meta["deployment"]["session"]
        end = read(folder/"complete.json")
        require(session == end["end"]["session"] and end["end"]["revision"] == 0
                and end["end"]["code"] == "READY", label + ": no final recovery")
        require(session not in sessions, "block shares a non-fresh session")
        sessions.add(session)
        records = [json.loads(line) for line in (folder/"iterations.jsonl").read_text().splitlines()]
        require(len(records) == end["count"] == len(meta["args"]["cases"])*len(meta["args"]["arms"])*(
            meta["args"]["rounds"]+meta["args"]["warmups"]), "incomplete block")
        epoch = None
        for row in records:
            name = row["id"]
            require(name.startswith(label+"-") and name not in ids, name)
            ids.add(name)
            row.setdefault("agent", {"policy":"fixed"})
            row.setdefault("planner_ns",0)
            row.setdefault("patch_loop_ns", row["loop_ns"])
            row.setdefault("actual_index", row["block"]*meta["args"]["rounds"]+row["index"])
            receipt = folder/(name+".json")
            try:
                result = audit(row, read(receipt), session, label)
                require(epoch is None or result["lineage"] == epoch+2, "nonconsecutive epoch")
            except Exception as exc:
                raise ValueError(name+": "+str(exc)) from exc
            epoch = result["lineage"]
            result["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
            data.append(result)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("labels",nargs="+")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--complete",action="store_true")
    args = p.parse_args()
    rows = process(args.root, args.labels)
    report = summarize(rows,args.complete)
    report.update(iterations=len(rows), warmup=sum(r["warmup"] for r in rows),
                  labels=args.labels, percentile="nearest-rank", version="ascend.agent-loop/1")
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (args.output/"iterations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("audited", len(rows), "including", report["warmup"], "warmups")
    for name, group in report["groups"].items():
        print(name, group["samples"], *(round(group[k][stat],1)
              for k in ("gate_ms","loop_ms") for stat in ("mean","p95")))


if __name__=="__main__":
    main()

"""Recompute each AISBench job from raw times and token IDs, including the control."""

import re
from statistics import median

from . import sensors
from .policy import AIS, CFG, POLICY, PORT, check, diff, hash_json, lines, load, measure, prompt, target_rounds, verdict


def output(folder, ready, scene):
    invocation = load(folder / "invocation.json")
    inputs, outputs, concurrency, count = AIS["scenes"][scene]
    check(
        invocation
        == dict(
            **ready,
            prompt=prompt(scene),
            scene=scene,
            generation={
                "temperature": CFG["temperature"],
                "ignore_eos": CFG["ignore_eos"],
                "seed": CFG["seed"],
                "return_token_ids": True,
            },
            count=count,
            warmups=AIS["warmups"],
            concurrency=concurrency,
            output=outputs,
        )
        and len(invocation["prompt"]) == inputs,
        "changed request or client",
    )
    raw = lines(folder / "raw.jsonl")
    result, records = measure(raw, scene)
    check(
        result == load(folder / "metrics.json") and result["valid"] and len(records) == count,
        "invalid AISBench output, raw mismatch or request failure",
    )
    check(
        max(row["end_ns"] for row in raw if row["id"] < 0) <= min(row["start_ns"] for row in raw if row["id"] >= 0),
        "warm-up overlaps timed requests",
    )
    for row in raw:
        check(row["start_ns"] < row["end_ns"] and row["id"] < count, "wrong time boundary")
    data = load(folder / "ais.json")
    common = data["throughput"]
    check(
        (folder / "ais.csv").stat().st_size > 100
        and common["Total Requests"]["total"] == count
        and common["Failed Requests"]["total"] == 0
        and common["Max Concurrency"]["total"] == concurrency,
        "missing AISBench records or changed sample size",
    )
    for key, field in (("qps", "Request Throughput"), ("token_s", "Output Token Throughput")):
        check(abs(result[key] - float(common[field]["total"].split()[0])) <= 0.00011, "AISBench rate mismatch")
    for stat, column, key in (
        ("TTFT", "Average", "ttft_ms"),
        ("TPOT", "Average", "tpot_ms"),
        ("E2EL", "P95", "p95_ms"),
    ):
        metric = data["latency"][stat]["total"]
        value, unit = metric[column].split()
        check(
            metric["N"] == count and unit == "ms" and abs(float(value) - result[key]) <= 0.11,
            "AISBench timing mismatch",
        )
    return result, (min(r["start_ns"] for r in raw), max(r["end_ns"] for r in raw))


def conditions(row):
    # Keep the complete npu-smi text. Parse only stable fields for comparison.
    smi = row["smi"]
    cards = re.findall(r"^\|\s*(\d+)\s*\|\s*Ascend950PR\s*\|\s*(\w+)", smi, re.M)
    check(cards == [("0", "OK"), ("1", "OK")], "unexpected card health or numbering")
    buses = re.findall(r"\b[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]\b", smi)
    return buses


def inspect_round(queue, ready, row, mode, stage, participants):
    index = row["id"]
    group, phase, scene = row["group"], row["phase"], row["scene"]
    revision, chain, generation = stage
    check(row["revision"] == revision, "invalid sample revision")
    expected = dict(group=group, phase=phase, scene=scene, repeat=row["repeat"], policy=POLICY, id=index)
    check(load(queue / f"start-{index:04d}.json") == expected, "client received a different job")
    result, interval = output(queue / f"ais{index:04d}", ready, scene)
    check(
        result == row["result"] == load(queue / f"done-{index:04d}.json") and hash_json(result) == row["sha256"],
        "edited measurements",
    )
    before, after = [load(queue / f"off-{index:04d}-{s}.json") for s in ("before", "after")]
    for point in (before, after):
        sensors.verify_state(point, mode, revision, chain, generation)
        check(sensors.participants(point) == participants, "different service for performance")
    check(row["clean"] == sensors.compare_off(before, after, mode, revision), "inconsistent OFF comparison")
    env = [load(queue / f"environment-{index:04d}-{s}.json") for s in ("before", "after")]
    buses = conditions(env[0])
    check(conditions(env[1]) == buses, "NPU changed in a round")
    check(
        env[0]["time_ns"] <= before["utc_ns"] <= interval[0] < interval[1] <= after["utc_ns"] <= env[1]["time_ns"],
        "unfenced measurement timestamps",
    )
    return {
        **expected,
        **result,
        "start_ns": interval[0],
        "end_ns": interval[1],
        "load1": [e["load"][0] for e in env],
        "buses": buses,
    }


def examine(base, folder, name, stages, participants, pilot=False):
    queue = base / "queue"
    ready = load(queue / "ready.json")
    check(
        ready["aisbench"] == AIS["version"]
        and ready["policy"] == POLICY
        and ready["url"] == f"http://127.0.0.1:{PORT}/v1/completions"
        and set(ready["libraries"]) >= {"VLLMCustomAPI", "DefaultPerfMetricCalculator", "RequestOutput"},
        "unexpected AISBench build",
    )
    mode, kind = name.split("-")
    points, ledger = {}, []
    for row in lines(folder / "rounds.jsonl"):
        phase, scene = row["phase"], row["scene"]
        runs = points.setdefault(phase, {}).setdefault(scene, [])
        check(
            row["group"] == name and row["repeat"] == len(runs) + 1 and phase in stages,
            "wrong group, phase or duplicate",
        )
        entry = inspect_round(queue, ready, row, mode, stages[phase], participants)
        check(not ledger or ledger[-1]["end_ns"] < entry["start_ns"], "overlapping AISBench jobs")
        ledger.append(entry)
        runs.append(row["result"])
    check(list(points) == list(stages), "non-sequential checkpoints")
    for phase, by_scene in points.items():
        expected = ["A"] if pilot else AIS["fault"][mode] if phase == "fault" else AIS["warmup_order"]
        if not pilot and phase == "fault":
            checks = [v for ref in ("0", "100") for k in expected for v in diff(points[ref][k], by_scene[k]).values()]
            if any(v["over"] or v["near"] or abs(v["regression"] - v["limit"]) <= v["spread_band"] for v in checks):
                expected = AIS["warmup_order"]
        check(
            set(by_scene) == set(expected) and by_scene == load(folder / ("point-" + phase + ".json")),
            "missing scene, extension or inconsistent point",
        )
        for scene, results in by_scene.items():
            if pilot:
                check(len(results) == 1, "diagnostic is not isolated")
                continue
            refs = {
                "0": [()],
                "100": [points["0"][scene]],
                "fault": [points["0"][scene], points["100"][scene]] if phase == "fault" else [],
            }[phase]
            goal = max(
                target_rounds(results[:n], ref, control=kind == "control")
                for ref in refs
                for n in range(1, len(results) + 1)
            )
            check(len(results) == goal, "non-reproducible adaptive repeat count")
    return points, ledger, ready


def combine(points, controls):
    control = {}
    for scene in AIS["warmup_order"]:
        if not controls:
            control[scene] = dict(status="INCONCLUSIVE", comparable=False, reason="missing no-update control")
            continue
        a, b = [[r for ref in controls for r in ref[phase][scene]] for phase in ("0", "100")]
        control[scene] = verdict(a, b)
    comparisons = {}
    for old, new in (("0", "100"), ("0", "fault"), ("100", "fault")):
        if new not in points:
            continue
        pair = comparisons[old + "-" + new] = {}
        for scene, current in points[new].items():
            reference = points[old][scene]
            pair[scene] = verdict(reference, current, drift=control[scene])
            pair[scene]["control"] = control[scene]["status"]
            # A difference between fresh no-update and treatment instances is
            # reported independently of within-service regression.
            controls0 = [r for ref in controls for r in ref["0"][scene]]
            if controls0:
                pair[scene]["prior_difference"] = diff(controls0, points["0"][scene])
                if len({r["token_hash"] for r in (*controls0, *current, *reference)}) != 1:
                    pair[scene].update(status="FAIL", reason="no-update control token drift")
    return comparisons, control


def centers(points):
    fields = ("qps", "token_s", "ttft_ms", "tpot_ms", "p95_ms", "ttft_p95_ms", "tpot_p95_ms", "e2e_ms")
    return {
        phase: {
            scene: dict(
                rounds=len(rows),
                n=sum(r["requests"] for r in rows),
                medians={field: median(r[field] for r in rows) for field in fields},
            )
            for scene, rows in data.items()
        }
        for phase, data in points.items()
    }

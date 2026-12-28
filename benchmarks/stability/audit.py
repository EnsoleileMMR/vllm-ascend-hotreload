"""Independently audit finite A5 runs. Never contact a service or import torch."""

import argparse
import csv
from pathlib import Path

from . import audit_perf, resources
from .audit_group import Replay
from .policy import CFG, POLICY, check, hash_json, load, save, sha


def status(items):
    values = set(items)
    if "FAIL" in values:
        return "FAIL"
    return "PASS" if values == {"PASS"} else "INCONCLUSIVE"


def write_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=fields)
        table.writeheader()
        table.writerows(rows)


def configuration(protocol, client):
    lab = protocol["lab"]
    runtime = {k: v for k, v in lab["sources"].items() if k.startswith("vllm_ascend_hotreload/")}
    check(len(runtime) > 30 and protocol["config"] == CFG and protocol["policy"] == POLICY, "changed test protocol")
    flags = lab["environment"]
    check(
        flags["ASCEND_HOTRELOAD_VERIFICATION"] == "light"
        and flags["ASCEND_HOTRELOAD_TIMINGS"] == "1"
        and flags["ASCEND_HOTRELOAD_LIGHT_AUDIT"] == flags["RSI_LIVE_AUDIT_WEIGHTS"] == "1"
        and flags["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        and flags["TASK_QUEUE_ENABLE"] == "0"
        and flags["RSI_LIVE_MAX_REBUILDS"] == str(CFG["graph_budget"])
        and flags["RSI_LIVE_MAX_RSS_MIB"] == str(CFG["thresholds"]["max_worker_rss_mib"])
        and flags["ASCEND_HOTRELOAD_LIGHT_CACHE"] == "128",
        "mismatched deployment options",
    )
    return hash_json(
        [
            runtime,
            client,
            {k: lab[k] for k in ("host", "python", "packages", "environment", "cache", "installed", "model_config")},
        ]
    )


def match_sources(base, root):
    sources = load(base / "protocol.json")["lab"]["sources"]
    for k, expected in sources.items():
        path = (root / k).resolve()
        check(
            path.is_relative_to(root.resolve()) and sha(path.read_bytes().replace(b"\r\n", b"\n")) == expected,
            "runner source differs from receipt " + k,
        )


def machine(pair, spans, hosts):
    """The A5 container reports Bus-Id NA. Confirm the host-side device mapping."""
    first, last = [dict(load(path)) for path in pair]
    start, stop = first.pop("time_ns"), last.pop("time_ns")
    check(first == last and all(start < a < b < stop for a, b in spans), "container or device changed")
    a5, ais = first["a5"], first["ais"]
    cards = ["/dev/davinci" + str(i) for i in CFG["device_ids"]]
    check(
        hosts == {(a5["hostname"], ais["hostname"])}
        and a5["image"] == "sha256:" + CFG["image"]
        and not a5["privileged"]
        and a5["net"] == "none"
        and ais["net"] == "container:" + a5["container"]
        and not ais["devices"]
        and not ais["privileged"]
        and ais["image"].startswith("sha256:")
        and a5["mounts"]["/models/" + CFG["model"]] is False
        and sorted(k for k in a5["devices"] if k != "/dev/davinci_manager") == sorted(cards),
        "not the requested isolated A5 pair or wrong image",
    )
    return dict(card_ids=CFG["device_ids"], a5=a5["image"], ais=ais["image"], first_ns=start, last_ns=stop)


def run(inputs, *, pilot=False, verify_source=False, hardware=None):
    groups, controls = {}, {}
    context, ids, measurements, curves, updates, sessions = set(), set(), [], [], [], set()
    totals = dict(
        effective=0,
        trials=0,
        publishes=0,
        official_rollbacks=0,
        faults=0,
        warmups=0,
        normal_rounds=0,
        fault_rounds=0,
        control_rounds=0,
        requests=0,
    )
    manifest, boundaries, processes = [], [], []
    spans = []
    buses, hosts = set(), set()
    for base in inputs:
        spec = load(base / "protocol.json")
        check(spec["pilot"] is pilot and spec["label"] == base.name, "diagnostic or name mismatch")
        if verify_source:
            match_sources(base, Path(__file__).resolve().parents[2])
        closed = load(base / "done.json")
        jobs = []
        check([item["key"] for item in closed["groups"]] == spec["groups"], "wrong experiment order")
        for key in spec["groups"]:
            check(
                key in [m + "-" + op for m in CFG["modes"] for op in ("control", *CFG["actions"])],
                "invalid measurement group",
            )
            replay = Replay(base, key, pilot)
            group, points, records, client = replay.verify()
            mode, kind = replay.mode, replay.kind
            group.update(campaign=base.name, mode=mode, operation=kind)
            check(group["session"] not in sessions and not (replay.requests & ids), "restarted or replayed group")
            sessions.add(group["session"])
            ids.update(replay.requests)
            spans.append((group["start_ns"], group["end_ns"]))
            context.add(configuration(spec, client))
            hosts.add((spec["lab"]["host"], client["hostname"]))
            for record in records:
                jobs.append(record["id"])
                buses.add(tuple(record["buses"]))
                label = "control" if kind == "control" else "fault" if record["phase"] == "fault" else "normal"
                totals[label + "_rounds"] += 1
                totals["requests"] += record["requests"]
                totals["warmups"] += record["warmups"]
                measurements.append(dict(campaign=base.name, **record))
            for stage, view in replay.snapshots:
                identity = dict(campaign=base.name, group=key, stage=stage, utc_ns=view["utc_ns"])
                boundaries.append({**identity, **resources.flatten(view)})
                for proc in view["processes"].values():
                    processes.append({**identity, **proc})
            if kind == "control":
                controls.setdefault(mode, []).append((group, points))
            else:
                check(key not in groups, "duplicate treatment")
                groups[key] = (group, points)
                totals["effective"] += group["effective"]
                totals["trials" if kind == "try" else "publishes"] += group["effective"]
                totals["faults"] += 1
                totals["official_rollbacks"] += int(kind == "publish")
                for row in replay.actions:
                    updates.append(dict(campaign=base.name, group=key, **row))
                for i, view in enumerate(replay.views):
                    curves.append(
                        dict(campaign=base.name, group=key, n=i, utc_ns=view["utc_ns"], **resources.flatten(view))
                    )
        queue = base / "queue"
        check(
            jobs == list(range(closed["rounds"]))
            and len(list(queue.glob("ais[0-9]*"))) == len(jobs) == load(queue / "finished.json")["count"]
            and load(queue / f"start-{len(jobs):04d}.json") == {"stop": True}
            and not (queue / "error.json").exists(),
            "extra or missing AISBench jobs",
        )
        manifest.append(
            dict(
                campaign=base.name,
                package=spec["lab"]["package"],
                groups=spec["groups"],
                start_ns=spec["start_ns"],
                finish_ns=closed["time_ns"],
                jobs=len(jobs),
                sources=hash_json(spec["lab"]["sources"]),
            )
        )
    check(
        len(context) == len(buses) == 1 and all(a[1] < b[0] for a, b in zip(sorted(spans), sorted(spans)[1:])),
        "changed runtime, hardware or overlapping experiments",
    )
    machine_info = machine(hardware, spans, hosts) if hardware else None
    summaries, drifts = {}, {}
    for name, (group, points) in groups.items():
        mode = group["mode"]
        summaries[name] = group
        if pilot:
            group["status"] = "DIAGNOSTIC"
            continue
        matched = [p for _, p in controls.get(mode, ())]
        comparisons, drift = audit_perf.combine(points, matched)
        drifts[mode] = drift
        group["comparisons"] = comparisons
        group["performance"] = status(row["status"] for pair in comparisons.values() for row in pair.values())
        group["status"] = status(
            [
                group["tests"],
                group["growth"]["status"],
                group["performance"],
                "FAIL" if group["lifecycle_limits"] else "PASS",
            ]
        )
    complete = (
        not pilot
        and set(groups) == {m + "-" + a for m in CFG["modes"] for a in CFG["actions"]}
        and set(controls) == set(CFG["modes"])
        and totals["effective"] == 4 * CFG["iterations"]
    )
    verified = complete and machine_info is not None and verify_source
    uncertain_controls = [g["session"] for rows in controls.values() for g, _ in rows if g["lifecycle_limits"]]
    outcome = status(
        [r["status"] for r in summaries.values()] + ([] if verified and not uncertain_controls else ["INCONCLUSIVE"])
    )
    result = dict(
        policy=POLICY,
        coverage=complete,
        totals=totals,
        hardware=machine_info,
        buses=list(next(iter(buses))),
        verified_sources=verify_source,
        abnormal_controls=uncertain_controls,
        runtime=next(iter(context)),
        campaigns=manifest,
        groups=summaries,
        drifts=drifts,
        controls={m: [g for g, p in values] for m, values in controls.items()},
        status="DIAGNOSTIC" if pilot else outcome,
    )
    return result, measurements, curves, updates, boundaries, processes


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify-source", action="store_true")
    p.add_argument(
        "--hardware",
        nargs=2,
        type=Path,
        metavar=("PRE", "POST"),
        help="Host snapshots of selected Docker fields before and after all measurements",
    )
    args = p.parse_args()
    report, measures, curves, steps, boundaries, processes = run(
        args.inputs, pilot=args.pilot, verify_source=args.verify_source, hardware=args.hardware
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("rounds", measures),
        ("curves", curves),
        ("updates", steps),
        ("boundaries", boundaries),
        ("processes", processes),
    ):
        write_table(args.output / (name + ".csv"), rows)
    save(args.output / "summary.json", report)
    print(report["status"], "coverage", report["coverage"], report["totals"])
    for key, row in report["groups"].items():
        print(key, row["status"], row["growth"]["status"], row.get("performance"))
    if not args.pilot and report["status"] != "PASS":
        raise SystemExit(2 if report["status"] == "INCONCLUSIVE" else 1)


if __name__ == "__main__":
    main()

"""Read Linux process accounting without pausing a long live_cycle trial.

Run in the server's PID namespace, with an independently supplied API PID.
Only Worker PIDs whose parent chain leads to that API process are sampled.
A short-lived restart or a recycled PID invalidates the entire series.
"""

import argparse
import json
import math
import os
from pathlib import Path
import time


def identity(pid):
    # The comm field may include whitespace and parentheses.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] in {"X", "Z"}:
        raise ValueError("observed a terminated process")
    return int(fields[1]), int(fields[19])  # PPID, start time in ticks


def roles(api, workers):
    if type(api) is not int or api <= 0 or not workers:
        raise ValueError("missing API or Worker")
    result = {"api": api}
    core = None
    for rank, w in enumerate(workers):
        pid = w["resources"]["pid"]
        if type(pid) is not int or pid <= 0 or w["rank"] != rank or pid in result.values():
            raise ValueError("ambiguous Worker")
        parent, _ = identity(pid)
        if parent == api and len(workers) == 1:
            result["engine_worker"] = pid
            continue
        if parent <= 0 or parent == api or identity(parent)[0] != api:
            raise ValueError("unexpected process tree or PID namespace")
        if core is None:
            core = parent
        if core != parent:
            raise ValueError("Workers do not share one EngineCore")
        result[f"worker_{rank}"] = pid
    if core is not None:
        if core in result.values():
            raise ValueError("ambiguous EngineCore")
        result["engine"] = core
    return result


def counters(pid, start):
    def guard():
        if identity(pid) != start:
            raise ValueError("process owner changed")
    guard()
    d = Path("/proc") / str(pid)
    data = {}
    for line in (d / "smaps_rollup").read_text().splitlines():
        k, _, val = line.partition(":")
        if k in ("Rss", "Pss", "Anonymous", "Private_Dirty", "AnonHugePages"):
            if not val.endswith(" kB"):
                raise ValueError("unexpected smaps unit")
            data[k.lower() + "_kib"] = int(val.split()[0])
    if "rss_kib" not in data or "anonymous_kib" not in data:
        raise ValueError("missing RSS metrics")
    data["fds"] = len(os.listdir(d / "fd"))
    data["threads"] = len(os.listdir(d / "task"))
    with (d / "maps").open("rb") as stream:
        data["vmas"] = sum(1 for _ in stream)
    guard()
    return data


def report(rows):
    if len(rows) < 2:
        raise ValueError("need two or more samples")
    result = {}
    for role, entry in rows[0]["roles"].items():
        result[role] = {}
        for key in entry:
            values = [r["roles"][role][key] for r in rows]
            result[role][key] = {"first": values[0], "last": values[-1],
                                 "min": min(values), "max": max(values),
                                 "growth": values[-1] - values[0]}
    return {"samples": len(rows), "span_s": rows[-1]["elapsed_s"], "roles": result}


def monitor(run, api, output, interval, timeout):
    if not all(math.isfinite(x) and 1 <= x <= 86400 for x in (interval, timeout)):
        raise ValueError("interval and timeout must be 1..86400 seconds")
    initial = json.loads((run / "initial.json").read_text(encoding="utf8"))
    processes = roles(api, initial["workers"])
    starts = {k: identity(pid) for k, pid in processes.items()}
    rows = []
    begin = time.monotonic()
    with output.open("x", encoding="utf8") as log:
        while True:
            final = run / "final.json"
            ended = final.exists() and final.stat().st_size > 0
            sample = {k: counters(pid, starts[k]) for k, pid in processes.items()}
            row = {"elapsed_s": round(time.monotonic() - begin, 3), "timestamp_ns": time.time_ns(),
                   "cycle_log_bytes": (run / "cycles.jsonl").stat().st_size, "roles": sample}
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if ended:
                state = json.loads(final.read_text(encoding="utf8"))
                if (initial["instance"] != state["instance"] or state["rollback_target"] is not None
                        or roles(api, state["workers"]) != processes):
                    raise ValueError("trial ownership changed or candidate still active")
                return report(rows)
            if time.monotonic() - begin >= timeout:
                raise TimeoutError("no complete trial before deadline")
            time.sleep(min(interval, timeout - row["elapsed_s"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--api-pid", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--interval", type=float, default=60)
    p.add_argument("--timeout", type=float, default=14400)
    a = p.parse_args()
    print(json.dumps(monitor(a.run, a.api_pid, a.output, a.interval, a.timeout)))


if __name__ == "__main__":
    main()

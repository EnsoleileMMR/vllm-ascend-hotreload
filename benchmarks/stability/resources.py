"""Resource curves, peaks and a prespecified screen for late drift.

The trace is finite. A quiet second half within budget is evidence limited to
the measured depth. Positive trends require investigation, even below a cap.
"""

from statistics import median

from .policy import CFG, LIMITS, check

MIB = 1024**2


def flatten(view):
    line = {}
    for kind in ("rss", "pss"):
        line[kind] = sum(p[kind] for p in view["processes"].values()) / MIB
    line["fds"] = sum(p["fds"] for p in view["processes"].values())
    for name in ("cache", "receipts", "approved"):
        line[name] = view[name]["bytes"] / MIB
        line[name + "_files"] = view[name]["files"]
    window = view["state"]["reply_window"]
    line["receipt_entries"] = window["entries"]
    line["packed"] = window["packed"]
    line["packed_mib"] = window["packed_bytes"] / MIB
    line["history"] = view["state"]["protected"]
    line["generation"] = view["state"]["workers"][0]["generation"]
    for i, device in enumerate(view["devices"]):
        prefix = "r" + str(i) + "_"
        for kind in ("allocated", "reserved", "peak", "peak_reserved", "device_bytes", "total_bytes"):
            line[prefix + kind] = device[kind] / MIB
        obj = view["state"]["workers"][i]
        info = obj["history"]
        for key in ("live", "retired", "wrappers", "code_bytes", "source_bytes", "extra_sources", "extra_linecache"):
            line[prefix + key] = info[key]
        line[prefix + "resident"] = device["resident_sources"]
        line[prefix + "stale"] = len(info["reachable"])
        line[prefix + "problems"] = len(obj["problems"])
        line[prefix + "probes"] = sum(obj["attachments"].values())
        line[prefix + "graphs"] = device["programs"]
        line[prefix + "destroyed"] = device["graph"]["destroyed_full_graphs"]
        line[prefix + "unreleased"] = device["programs"] * line["generation"] - device["graph"]["destroyed_full_graphs"]
        proc = view["processes"][str(obj["pid"])]
        line[prefix + "rss"] = proc["rss"] / MIB
        line[prefix + "pss"] = proc["pss"] / MIB
    return line


def drift(values, budget):
    """Compare five ten-operation medians and record the actual late slope."""
    if len(values) < 50:
        return None
    tail = values[-50:]
    blocks = [median(tail[n : n + 10]) for n in range(0, 50, 10)]
    slopes = [(b - a) / (j - i) for i, a in enumerate(tail) for j, b in enumerate(tail) if i < j]
    late = blocks[-1] - blocks[0]
    rising = sum(b > a for a, b in zip(blocks, blocks[1:]))
    rate = median(slopes)
    return dict(
        blocks=blocks,
        delta=late,
        rate=rate,
        limit=budget,
        flagged=late > budget or (rising == 4 and rate > 0 and late > budget / 8),
    )


def evaluate(views):
    check(bool(views), "missing resource snapshots")
    samples = [flatten(view) for view in views]
    start, end = samples[0], samples[-1]
    problems = set()
    peaks = {}
    trends = {}
    for key, base in start.items():
        values = [s[key] for s in samples]
        peaks[key] = dict(
            start=base, last=end[key], peak=max(values), delta=end[key] - base, peak_delta=max(values) - base
        )
        if key.startswith(("r0_", "r1_")):
            metric = key[3:]
            if metric in ("unreleased", "wrappers", "stale", "problems", "probes", "extra_sources", "extra_linecache"):
                if any(values):
                    problems.add(key)
            if metric == "live" and max(values) > CFG["executable_versions"]:
                problems.add(key)
            if metric == "peak" and max(values) - base > LIMITS["peak_worker_allocated_delta_mib"]:
                problems.add(key)
            if metric in LIMITS["per_device_delta_mib"] and max(values) - base > LIMITS["per_device_delta_mib"][metric]:
                problems.add(key)
        else:
            metric = key
            if key == "cache" and max(values) - base > LIMITS["cache_delta_mib"]:
                problems.add(key)
            if key in LIMITS["total_delta_mib"] and max(values) - base > LIMITS["total_delta_mib"][key]:
                problems.add(key)
            if key == "history" and max(values) > CFG["history"]:
                problems.add(key)
        if metric in LIMITS["late_growth_mib"]:
            trends[key] = drift(values, LIMITS["late_growth_mib"][metric])
    processes = {}
    for seq, view in enumerate(views):
        for pid, row in view["processes"].items():
            name = pid + "@" + str(row["born"])
            node = processes.setdefault(name, dict(name=row["role"], first=seq, last=seq, rss=[], pss=[], fds=[]))
            node["last"] = seq
            for key, budget in LIMITS["per_process_delta_mib"].items():
                items = node[key]
                items.append(row[key] / MIB)
                if items[-1] - items[0] > budget:
                    problems.add(name + "." + key)
            node["fds"].append(row["fds"])
            if row["fds"] - node["fds"][0] > LIMITS["fd_delta"]:
                problems.add(name + ".fds")
    for proc, row in processes.items():
        for key in ("rss", "pss", "fds"):
            series = row[key]
            if key != "fds" and len(series) == len(samples):
                trends[proc + "." + key] = drift(series, LIMITS["late_growth_mib"][key])
            row[key] = dict(start=series[0], last=series[-1], peak=max(series), delta=series[-1] - series[0])
    flagged = [name for name, record in trends.items() if record and record["flagged"]]
    enough = len(views) >= CFG["iterations"] + 1
    return dict(
        status="FAIL" if problems else "INCONCLUSIVE" if flagged or not enough else "PASS",
        samples=len(views),
        limits=sorted(problems),
        rising=flagged,
        summary=peaks,
        late=trends,
        pids=processes,
    )

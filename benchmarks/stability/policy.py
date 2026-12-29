"""One immutable experiment configuration, used in live and offline audit processes."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics as stats
import time


CONFIG = Path(__file__).resolve().parents[1] / "acceptance" / "stability.json"
POLICY = "4a68ff7b3969952f4c90e37271753f7ab6583b3cb73412a2f65e31bdd32c3766"
RUNS = Path("/verify/runs")
PORT = 18205


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hash_json(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def save(path, content):
    check(not path.exists(), "refusing to replace " + str(path))
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("x", encoding="utf8") as handle:
        json.dump(content, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.rename(path)


def append(path, content):
    with path.open("a", encoding="utf8") as handle:
        handle.write(json.dumps(content, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def label_dir(label):
    check(re.fullmatch("[A-Za-z][A-Za-z0-9]{1,17}", label), "invalid experiment name")
    return RUNS / label


def read_config():
    raw = CONFIG.read_bytes().replace(b"\r\n", b"\n")
    check(sha(raw) == POLICY, "changed stability configuration")
    return json.loads(raw)


CFG = read_config()
AIS = CFG["aisbench"]
LIMITS = CFG["thresholds"]
BANDS = LIMITS["regression_percent"]


def prompt(scene):
    n = AIS["scenes"][scene][0]
    return (AIS["prompt_tokens"] * n)[:n]


def p95(values):
    """Same linear percentile convention as the AISBench calculator."""
    values = sorted(values)
    point = (len(values) - 1) * 0.95
    return values[int(point)] + (point % 1) * (values[math.ceil(point)] - values[int(point)])


def details(row):
    ts = row["times"]
    count = row["output"]
    duration = ts[-1] - ts[0]
    latency = ts[row["first_point"]] - ts[0]
    check(duration >= latency > 0 and count >= 2, "invalid streaming timestamps")
    return dict(
        id=row["id"],
        success=row["success"],
        start_time=ts[0],
        end_time=ts[-1],
        input_tokens=row["input"],
        output_tokens=count,
        latency=duration,
        ttft=latency,
        tpot=(duration - latency) / (count - 1),
        itl=[b - a for a, b in zip(ts[1:], ts[2:])],
        generate_tokens_speed=count / duration,
    )


def measure(rows, scene):
    inputs, outputs, concurrency, count = AIS["scenes"][scene]
    total = count + AIS["warmups"]
    check(
        len(rows) == total and sorted(r["id"] for r in rows) == list(range(-AIS["warmups"], count)), "incomplete round"
    )
    seen = []
    raw = []
    bad = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if (
            not row["success"]
            or row["input"] != inputs
            or row["output"] != outputs
            or not (0 < row["first_point"] < len(row["times"]))
            or any(a > b for a, b in zip(row["times"], row["times"][1:]))
            or len(row["ids"]) != outputs
            or any(type(n) is not int or n < 0 for n in row["ids"])
        ):
            bad.append(row["id"])
        elif row["id"] >= 0:
            raw.append(details(row))
        seen.append(row["ids"])
    if bad:
        return {"valid": False, "failed": bad, "requests": count, "token_hash": hash_json(seen)}, []
    duration = max(r["end_time"] for r in raw) - min(r["start_time"] for r in raw)
    # At equal timestamps, an ending request ceases to be in flight first.
    windows = sorted([(r["start_time"], 1) for r in raw] + [(r["end_time"], -1) for r in raw])
    active = peak = 0
    for _, change in windows:
        active += change
        peak = max(peak, active)
    check(peak == concurrency and not active, "wrong concurrency")
    ttft, tpot, latency = ([r[k] * 1000 for r in raw] for k in ("ttft", "tpot", "latency"))
    stats_out = dict(
        valid=True,
        failed=[],
        requests=count,
        warmups=AIS["warmups"],
        concurrency=peak,
        duration_s=duration,
        qps=count / duration,
        token_s=count * outputs / duration,
        ttft_ms=stats.mean(ttft),
        tpot_ms=stats.mean(tpot),
        p95_ms=p95(latency),
        ttft_p95_ms=p95(ttft),
        tpot_p95_ms=p95(tpot),
        e2e_ms=stats.mean(latency),
        token_hash=hash_json(seen),
        prompt_hash=hash_json(prompt(scene)),
    )
    return stats_out, raw


def distribution(samples, key):
    values = [r[key] for r in samples]
    center = stats.median(values)
    check(all(math.isfinite(v) and v > 0 for v in values), "invalid metric " + key)
    mad = 100 * stats.median(abs(v - center) for v in values) / center
    spread = 100 * (max(values) - min(values)) / center if len(values) == 2 else mad * 1.4826
    return center, spread


def diff(before, after):
    result = {}
    for key, limit in BANDS.items():
        base, left = distribution(before, key)
        current, right = distribution(after, key)
        sign = -1 if key in ("qps", "token_s") else 1
        delta = sign * 100 * (current / base - 1)
        unstable = max(left, right) >= LIMITS["repeat_spread_fraction"] * limit
        close = abs(delta - limit) <= limit * LIMITS["repeat_near_fraction"]
        # A screening band for noisy measurements, not a confidence interval.
        blur = math.hypot(left / math.sqrt(len(before)), right / math.sqrt(len(after)))
        result[key] = dict(
            before=base,
            after=current,
            regression=delta,
            limit=limit,
            before_spread=left,
            after_spread=right,
            spread_band=blur,
            near=close,
            noise=unstable,
            over=delta > limit,
        )
    return result


def target_rounds(points, reference=(), *, control=False):
    """Request extensions without discarding any completed measurements."""
    n = len(points)
    if n < AIS["rounds"]:
        return AIS["rounds"]
    if not all(r["valid"] for r in [*points, *reference]):
        return n
    need = max(AIS["rounds"], math.ceil(AIS["p95_min_samples"] / points[0]["requests"]))
    noisy = any(distribution(points, k)[1] >= v * LIMITS["repeat_spread_fraction"] for k, v in BANDS.items())
    edge = False
    if reference:
        rows = diff(reference, points)
        edge = any(
            x["near"] or x["over"] or abs(x["regression"] - x["limit"]) <= x["spread_band"] for x in rows.values()
        )
    if noisy or edge:
        need = max(need, AIS["repeat_moderate"] if n < AIS["repeat_moderate"] else AIS["repeat_limit"])
    return min(need, AIS["control_repeat_limit"] if control else AIS["repeat_limit"])


def verdict(before, after, drift=None):
    if not before or not after:
        return dict(status="INCONCLUSIVE", reason="missing endpoint")
    samples = [*before, *after]
    if not all(x["valid"] for x in samples):
        return dict(status="FAIL", reason="request failed")
    if len({x["token_hash"] for x in samples}) != 1:
        return dict(status="FAIL", reason="token mismatch")
    metrics = diff(before, after)
    sufficient = min(sum(x["requests"] for x in s) for s in (before, after)) >= AIS["p95_min_samples"]
    matched = True if drift is None else bool(drift.get("comparable"))
    for key, r in metrics.items():
        stable = (
            sufficient
            and matched
            and min(len(before), len(after)) >= AIS["rounds"]
            and abs(r["regression"] - r["limit"]) > r["spread_band"]
            and (not r["noise"] or r["spread_band"] < r["limit"] * 0.5)
        )
        r["status"] = ("FAIL" if r["over"] else "PASS") if stable else "INCONCLUSIVE"
    if drift is None:
        # An unchanged control moving in either direction signals environmental drift.
        matched = sufficient and all(
            abs(r["regression"]) <= r["limit"] and r["status"] == "PASS" for r in metrics.values()
        )
    statuses = {v["status"] for v in metrics.values()}
    result = "FAIL" if "FAIL" in statuses else "PASS" if statuses == {"PASS"} and matched else "INCONCLUSIVE"
    return dict(status=result, metrics=metrics, comparable=matched, repeats=[len(before), len(after)])


def wait(path, seconds, abort=None):
    end = time.monotonic() + seconds
    while not path.is_file():
        if abort is not None and abort.exists():
            raise RuntimeError("peer stopped while waiting for " + str(path))
        if time.monotonic() >= end:
            raise TimeoutError("timeout waiting for " + str(path))
        time.sleep(0.25)
    return load(path)

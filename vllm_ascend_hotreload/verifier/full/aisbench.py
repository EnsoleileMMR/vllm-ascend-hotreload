"""AISBench performance adapter. All imports and subprocesses are confined to FULL."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


@dataclass(frozen=True)
class Tool:
    argv: tuple[str, ...]
    version: str
    origin: str


def discover(explicit=None, *, check=True):
    configured = explicit or os.environ.get("AIS_BENCH_BIN")
    candidates = []
    if configured:
        path = Path(configured).expanduser()
        if path.is_dir():
            candidates.extend(((str(path / name),) for name in ("ais_bench", "bin/ais_bench", ".venv/bin/ais_bench")))
        else:
            candidates.append((shutil.which(str(path)) or str(path),))
    else:
        native = shutil.which("ais_bench")
        if native:
            candidates.append((native,))
        for item in metadata.entry_points(group="console_scripts"):
            if item.name == "ais_bench" and item.value == "ais_bench.benchmark.cli.main:main":
                candidates.append((sys.executable, "-c", "from ais_bench.benchmark.cli.main import main; main()"))
        for root in (Path("/benchmark"), Path("/opt/benchmark"), Path("/usr/local"), Path(sys.prefix)):
            for name in ("bin/ais_bench", ".venv/bin/ais_bench"):
                candidates.append((str(root/name),))
    try:
        version = metadata.version("ais_bench_benchmark")
    except metadata.PackageNotFoundError:
        version = "unresolved"
    errors = []
    for command in dict.fromkeys(candidates):
        if not Path(command[0]).is_file() or not os.access(command[0], os.X_OK):
            continue
        if check:
            try:
                result = subprocess.run([*command, "--help"], capture_output=True, text=True, timeout=120)
                help_text = result.stdout + result.stderr
                needed = ("--models", "--mode", "--num-prompts", "--num-warmups", "--custom-dataset-path")
                if result.returncode != 0 or not all(x in help_text for x in needed):
                    errors.append("unsupported options: "+command[0])
                    continue
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
                continue
        return Tool(command, version, "configured" if configured else "detected")
    raise ValueError("AISBench is unavailable or incompatible. Set AIS_BENCH_BIN. " + " ".join(errors))


def _number(raw, units):
    match = re.fullmatch(r"\s*([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([^\s]+)\s*", str(raw))
    if match is None or match[2] not in units:
        raise ValueError("unexpected AISBench value or unit: "+str(raw)[:60])
    value = float(match[1])*units[match[2]]
    if not math.isfinite(value) or value <= 0:
        raise ValueError("nonpositive or nonfinite measurement")
    return value


_MS = {"ms": 1., "s": 1000., "us": .001, "µs": .001, "μs": .001}


def parse(folder, *, count, output_length, concurrency):
    """Require exactly one dataset, accounted requests, actual samples and explicit units."""
    folder = Path(folder)
    reports = list(folder.glob("**/performances/*/requests.json"))
    if len(reports) != 1:
        raise ValueError("expected exactly one AISBench requests.json")
    path = reports[0]
    raw = json.loads(path.read_text(encoding="utf-8"))
    def total(key):
        return raw[key]["total"]
    n, success, failed = (total(s+" Requests") for s in ("Total", "Success", "Failed"))
    if (any(type(t) is not int or t < 0 for t in (n, success, failed)) or n != count or n <= 0
            or n != success + failed or not success or total("Max Concurrency") != concurrency):
        raise ValueError("request count, warmup or offered load mismatch")
    details = [json.loads(row) for row in path.with_name("requests_details.jsonl").read_text().splitlines() if row]
    if (len(details) != n or sum(d["success"] is True for d in details) != success
            or len({d["id"] for d in details}) != n
            or any(d["output_tokens"] != output_length or not d["input_tokens"] for d in details if d["success"])
            or total("Total Generated Tokens") != success * output_length):
        raise ValueError("unaccounted requests, missing payloads or output length mismatch")
    duration = _number(total("Benchmark Duration"), _MS)
    qps = _number(total("Request Throughput"), {"req/s":1., "requests/s":1.})
    throughput = _number(total("Output Token Throughput"), {"token/s":1., "tokens/s":1.})
    if (not math.isclose(qps, success*1000/duration, rel_tol=.002, abs_tol=.00011)
            or not math.isclose(throughput, success*output_length*1000/duration, rel_tol=.002, abs_tol=.00011)):
        raise ValueError("AISBench throughput denominator mismatch")
    values = dict(requests=n, failed=failed, success=success, failure_rate=failed/n, concurrency=concurrency,
                  qps=qps, token_s=throughput, duration_ms=duration, input_tokens=total("Total Input Tokens"),
                  output_tokens=total("Total Generated Tokens"))
    seen = set()
    mapping = {"TTFT":"ttft","TPOT":"tpot","E2EL":"latency"}
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            label = record["Performance Parameters"]
            if label not in mapping or record["Stage"] != "total":
                continue
            if label in seen or int(record["N"]) != success:
                raise ValueError("missing or duplicate latency samples")
            seen.add(label)
            values[mapping[label]+"_ms"] = _number(record["Average"], _MS)
            values[mapping[label]+"_p99_ms"] = _number(record["P99"], _MS)
    if seen != mapping.keys():
        raise ValueError("streaming latency metrics incomplete")
    return values



def run(folder, *, dataset, model, tokenizer, host, port, count, concurrency, output_length,
        warmups=4, seed=17, executable=None, timeout=3600):
    """Invoke the stream adapter with explicit, reproducible limits and no shell."""
    path = Path(folder)
    dataset = Path(dataset).resolve(strict=True)
    if not (count > 0 and 0 < concurrency <= count and output_length > 1 and warmups > 0):
        raise ValueError("invalid AISBench workload")
    lines = [row for row in dataset.read_text(encoding="utf-8").splitlines() if row.strip()]
    if len(lines) != count or dataset.name != "requests.jsonl":
        raise ValueError("expected a frozen requests.jsonl with one row per measured request")
    tool = discover(executable)
    if tool.version == "unresolved":
        raise ValueError("unable to identify the AISBench package version")
    path.mkdir(parents=True, exist_ok=False)
    config = {"temperature": 0, "ignore_eos": True, "seed": seed}
    cmd = [*tool.argv, "--models", "vllm_api_general_stream", "--mode", "perf", "--path", str(tokenizer),
           "--model-name", model, "--host-ip", host, "--host-port", str(port),
           "--batch-size", str(concurrency), "--max-out-len", str(output_length), "--request-rate", "0",
           "--retry", "1", "--num-warmups", str(warmups), "--num-prompts", str(count),
           "--generation-kwargs", json.dumps(config), "--custom-dataset-path", str(dataset),
           "--custom-dataset-data-type", "qa", "--custom-dataset-infer-method", "gen",
           "-w", str(path.resolve()/"result")]
    import hashlib
    meta = {"version": tool.version, "command": cmd, "dataset": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "warmups": warmups}
    (path/"invocation.json").write_text(json.dumps(meta, indent=2))
    with (path/"stdout.log").open("wb") as output:
        subprocess.run(cmd, cwd=path, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    metrics = parse(path/"result", count=count, output_length=output_length, concurrency=concurrency)
    (path/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics

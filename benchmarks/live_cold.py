"""Measure an independent server with ColdExtension, then verify its evidence after shutdown."""

import argparse
import json
import os
from pathlib import Path

from . import live_load, live_metrics, teacher_check


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)


def _require(test, message):
    if not test:
        raise ValueError(message)


def measure(run, cold, url, secret=None):
    a = _read(run / "a.json")
    config = a["config"]
    _require(config["repeats"] == config["concurrency"] == 1, "use serial cold inputs")
    result = live_load.run(url, config["model"], seed=config["seed"], top_k=config["top_k"],
                           max_tokens=config["max_tokens"], batch_size=config["batch_size"],
                           lengths=[b["lengths"][0] for b in config["batches"]], stream=config["stream"],
                           timeout=600, api_key=secret)
    _write(cold / "b.json", result)
    _require(result["ok"] and result["config"] == config, "cold profile does not match")
    check = teacher_check.run(url, a, baseline=_read(run / "forced_a.json"), api_key=secret, timeout=600)
    _write(cold / "forced.json", check)
    _require(check["ok"], "cold teacher verification failed")


def _ranks(cold, spec, hot):
    ranks = []
    workers = hot["workers"]
    _require(workers and len(list(cold.glob("cold-rank-*.json"))) == 2*len(workers),
             "missing or unexpected cold participant records")
    for rank, w in enumerate(workers):
        start = _read(cold / f"cold-rank-{rank}.json")
        end = _read(cold / f"cold-rank-{rank}.final.json")
        _require(w["rank"] == start["rank"] == rank and start["spec"] == spec
                 and start["digest"] == w["active"]["digest"], "different cold and hot participants")
        _require(end["current"] and end["installed"] and not end.get("errors")
                 and end["calls"] > start["initial"]["calls"], "cold implementation was not executed")
        hits = end.get("capture_calls")
        if hot["plan"]["recapture"] and hits is not None:
            _require(hits >= len(w["graph"]["shapes"]), "cold recording evidence incomplete")
        ranks.append(dict(rank=rank, calls=end["calls"], recording_calls=hits))
    _require(len({w["active"]["digest"] for w in workers}) == 1, "hot ranks disagree")
    return ranks


def check(run, cold, index):
    specs = _read(run / "specs.json")
    _require(0 <= index < len(specs), "use an index with raw response files")
    spec = specs[index]
    _require(spec["kind"] != "scheduler" and not spec["site"].startswith("api."),
             "use independent engine startup for this owner")
    with (run / "cycles.jsonl").open(encoding="utf-8") as f:
        for _ in range(index*3):
            next(f)
        a, b, c = [json.loads(next(f)) for _ in range(3)]
    hot = a["receipt"]
    _require(a["event"] == "apply" and hot["code"] == "COMMITTED" and b["event"] == "rollback"
             and b["receipt"]["code"] == "ROLLED_BACK" and b["receipt"]["target_request_id"] == hot["request_id"]
             and c["event"] == "cycle" and c["index"] == index and c["spec"] == spec
             and all(hot["plan"][k] == v for k, v in spec.items()), "invalid hot transaction")
    ranks = _ranks(cold, spec, hot)
    reference = _read(run / "a.json")
    delta = live_metrics.compare_cycle(reference, _read(run / "repeat.json"), _read(cold / "b.json"),
                                       _read(run / f"hot-{index}.json"), _read(run / f"restored-{index}.json"))
    _require(delta["ok"], "cold, hot or restoration output drift")
    profile, _, targets = teacher_check._workload(reference, None, None)
    scores = [teacher_check._baseline(_read(path), profile, targets) for path in (
        run / "forced_a.json", run / f"forced_b-{index}.json", cold / "forced.json")]
    _require(scores[0] == scores[1] == scores[2], "fixed-prefix logprob drift")
    return {"ok": True, "candidate": spec, "ranks": ranks, "teacher_tokens": len(targets),
            "apply_s": hot["elapsed_s"], "rollback_s": b["receipt"]["elapsed_s"],
            "tokens": delta["checks"]["cold_vs_hot"]["tokens"], "checks": list(delta["checks"])}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "check"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--cold", required=True, type=Path)
    p.add_argument("--url")
    p.add_argument("--api-key-env")
    p.add_argument("--index", type=int)
    args = p.parse_args(argv)
    if args.action == "measure":
        if not args.url:
            p.error("provide the independent server URL")
        measure(args.run, args.cold, args.url, os.environ[args.api_key_env] if args.api_key_env else None)
    else:
        if args.index is None:
            p.error("provide the index of the candidate in specs.json")
        print(json.dumps(check(args.run, args.cold, args.index), allow_nan=False))


if __name__ == "__main__":
    main()

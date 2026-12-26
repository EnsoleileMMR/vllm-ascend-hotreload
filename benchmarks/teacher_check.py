"""Score a fixed continuation one reference prefix at a time through /v1/completions.

Use a live_load report as the source of greedy IDs, then score both engines with
the same prefix workload. Each step starts a fresh request. Comparing these scores
to the original autoregressive decode is diagnostic only, because shapes may differ.

    python -m benchmarks.teacher_check --base-url http://127.0.0.1:8000 --reference a.json --output fixed_a.json
    python -m benchmarks.teacher_check --base-url http://127.0.0.1:8000 --reference a.json \
        --baseline fixed_a.json --output fixed_b.json
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

from . import live_load
from .live_metrics import _validated


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _inputs(config, prompts):
    sizes = [b["lengths"][0] for b in config["batches"]]
    batches = live_load._batches(sizes, config["batch_size"], config["seed"], prompts)
    descriptions = [{"lengths": list(map(len, batch)), "sha256": _digest(batch)} for batch in batches]
    if descriptions != config["batches"]:
        raise ValueError("input digest mismatch: pass the original custom token ID file with --prompts")
    return batches


def _workload(reference, prompts, top_k):
    _validated(reference)
    config = reference["config"]
    batches = _inputs(config, prompts)
    prefixes, targets = [], []
    for record in reference["records"]:
        prompt_batch = batches[record["id"] % len(batches)]
        for position in range(config["max_tokens"]):
            for prompt, choice in zip(prompt_batch, record["choices"]):
                # Only the fixed reference history is appended, regardless of new predictions.
                prefixes.append(prompt + choice["tokens"][:position])
                targets.append(dict(request=record["id"], choice=choice["index"], position=position,
                                    token_id=choice["tokens"][position], decoded=choice["logprobs"][position]))
    profile = dict(model=config["model"], seed=config["seed"], batch_size=config["batch_size"],
                   top_k=top_k if top_k is not None else config["top_k"],
                   reference_sha256=_digest([config["batches"], targets]))
    return profile, prefixes, targets


def _observed(value):
    # vLLM converts negative infinity to -9999 in completion logprobs.
    return type(value) in (float, int) and math.isfinite(value) and -9999 < value <= 0


def _baseline(baseline, profile, targets):
    if baseline.get("ok") is not True or baseline.get("profile") != profile:
        raise ValueError("failed or incompatible teacher baseline")
    rows = baseline["records"]
    if len(rows) != len(targets):
        raise ValueError("incomplete teacher baseline")
    for row, target in zip(rows, targets):
        if (not _observed(row.get("logprob")) or row.get("error")
                or any(row.get(k) != v for k, v in target.items())):
            raise ValueError("missing or misaligned teacher score")
    return [row["logprob"] for row in rows]


def _delta(rows, reference, atol):
    pairs = [(r["logprob"], p) for r, p in zip(rows, reference) if _observed(r.get("logprob")) and _observed(p)]
    if not pairs:
        return {"n": 0}
    log_errors = [abs(new - old) for new, old in pairs]
    prob_errors = [abs(math.exp(new) - math.exp(old)) for new, old in pairs]
    n = len(pairs)
    return {
        "n": n, "max_abs_logprob": max(log_errors), "mean_abs_logprob": math.fsum(log_errors) / n,
        "max_abs_probability": max(prob_errors), "mean_abs_probability": math.fsum(prob_errors) / n,
        "outside_logprob_atol": sum(x > atol for x in log_errors),
    }


def run(base_url, reference, *, baseline=None, prompts=None, top_k=None, atol=0.0,
        timeout=120, api_key=None, transport=None):
    """Capture or compare the score of the reference ID at each position, without renormalizing top-k."""
    if type(atol) not in (int, float) or not math.isfinite(atol) or atol < 0:
        raise ValueError("expected a finite nonnegative tolerance")
    profile, prefixes, targets = _workload(reference, prompts, top_k)
    previous = None if baseline is None else _baseline(baseline, profile, targets)
    result = live_load.run(
        base_url, profile["model"], prompts=prefixes, batch_size=profile["batch_size"],
        seed=profile["seed"], top_k=profile["top_k"], max_tokens=1,
        timeout=timeout, api_key=api_key, transport=transport,
    )
    errors = Counter()
    rows = []
    different_greedy = 0
    for i, target in enumerate(targets):
        batch, offset = divmod(i, profile["batch_size"])
        request = result["records"][batch]
        row = dict(target)
        if not request["ok"]:
            row["error"] = request["error"]
        else:
            choice = request["choices"][offset]
            row["greedy_id"] = choice["tokens"][0]
            different_greedy += row["greedy_id"] != target["token_id"]
            score = choice["top_logprobs"][0].get(str(target["token_id"]))
            if score is None:
                row["error"] = "reference ID absent from returned top-k"
            elif not _observed(score):
                row["error"] = "unavailable reference logprob"
            else:
                row["logprob"] = score
        if "error" in row:
            errors[row["error"]] += 1
        rows.append(row)
    summary = {
        "expected_tokens": len(targets), "scored_tokens": len(rows) - sum(errors.values()),
        "error_counts": dict(errors), "greedy_id_changes": different_greedy,
        "vs_autoregressive": _delta(rows, [t["decoded"] for t in targets], atol),
    }
    ok = not errors and result["ok"]
    if previous is not None:
        delta = _delta(rows, previous, atol)
        summary["vs_baseline"] = delta
        ok = ok and delta["n"] == len(rows) and delta["outside_logprob_atol"] == 0
    return dict(ok=ok, mode="record" if previous is None else "compare", profile=profile,
                logprob_atol=atol, summary=summary, records=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--reference", type=Path, required=True, help="live_load report with the fixed sequence")
    parser.add_argument("--baseline", type=Path, help="previous teacher_check scores from the same reference")
    parser.add_argument("--prompts", type=Path, help="original token ID JSON if using custom prompts")
    parser.add_argument("--top-k", type=int, help="override the reference top-k for both teacher runs")
    parser.add_argument("--atol", type=float, default=0.0, help="absolute tolerance per reference logprob")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--api-key-env", help="environment variable with the optional vLLM API key")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    try:
        output = args.pop("output")
        if output.exists():
            parser.error("choose a new output file for each phase")
        for name in ("reference", "baseline", "prompts"):
            if args[name] is not None:
                args[name] = json.loads(args[name].read_text(encoding="utf-8"))
        env = args.pop("api_key_env")
        if env is not None:
            args["api_key"] = os.environ[env]
        result = run(**args)
        with output.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
    except (KeyError, TypeError, ValueError, AttributeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

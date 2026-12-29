"""Normalize whole-version acceptance comparisons. All gates are conjunctive."""
import math
import re
from statistics import median

from ..accuracy import compare_sequences
from ..model import FAIL, INCONCLUSIVE, PASS, Policy, digest, verdict

RATES = {"qps", "token_s"}
TIMES = {"ttft_ms", "tpot_ms", "ttft_p99_ms", "tpot_p99_ms", "latency_p99_ms"}
METRICS = RATES | TIMES
PAIRS = (("native", "plugin"), ("cold", "hot"), ("plugin", "restored"))
ROLES = ("native", "cold", "plugin", "hot", "restored")


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def fraction(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x < 1


def valid_performance(limits):
    if (set(limits["thresholds"]) != METRICS or not all(map(fraction, limits["thresholds"].values()))
            or not {"qps", "token_s", "ttft_ms", "tpot_ms"} <= set(limits.get("drift_metrics", METRICS)) <= METRICS
            or not fraction(limits["max_failure_rate"]) or not fraction(limits["max_reference_drift"])
            or any(type(limits[k]) is not int or limits[k] < minimum for k, minimum in
                   (("min_completed", 100), ("min_runs", 3), ("output_length", 2),
                    ("concurrency", 1), ("warmups", 1)))
            or limits["concurrency"] > limits["min_completed"]):
        raise ValueError("invalid performance gate, insufficient streaming samples or missing thresholds")


def _over(x, limit):
    return x > limit and not math.isclose(x, limit, abs_tol=1e-12, rel_tol=1e-12)


def performance(reference, candidate, limits):
    """A stable breach fails, missing evidence or an unstable baseline cannot pass."""
    valid_performance(limits)
    runs = reference + candidate
    if not runs:
        return {"status": INCONCLUSIVE, "reason": "MISSING_RUNS"}
    for row in runs:
        if (type(row.get("requests")) is not int or row["requests"] <= 0
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("success", "failed"))
                or row["success"] + row["failed"] != row["requests"]):
            return {"status": INCONCLUSIVE, "reason": "INVALID_DENOMINATOR"}
        if _over(row["failed"] / row["requests"], limits["max_failure_rate"]):
            return {"status": FAIL, "reason": "REQUEST_FAILURES"}
    if len(reference) != len(candidate) or len(reference) < limits["min_runs"]:
        return {"status": INCONCLUSIVE, "reason": "INSUFFICIENT_RUNS"}
    if (len({r["requests"] for r in runs}) != 1 or len({r.get("input_tokens") for r in runs}) != 1
            or any(r["success"] < limits["min_completed"] or r.get("concurrency") != limits["concurrency"]
                   or not positive(r.get("input_tokens")) or r.get("output_tokens") != r["success"]*limits["output_length"]
                   or not all(positive(r.get(k)) for k in METRICS) for r in runs)):
        return {"status": INCONCLUSIVE, "reason": "INCOMPLETE_OR_INCOMPARABLE_PERFORMANCE"}
    results = {}
    for key, threshold in sorted(limits["thresholds"].items()):
        ref, test = ([r[key] for r in group] for group in (reference, candidate))
        a, b = median(ref), median(test)
        sign = -1 if key in RATES else 1
        drift = (max(ref) - min(ref)) / a
        regression = sign * (b / a - 1)
        excess = sum(_over(sign * (value / a - 1), threshold) for value in test)
        if key in limits.get("drift_metrics", ["qps", "token_s", "ttft_ms", "tpot_ms"]) and _over(
                drift, limits["max_reference_drift"]):
            status = INCONCLUSIVE
        elif _over(regression, threshold):
            status = FAIL if excess > len(test)/2 else INCONCLUSIVE
        else:
            status = PASS
        results[key] = dict(reference=a, candidate=b, regression=regression, threshold=threshold,
                            drift=drift, excess_runs=excess, status=status)
    return {"status": verdict(r["status"] for r in results.values()), "metrics": results, "runs": len(reference)}


def score(rows, outputs):
    """Explicit, opt-in scoring on labelled prompts only. Never infer a task score from IDs."""
    answers = []
    for item, output in zip(rows, outputs):
        if "answer" not in item:
            continue
        mode = item.get("scorer", "exact")
        if mode == "integer":
            first = re.search(r"-?[0-9]+", output["text"])
            observed = first[0] if first else None
        elif mode == "exact":
            observed = output["text"].strip()
        else:
            raise ValueError("unsupported task scorer")
        answers.append(observed == str(item["answer"]))
    if not answers:
        return {"status": "NOT_CONFIGURED", "count": 0}
    return {"count": len(answers), "correct": sum(answers), "accuracy": sum(answers)/len(answers)}


def accuracy(reference, candidate, cases, policy):
    """Require all IDs, all aligned top-k scores, and deterministic repeats."""
    if isinstance(policy, dict):
        policy = Policy.parse(policy)
    expected = [digest(case) for case in cases]
    if (not cases or any([o.get("case") for o in group] != expected for group in (reference, candidate))):
        return {"status": INCONCLUSIVE, "reason": "MISSING_OR_REORDERED_CASES"}
    checks = []
    for spec, a, b in zip(cases, reference, candidate):
        if any(len(row["ids"]) != spec["max_tokens"] or row["finish"] != "length" for row in (a,b)):
            checks.append({"id": spec["id"], "status": FAIL, "reason": "INCOMPLETE_OUTPUT"})
            continue
        status = compare_sequences([(a["ids"], a["scores"])], [(b["ids"], b["scores"])], policy)
        if a["text"] != b["text"]:
            status = {"status": FAIL, "reason": "TEXT_MISMATCH", "exact_match": False}
        checks.append({"id": spec["id"], **status})
    return {"status": verdict(r["status"] for r in checks), "checks": checks, "tokens": sum(len(s["ids"]) for s in reference),
            "tasks": {"reference": score(cases, reference), "candidate": score(cases, candidate)}}

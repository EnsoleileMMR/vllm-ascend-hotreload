"""Offline checks for live_load reports. Responses only expose sampled and top-k log probabilities."""

from collections import Counter
import math
import statistics


def _distribution(samples):
    """Nearest-rank tails need at least one observation in the requested tail."""
    values = sorted(x for x in samples if x is not None)
    n = len(values)
    return {
        "n": n,
        "p50": statistics.median(values) if values else None,
        "p95": values[math.ceil(0.95 * n) - 1] if n >= 20 else None,
        "p99": values[math.ceil(0.99 * n) - 1] if n >= 100 else None,
    }


def summarize(records, elapsed_s):
    """Throughput uses wall time including failures, counting only fully validated responses."""
    completed = [r for r in records if r["ok"]]
    choices = [c for r in completed for c in r["choices"]]
    tokens = sum(len(c["tokens"]) for c in choices)
    return {
        "requests": len(records),
        "failed_requests": len(records) - len(completed),
        "error_counts": dict(Counter(r.get("error", "unknown") for r in records if not r["ok"])),
        "completed_sequences": len(choices),
        "elapsed_s": elapsed_s,
        "output_tokens": tokens,
        "throughput_tokens_s": tokens / elapsed_s if elapsed_s > 0 else None,
        "latency_ms": _distribution(r["latency_ms"] for r in completed),
        "ttft_ms": _distribution(c["ttft_ms"] for c in choices),
        "tpot_ms": _distribution(c["tpot_ms"] for c in choices),
    }


def _valid_logprob(value):
    return type(value) in (int, float) and math.isfinite(value) and value <= 0


def validate_choice(choice, max_tokens, top_k):
    tokens = choice["tokens"]
    logprobs = choice["logprobs"]
    top = choice["top_logprobs"]
    if choice["finish_reason"] != "length" or not all(
        isinstance(xs, list) and len(xs) == max_tokens for xs in (tokens, logprobs, top)
    ):
        raise ValueError("missing tokens, logprobs or final length marker")
    for token, prob, candidates in zip(tokens, logprobs, top):
        if type(token) is not int or token < 0 or not _valid_logprob(prob):
            raise ValueError("invalid token or logprob")
        # Completions can include the sampled token in addition to the requested k.
        if not isinstance(candidates, dict) or not top_k <= len(candidates) <= top_k + 1:
            raise ValueError("incomplete top-k")
        if candidates.get(str(token)) != prob:
            raise ValueError("sampled token disagrees with top-k")
        for key, lp in candidates.items():
            if not key.isascii() or not key.isdigit() or not _valid_logprob(lp):
                raise ValueError("invalid top-k candidate")


def _validated(report):
    """Recheck recorded coverage so a truncated or duplicated file cannot compare equal."""
    if report["ok"] is not True:
        raise ValueError("run contained failed requests")
    config = report["config"]
    if not (isinstance(config["model"], str) and config["model"].strip()
            and type(config["seed"]) is int and type(config["stream"]) is bool):
        raise ValueError("invalid model, stream or seed")
    for key in ("batch_size", "repeats", "max_tokens", "top_k", "concurrency"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"invalid {key}")
    batches = config["batches"]
    if not isinstance(batches, list) or not batches or not all(
        len(b["lengths"]) == config["batch_size"]
        and all(type(n) is int and n > 0 for n in b["lengths"])
        and isinstance(b["sha256"], str) and len(b["sha256"]) == 64
        and all(c in "0123456789abcdef" for c in b["sha256"]) for b in batches
    ):
        raise ValueError("invalid inputs")
    count = len(batches) * config["repeats"]
    if len(report["records"]) != count:
        raise ValueError("missing or extra requests")
    for idx, record in enumerate(report["records"]):
        if record["ok"] is not True or record["id"] != idx:
            raise ValueError(f"failed, missing or duplicate request {idx}")
        if len(record["choices"]) != config["batch_size"]:
            raise ValueError(f"incomplete batch at request {idx}")
        for offset, choice in enumerate(record["choices"]):
            if choice["index"] != offset:
                raise ValueError(f"missing or duplicate sequence at request {idx}")
            validate_choice(choice, config["max_tokens"], config["top_k"])


def compare(reference, candidate, *, atol=0.0):
    """Require token identity and top-k membership, checking every reported logprob within atol."""
    if type(atol) not in (int, float) or not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    for name, report in (("reference", reference), ("candidate", candidate)):
        try:
            _validated(report)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            return {"ok": False, "errors": [f"{name}: {exc}"]}
    # Stream transport may differ, but prompts, grouping, sampling and concurrency must match.
    a, b = reference["config"], candidate["config"]
    mismatch = [k for k in sorted(set(a) | set(b)) if k != "stream" and a.get(k) != b.get(k)]
    if mismatch:
        return {"ok": False, "errors": ["different config: " + ", ".join(mismatch)]}
    first = None
    total = changed = different_sets = outside = top_pairs = 0
    sum_gap = max_gap = max_top_gap = sum_top_gap = overlap = 0.0
    for old, new in zip(reference["records"], candidate["records"]):
        for x, y in zip(old["choices"], new["choices"]):
            for i, (left, right) in enumerate(zip(x["top_logprobs"], y["top_logprobs"])):
                total += 1
                old_id, new_id = x["tokens"][i], y["tokens"][i]
                changed += old_id != new_id
                different_sets += left.keys() != right.keys()
                gap = abs(x["logprobs"][i] - y["logprobs"][i])
                common = left.keys() & right.keys()
                overlap += len(common) / len(left.keys() | right.keys())
                shared_gaps = [abs(left[t] - right[t]) for t in common]
                top_gap = max(shared_gaps, default=0.0)
                top_pairs += len(shared_gaps)
                sum_top_gap += math.fsum(shared_gaps)
                sum_gap += gap
                max_gap = max(max_gap, gap)
                max_top_gap = max(max_top_gap, top_gap)
                outside += max(gap, top_gap) > atol
                if first is None and (changed or different_sets or outside):
                    first = {"request": old["id"], "choice": x["index"], "position": i,
                             "old_token": old_id, "new_token": new_id}
    errors = []
    if changed:
        errors.append("generated tokens differ")
    if different_sets:
        errors.append("top-k membership differs")
    if outside:
        errors.append("logprob outside tolerance")
    return {
        "ok": not errors, "errors": errors, "first_difference": first, "atol": atol,
        "tokens": total, "token_mismatches": changed, "topk_mismatches": different_sets,
        "logprob_mismatches": outside, "mean_abs_logprob": sum_gap / total,
        "max_abs_logprob": max_gap, "common_topk_pairs": top_pairs,
        "max_abs_topk_logprob": max_top_gap if top_pairs else None,
        "mean_abs_topk_logprob": sum_top_gap / top_pairs if top_pairs else None,
        "mean_topk_jaccard": overlap / total,
    }


def compare_cycle(a, repeat_a, cold_b, hot_b, restored_a, *, atol=0.0, equivalent=True):
    """Independent cold B is supplied by the caller. A/A drift never widens the tolerance."""
    checks = {
        "repeatability": compare(a, repeat_a, atol=atol),
        "cold_vs_hot": compare(cold_b, hot_b, atol=atol),
        "restored": compare(a, restored_a, atol=atol),
    }
    if equivalent:
        checks["unchanged"] = compare(a, hot_b, atol=atol)
    else:
        # A deliberate negative control must actually change outputs for both cold and hot B.
        # Mismatched configurations and failed requests are not evidence of changed behavior.
        for name, report in (("changed_cold", cold_b), ("changed_hot", hot_b)):
            difference = compare(a, report, atol=atol)
            detected = bool(difference.get("first_difference"))
            checks[name] = {
                "ok": detected,
                "first_difference": difference.get("first_difference"),
                "errors": [] if detected else difference["errors"] or ["expected change missing"],
            }
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}

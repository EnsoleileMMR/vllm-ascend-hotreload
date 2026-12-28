"""Token IDs are categorical under every policy. Only finite, aligned scores admit error."""
from __future__ import annotations

import math

from .model import PASS, FAIL, INCONCLUSIVE, Policy, digest


def _result(status, reason, **more):
    return {"status": status, "reason": reason, "exact_match": status == PASS, **more}


def numeric(reference, actual, policy: Policy):
    if len(reference) != len(actual) or not reference:
        return _result(INCONCLUSIVE, "MISSING_OR_MISALIGNED_SCORES")
    first = None
    exact = True
    peak = relative = 0.0
    for index, (x, y) in enumerate(zip(reference, actual)):
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y)):
            return _result(FAIL, "NONFINITE", index=index)
        delta = abs(y - x)
        if not math.isfinite(delta):
            return _result(FAIL, "NUMERIC_OVERFLOW", index=index)
        exact &= delta == 0
        peak = max(peak, delta)
        if x and math.isfinite(delta / abs(x)):
            relative = max(relative, delta / abs(x))
        if delta > policy.atol + policy.rtol * abs(x) and first is None:
            first = index
    ok = first is None
    return _result(PASS if ok else FAIL, "SCORES" if ok else "SCORE_MISMATCH", exact_match=exact,
                   max_abs=peak, max_rel=relative, first=first, count=len(reference))


def compare_tokens(reference, actual):
    if not reference or not actual:
        return _result(INCONCLUSIVE, "MISSING_TOKENS")
    for tokens in (reference, actual):
        if not all(type(v) is int and v >= 0 for v in tokens):
            return _result(FAIL, "INVALID_TOKEN_ID")
    if len(reference) != len(actual):
        return _result(FAIL, "TOKEN_LENGTH", expected=len(reference), actual=len(actual))
    for step, (x, y) in enumerate(zip(reference, actual)):
        if x != y:
            return _result(FAIL, "TOKEN_MISMATCH", step=step, expected=x, actual=y)
    return _result(PASS, "TOKENS")


def compare_sequences(reference, actual, policy, *, require_scores=True):
    """Sequences of (token IDs, steps of (token ID, logprob, optional rank))."""
    if not reference or len(reference) != len(actual):
        return _result(INCONCLUSIVE, "REQUEST_COUNT")
    left, right, positions = [], [], []
    for request, (x, y) in enumerate(zip(reference, actual)):
        check = compare_tokens(x[0], y[0])
        if check["status"] != PASS:
            return {**check, "request": request}
        if not require_scores:
            continue
        if len(x) < 2 or len(y) < 2 or len(x[1]) != len(x[0]) or len(y[1]) != len(y[0]):
            return _result(INCONCLUSIVE, "MISSING_SCORES", request=request)
        for step, (a, b) in enumerate(zip(x[1], y[1])):
            first = {s[0]: s[1] for s in a}
            second = {s[0]: s[1] for s in b}
            if (not a or len(first) != len(a) or len(second) != len(b) or first.keys() != second.keys()
                    or x[0][step] not in first or any(type(t) is not int or t < 0 for t in first)):
                return _result(FAIL, "SCORE_TOKEN_SET", request=request, step=step)
            for token in sorted(first):
                left.append(first[token])
                right.append(second[token])
                positions.append((request, step, token))
    if not require_scores:
        return _result(PASS, "TOKENS")
    result = numeric(left, right, policy)
    pos = result.get("first", result.get("index"))
    if pos is not None:
        result["request"], result["step"], result["token"] = positions[pos]
    return result


def compare_sample(expected, actual, policy):
    """Compare transaction canaries. Hash mismatch alone cannot establish an error bound."""
    if expected.get("basis") == "approved_cold_digest":
        # The signed v1 reference hashes IDs and logprobs together.
        if all(actual.get(k) and expected.get(k) == actual[k] for k in ("output", "logits")):
            return _result(PASS, "COLD_DIGEST_EXACT")
        return _result(FAIL, "COLD_TARGET_MISMATCH")
    for sample in (expected, actual):
        if not all(sample.get(k) for k in ("tokens", "sample_scores", "output", "logits")):
            return _result(INCONCLUSIVE, "MISSING_ACCURACY")
    if expected["tokens"] != actual["tokens"]:
        return _result(FAIL, "TOKEN_MISMATCH")
    if len(expected["logits"]) != len(actual["logits"]):
        return _result(INCONCLUSIVE, "MISSING_RANK")
    if policy.mode == "tolerant" and any("numeric_window" in s for s in (expected, actual)):
        from .numeric import complete
        window = expected.get("numeric_window")
        if not window or actual.get("numeric_window") != window:
            return _result(INCONCLUSIVE, "WINDOW_IDENTITY")
        for sample in (expected, actual):
            raw = sample.get("values")
            if (not raw or digest(raw) != sample.get("values_id") or sample["values_id"] != sample["output"]
                    or digest([[row[0] for row in wave] for wave in raw]) != sample["tokens"]
                    or digest([[row[1] for row in wave] for wave in raw]) != sample["sample_scores"]
                    or len(sample.get("numeric", [])) != len(sample["logits"])):
                return _result(INCONCLUSIVE, "MISSING_VALUES")
        for rank, (a, b) in enumerate(zip(expected["numeric"], actual["numeric"])):
            if a.get("window") != window or b.get("window") != window or a.get("rank") != rank or a.get("status") != PASS:
                return _result(INCONCLUSIVE, "NUMERIC_IDENTITY", rank=rank)
            if b.get("status") != PASS:
                return _result(FAIL if b.get("status") == FAIL else INCONCLUSIVE, b.get("reason", "LOGIT_ERROR"),
                               rank=rank, step=b.get("step"), index=b.get("index"))
            if (a.get("reference") != expected["logits"][rank] or a.get("rows") != b.get("rows")
                    or a.get("bytes") != b.get("elements", 0) * 4
                    or not complete(b, rank, expected["logits"][rank], actual["logits"][rank], policy)):
                return _result(INCONCLUSIVE, "NUMERIC_IDENTITY", rank=rank)
    exact = all(expected[k] == actual[k] for k in ("output", "logits", "sample_scores"))
    if exact:
        return _result(PASS, "EXACT")
    if policy.mode != "tolerant":
        return _result(FAIL, "ACCURACY_FAILED")
    if expected["sample_scores"] != actual["sample_scores"] or expected["output"] != actual["output"]:
        rows = []
        for sample in (expected, actual):
            raw = sample.get("values")
            if not raw or digest(raw) != sample.get("values_id"):
                return _result(INCONCLUSIVE, "MISSING_VALUES")
            rows.append([item for wave in raw for item in wave])
        result = compare_sequences(*rows, policy)
        if result["status"] != PASS:
            return result
    if expected["logits"] != actual["logits"] and not actual.get("numeric_window"):
        return _result(INCONCLUSIVE, "MISSING_NUMERIC_REFERENCE")
    return _result(PASS, "WITHIN_TOLERANCE", exact_match=False)

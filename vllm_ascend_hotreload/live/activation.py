"""Bounded coverage escalation for a drained, revision-pinned update.

Hints choose test inputs only. They never grant credit for a call, select
a kernel or waive a comparison against the current service.
"""

FIRST_WAVE_ROWS = 8
MAX_PROBE_ROWS = 16


def dispatch_sample(workers):
    """Bounded, inert evidence for the next experiment. Never used to accept a revision."""
    samples = []
    for worker in workers[:8]:
        stats = (worker.get("active") or {}).get("stats") or {}
        joint = stats.get("joint") or {}
        images = joint.get("host_images") or {}
        counts = {**(joint.get("launches") or {}),
                  **{k: joint["helpers"][k] for k in images if k in joint.get("helpers", {})}}
        if not counts:
            continue
        rows = sorted(counts, key=lambda k: (counts[k] != 0, k))[:16]
        reads = joint.get("branch_reads") or {}
        samples.append({"rank": worker.get("rank"), "calls": stats.get("calls"),
                        "omitted": len(counts) - len(rows),
                        "terminals": [{"symbol": k, **({"host_calls": counts[k],
                                                       "host_sha256": images[k]["host_sha256"]}
                                                      if k in images else {"launches": counts[k]}),
                                       "selections": reads.get(k),
                                       "captures": (joint.get("captures") or {}).get(k)}
                                      for k in rows]})
    return samples


def _numbers(code):
    for value in code.co_consts:
        for n in (value if type(value) in (tuple, frozenset) else (value,)):
            if type(n) is int and 0 < n <= 2048:
                yield n


def hints(patch):
    """Read the exact loaded and staged Python bodies, without importing files."""
    if not getattr(patch, "joint", None):
        return ()
    values = set()
    for old, new in patch.changes.values():
        values.update(set(_numbers(new)) - set(_numbers(old)))
    return sorted(values)[:16]


def capture_requests(patch):
    """Potential decode sizes from the staged capture driver, never proof of a graph."""
    if getattr(patch, "capture_driver", None) is None:
        return []
    original = patch.bodies[patch.members.index(patch.capture_driver)]
    old, new = patch.changes[original]
    return sorted(set(_numbers(new)) - set(_numbers(old)))[:FIRST_WAVE_ROWS]


def first_wave(values):
    """Cover short dynamic intervals before the first install, not after an abort.

    Restrict speculative work to the existing eight-input budget. The surrounding
    samples cover exclusive bounds even for a predicate hidden behind a call.
    Large constants (often tile sizes) stay on the failure-only path.
    """
    if (type(values) is not list or not 1 <= len(values) <= FIRST_WAVE_ROWS
            or any(type(n) is not int or not 2 <= n <= 128 for n in values)
            or sorted(set(values)) != values):
        return []
    rows = sorted({n + i for n in values for i in (-1, 0, 1)})
    if len(rows) <= FIRST_WAVE_ROWS:
        return rows
    # Keep all exact points, then sample inside open intervals. Favour narrow
    # intervals, which are unlikely to be hit by ordinary canaries. Do not
    # spend the entire budget exploring neighbours of the lowest threshold.
    gaps = sorted((b - a, (a + b) // 2) for a, b in zip(values, values[1:]) if b - a > 1)
    return sorted([*values, *(mid for _, mid in gaps[:FIRST_WAVE_ROWS - len(values)])])


SAMPLING_PROBES = {
    "custom_logprobs": {"sampled_token_ids", "per_req_token_ids", "num_per_req_token_ids"},
    "sampling_penalties": {"logits", "repetition_penalty", "frequency_penalty", "presence_penalty"},
}


def sampling_probes(targets):
    """Select requests, never implementations, from individual live launcher ABIs."""
    from types import FunctionType, MethodType
    selected = set()
    for target in targets:
        method = getattr(target, "method", None)
        fn = method.__func__ if type(method) is MethodType else method
        if type(fn) is FunctionType:
            code = fn.__code__
            parameters = set(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount])
            selected.update(name for name, required in SAMPLING_PROBES.items() if required <= parameters)
    return selected


def _unhit(worker):
    joint = worker["active"]["stats"].get("joint") or {}
    if (not joint or joint.get("parameter_misses") or joint.get("unidentified")
            or joint.get("retired_calls") or not worker["graph"]["ready"]):
        return
    return {k for group in ("helpers", "launches") for k, n in joint[group].items()
            if type(n) is int and n == 0}


def learned(receipts, plan, lineage, limit):
    """Reuse only the inputs from a restored trial, never a successful result.

    The session's existing bounded receipt store owns the lifetime. A different
    revision, parent, topology or execution plan gets no hints.
    """
    original = set(plan.get("probe_rows", ()))
    base = {k: v for k, v in plan.items() if k != "probe_rows"}
    for request_id in reversed(receipts):
        _, status, trial = receipts[request_id]
        if (status != 200 or trial.get("code") != "TRIAL_RESTORED" or not trial.get("baseline_restored")
                or not (trial.get("retries") or trial.get("reused_inputs")) or not trial.get("workers")):
            continue
        active = trial.get("plan") or {}
        if {k: v for k, v in active.items() if k != "probe_rows"} != base:
            continue
        if any(w.get("lineage") != [*lineage, plan["variant"]] for w in trial["workers"]):
            continue
        rows = active.get("probe_rows", [])
        if (0 < len(rows) <= MAX_PROBE_ROWS and all(type(n) is int and 0 < n <= limit for n in rows)
                and rows == sorted(set(rows)) and original < set(rows)):
            return {"request_id": request_id, "probe_rows": list(rows)}


def expansion(workers, prepared, current, limit, *, skipped=()):
    """Only a unanimous, completely absent path can trigger another attempt.

    Never mask rank disagreement, an old symbol hit, or a partially
    executed implementation. Try constants first, then adjacent values.
    """
    missing = [_unhit(w) for w in workers]
    if not missing or not missing[0] or any(x != missing[0] for x in missing):
        return
    required = missing[0].difference(skipped)
    if not required:
        return
    sets = [p.get("probe_candidates", []) for p in prepared]
    if (len(sets) != len(workers) or not sets[0] or any(s != sets[0] for s in sets)
            or any(type(n) is not int or not 0 < n <= 2048 for n in sets[0])):
        return
    known = set(current)
    # The service clamps branch requests to its token budget. A threshold
    # equal to that clamp is not new evidence if a larger one already ran.
    exercised = {min(n, limit) for n in known}
    if len(known) >= MAX_PROBE_ROWS:
        return
    for offsets in ((0,), (-1, 1)):
        candidates = {n + offset for n in sets[0] for offset in offsets if 0 < n + offset <= limit}
        extra = sorted(candidates - exercised)[:MAX_PROBE_ROWS - len(known)]
        if extra:
            return sorted(required), sorted(known.union(extra))

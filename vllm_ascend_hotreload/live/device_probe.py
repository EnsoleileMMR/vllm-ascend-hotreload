"""Direct checks for dormant functional operators. No inference-path hooks.

A deployment can have the new operator installed while its active backend
uses a fused implementation. Run the real entry on private NPU inputs and
record that limited scope. A direct check never counts as a service hit.
"""
from contextlib import contextmanager, nullcontext
from collections import Counter
from hashlib import sha256
import re

from .paths import CapturePaths, _chain, _programs
from ..triton_variants.qwen4_inputs import MODULE, ENTRIES, describe, inputs


def verified(stats, sites, scope, *, sealed):
    """Recheck the actual call counts and selected device programs on each rank."""
    checks = stats.get("device_checks", {})
    if not scope and not checks:
        return True
    if sorted(checks) != list(scope) or not checks.keys() <= set(sites):
        return False
    joint = stats.get("joint") or {}
    binaries, events = Counter(), Counter()
    for site, record in checks.items():
        spec = record["operands"]
        name, rows = spec["name"], spec["rows"]
        if (name not in ENTRIES or not site.endswith("." + MODULE + "." + name)
                or not isinstance(rows, list) or not 1 <= len(rows) <= 16 or rows != sorted(set(rows))
                or any(type(n) is not int or not 1 <= n <= 2048 for n in rows)
                or not {1, 2, 4, 8}.issubset(rows)
                or type(record["calls"]) is not int or record["calls"] != len(rows)
                or stats["member_calls"][sites.index(site)] != len(rows)
                or not re.fullmatch("[0-9a-f]{64}", record["before"])
                or record["before"] != record["after"] or sealed and record["before"] != record["unwrapped"]):
            return False
        for key, programs in record["programs"].items():
            if key not in {str(n) for n in rows} or not programs:
                return False
            for symbol, row in programs.items():
                if not _programs(row):
                    return False
                if symbol in joint.get("launches", {}):
                    binaries.update(row)
                elif set(row) != {joint.get("helper_digests", {}).get(symbol)}:
                    return False
                events[symbol] += sum(row.values())
    totals = {**joint.get("launches", {}), **joint.get("helpers", {})}
    return (all(n <= totals.get(name, 0) for name, n in events.items())
            and all(n <= joint.get("binaries", {}).get(h, 0) for h, n in binaries.items())
            and (len(checks) < len(sites) or events == Counter(totals)))


@contextmanager
def _observe(joint):
    if joint is None:
        yield None
        return
    if joint.trace is not None:
        raise ValueError("operator observation already in progress")
    trace = CapturePaths(set(joint.launches) | set(joint.helpers), set(), ())
    hooks = _chain() if joint.launches else None
    if joint.launches and hooks is None:
        raise ValueError("cannot confirm a direct device launch")
    listener = trace._enter
    if hooks is not None:
        hooks.add(listener)
    try:
        joint.trace = trace
        yield trace
    finally:
        joint.trace = None
        if hooks is not None:
            hooks.remove(listener)
    if trace.error:
        raise ValueError(trace.error)


def _sample(member, test, trace=None):
    import torch
    h = sha256()
    observed = {}
    fn = member.target.method
    if vars(member.target.owner).get(test["name"]) is not fn:
        raise ValueError("operator binding changed")
    for rows in test["rows"]:
        args = inputs(test, rows)
        guards = [(x, x.clone()) for x in args if torch.is_tensor(x)]
        programs = {}
        with trace.direct(programs) if trace else nullcontext():
            result = fn(*args)
        torch.npu.synchronize()
        if not all(torch.equal(x, copy) for x, copy in guards):
            raise ValueError("direct operator modified an input")
        for tensor in result if type(result) is tuple else (result,):
            if (not torch.is_tensor(tensor) or tensor.device.type != "npu" or not tensor.numel()
                    or tensor.nbytes > 96 * 1024**2 or not torch.isfinite(tensor).all().item()):
                raise ValueError("invalid direct operator output")
            h.update(repr((rows, tuple(tensor.shape), tensor.dtype, tensor.stride())).encode())
            h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        if programs:
            observed[str(rows)] = programs
        del args, guards, result
    return h.hexdigest(), observed


def prepare(patch, runner, rows):
    """Take a baseline before changing any installed entry. Retain hashes only."""
    checks = {}
    for member in patch.members:
        test = describe(member.target, runner, rows)
        if test:
            expected, _ = _sample(member, test)
            checks[member.site] = {"operands": test, "before": expected}
    return checks


def exercise(patch):
    """Evaluate only entries absent from the complete instrumented request run."""
    checks = patch.device_checks
    for member in patch.members:
        item = checks.get(member.site)
        if not item:
            continue
        if member.calls:
            del checks[member.site]
            continue
        with _observe(patch.joint) as trace:
            actual, programs = _sample(member, item["operands"], trace)
        if actual != item["before"]:
            raise ValueError("direct operator output changed: " + member.site)
        if member.calls != len(item["operands"]["rows"]):
            raise ValueError("direct operator missed its installed entry")
        item.update(after=actual, calls=member.calls, programs=programs)


def recheck(patch, stage):
    results = {}
    for member in patch.members:
        item = patch.device_checks.get(member.site)
        if not item:
            continue
        got, _ = _sample(member, item["operands"])
        if got != item["before"]:
            raise ValueError("direct operator verification failed at " + stage + ": " + member.site)
        if stage == "unwrapped":
            item[stage] = got
        results[member.site] = got
    return results

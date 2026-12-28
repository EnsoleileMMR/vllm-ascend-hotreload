"""Only count real launches in the selected window and stream captures."""
from ..model import FAIL, INCONCLUSIVE, PASS
from .python import execution


def launch(target, record):
    status, reason = execution(target, record)
    if status != PASS:
        return status, reason
    if record.get("synchronized") is not True:
        return INCONCLUSIVE, "UNCONFIRMED_DEVICE"
    if record.get("mismatches"):
        return FAIL, "PARAMETER_MISMATCH"
    actual = record.get("launches")
    if not actual or record.get("unidentified"):
        return INCONCLUSIVE, "UNIDENTIFIED_JIT"
    seen = 0
    expected = dict(target.parameters)
    for entry in actual:
        if not entry.get("binary") or not entry.get("site") or entry.get("warmup") is not False:
            return INCONCLUSIVE, "INCOMPLETE_LAUNCH"
        if type(entry.get("count")) is not int or entry["count"] <= 0:
            return INCONCLUSIVE, "INVALID_LAUNCH_COUNT"
        params = entry.get("parameters", {})
        if any(type(params.get(k)) is not int or params[k] != v for k, v in expected.items()):
            return FAIL, "PARAMETER_MISMATCH"
        seen += entry["count"]
    if seen != (sum(record["recordings"].values()) if target.graphs else record["delta"]):
        return FAIL, "LAUNCH_COUNT_MISMATCH"
    return PASS, "LAUNCHED"

"""A binding by itself is not a call."""
from ..model import FAIL, INCONCLUSIVE, PASS


def execution(target, record):
    if record.get("current") is not True:
        return FAIL, "BINDING_DRIFT"
    if record.get("errors") != 0:
        return FAIL, "CALL_ERROR"
    if record.get("retired") is None:
        return INCONCLUSIVE, "RETIRED_PATH_UNOBSERVED"
    if record["retired"] != 0:
        return FAIL, "RETIRED_PATH_REACHED"
    if target.graphs:
        counts = record.get("recordings", {})
        if set(counts) != set(target.graphs) or not all(type(v) is int and v > 0 for v in counts.values()):
            return FAIL, "MISSING_CAPTURE"
    elif type(record.get("delta")) is not int:
        return INCONCLUSIVE, "NO_COUNTER"
    elif record["delta"] <= 0:
        return FAIL, "NOT_HIT"
    return PASS, "EXECUTED"


def _hit(value):
    if type(value) is not int or value < 0:
        return "NOT_OBSERVED"
    return "HIT" if value else "NOT_HIT"

"""Graph replay is checked independently of Python execution during recording."""
from ..model import FAIL, INCONCLUSIVE, PASS


def replay(target, record):
    if not target.graphs or not record.get("replay"):
        return INCONCLUSIVE, "MISSING_GRAPH"
    if set(record["replay"]) != set(target.graphs):
        return FAIL, "GRAPH_IDENTITY"
    if not all(type(count) is int and count > 0 for count in record["replay"].values()):
        return FAIL, "MISSING_REPLAY"
    if record.get("synchronized") is not True:
        return INCONCLUSIVE, "UNCONFIRMED_DEVICE"
    return PASS, "REPLAYED"

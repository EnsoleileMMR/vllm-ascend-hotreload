"""Comparable terminal identities, derived from sealed V3 observations."""
import re

DEFINITION = re.compile(r"definitions\.[0-9a-f]{64}\.([0-9a-f]{64}(?:\.[0-9a-f]{64})?)")


def cold_key(doc, row):
    """Cross the V0 boundary only on a witnessed, rank-local first-write link."""
    binding = row["check"] in ("binding", "triton.binding")
    if not binding and not (row["check"] in ("triton.params", "triton.launch", "triton.artifact")
                            and row.get("source") == "direct"):
        return None
    if (row.get("kind") != "triton" or row.get("role") != "worker" or not row.get("object")
            or not row.get("pid") or not row.get("identity") or row.get("digest") != doc["tested"]):
        return None
    facts = [f for f in doc.get("facts", ()) if f.get("rank") == row.get("rank")]
    if (len(facts) != 1 or not facts[0].get("storage") or facts[0].get("binding") != row["digest"]
            or any(facts[0].get(k) != row.get(k) for k in ("role", "pid", "epoch"))
            or facts[0].get("probe_active") is not False):
        return None
    if doc["tested"] == "base":
        if row.get("origin") != "LIVE_BASE" or row.get("patch_installed") is not False or row.get("site") != "base":
            return None
        cold = row["identity"]
    else:
        cold = row.get("cold_binding")
        if not cold or not DEFINITION.fullmatch(row.get("site") or ""):
            return None
    return ("cold", cold, row["pid"], facts[0]["storage"])


def align(a, b):
    """Normalise copies only. The saved reports keep exact source coordinates."""
    def anchor(r):
        events = r.get("launches", ())
        if not events or any(e.get("symbol") != r["object"] or e.get("warmup") is not False
                             or e.get("capture") is not False or e.get("path") != "jit_run"
                             or not e.get("caller_id") or not e.get("site") for e in events):
            return None
        keys = {(e["caller_id"], e["site"]) for e in events}
        return next(iter(keys)) if len(keys) == 1 else None

    x, y = anchor(a), anchor(b)
    if not x or not y or x[0] != y[0]:
        return None

    def normal(row):
        return dict(row, launches=[dict(e, site="caller."+x[0]) for e in row["launches"]])

    return normal(a), normal(b), dict(caller_id=x[0], current=x[1], reference=y[1])

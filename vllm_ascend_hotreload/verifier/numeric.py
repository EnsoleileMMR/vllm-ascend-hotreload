"""Budgeted, worker-local FULL logits. Nothing here is on a LIGHT or OFF path."""
from dataclasses import asdict
import math

from .model import FAIL, INCONCLUSIVE, PASS, Policy, digest


def request(tx, workload, policy):
    return {"numeric": {"tx": tx, "layout": digest(workload.waves), "policy": asdict(policy)}}


class Reference:
    """One rank's immutable FP32 canary. Do not transfer tensors in receipts."""

    def __init__(self, key):
        self.key = digest(key)
        self.policy = Policy.parse(key["policy"])
        if self.policy.mode != "tolerant" or not key["tx"] or not key["layout"]:
            raise ValueError("missing numeric window identity")
        self.values = []
        self.used = 0
        self.reference = None
        self.failure = None
        self.position = self.elements = 0
        self.max_abs = self.max_rel = 0.
        self.chunk = min(65536, self.policy.max_reference_bytes // 128)
        self.reserved = 64 * self.chunk

    def fail(self, reason, index=None, status=INCONCLUSIVE):
        if self.failure is None:
            self.failure = {"reason": reason, "status": status, "step": self.position, "index": index}

    def observe(self, values):
        # No rank may leave a distributed forward early due to a comparison.
        if self.failure is not None:
            return
        try:
            import numpy as np
            value = values.detach().numpy()
            if value.dtype != np.float32 or not value.size:
                self.fail("LAYOUT")
                return
            if self.reference is None:
                if not self.chunk or value.nbytes + self.used + self.reserved > self.policy.max_reference_bytes:
                    self.fail("NUMERIC_BUDGET")
                    return
                original = value.copy(order="C")
                original.setflags(write=False)
                self.values.append(original)
                self.used += value.nbytes
                return
            if self.position >= len(self.values) or value.shape != self.values[self.position].shape:
                self.fail("ROW_ALIGNMENT")
                return
            first = self.values[self.position].reshape(-1)
            for start in range(0, first.size, self.chunk):
                stop = min(first.size, start + self.chunk)
                x = first[start:stop].astype(np.float64)
                y = value.flat[start:stop].astype(np.float64)
                diff = np.abs(y - x)
                magnitude = np.abs(x)
                allowed = self.policy.atol + self.policy.rtol * magnitude
                if not np.isfinite(diff).all() or not np.isfinite(allowed).all():
                    self.fail("NONFINITE", start, FAIL)
                    return
                self.max_abs = max(self.max_abs, float(diff.max()))
                rel = np.divide(diff, magnitude, out=np.zeros_like(diff), where=magnitude != 0)
                self.max_rel = max(self.max_rel, float(rel.max()))
                self.elements += len(x)
                bad = diff > allowed
                if bad.any():
                    self.fail("LOGIT_MISMATCH", start + int(bad.argmax()), FAIL)
                    return
            self.position += 1
        except Exception as exc:
            self.fail(type(exc).__name__)

    def freeze(self, scores):
        if not self.values or len(scores) != len(self.values):
            self.fail("MISSING_ROWS")
        self.reference = digest(scores)
        return {"window": self.key, "bytes": self.used, "scratch_bytes": self.reserved,
                "rows": len(self.values), "reference": self.reference,
                "status": PASS, **(self.failure or {})}

    def compare(self, scores):
        if self.reference is None or not self.values or self.position != len(self.values) or self.position != len(scores):
            self.fail("ROW_ALIGNMENT")
        return {"window": self.key, "policy": digest(asdict(self.policy)), "reference": self.reference,
                "actual": digest(scores), "elements": self.elements, "rows": self.position,
                "max_abs": self.max_abs, "max_rel": self.max_rel, "status": PASS, **(self.failure or {})}


def complete(record, rank, reference, actual, policy):
    return (record.get("rank") == rank and record.get("reference") == reference
            and record.get("actual") == actual and record.get("policy") == digest(vars(policy))
            and all(type(record.get(k)) is int and record[k] > 0 for k in ("elements", "rows"))
            and all(type(record.get(k)) in (float, int) and math.isfinite(record[k]) and record[k] >= 0
                    for k in ("max_abs", "max_rel")))

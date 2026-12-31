"""Wire contracts. A plan must be reproducible without the serving process."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

VERSION = "ascend.verify/1"
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def verdict(states):
    elements = tuple(states)
    if FAIL in elements:
        return FAIL
    return PASS if elements and all(s == PASS for s in elements) else INCONCLUSIVE


@dataclass(frozen=True)
class Policy:
    mode: str = "strict"
    atol: float = 0.0
    rtol: float = 0.0
    max_reference_bytes: int = 128 * 1024 * 1024

    def __post_init__(self):
        for v in (self.atol, self.rtol):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("expected finite nonnegative tolerances")
        if self.mode not in ("strict", "tolerant") or self.mode == "strict" and (self.atol or self.rtol):
            raise ValueError("only tolerant mode accepts floating-point tolerances")
        if type(self.max_reference_bytes) is not int or not 0 < self.max_reference_bytes <= 2**31:
            raise ValueError("invalid per-rank reference budget")

    @classmethod
    def parse(cls, value=None):
        try:
            if value is None:
                return cls()
            if type(value) is not dict:
                raise ValueError("expected a policy mapping")
            return cls(**value)
        except (TypeError, OverflowError) as exc:
            raise ValueError("invalid accuracy policy") from exc


@dataclass(frozen=True)
class Budget:
    requests: int = 256
    tokens: int = 65536
    seconds: float = 180
    recovery_seconds: float = 180

    def __post_init__(self):
        for v in (self.requests, self.tokens):
            if type(v) is not int or v <= 0:
                raise ValueError("invalid verification request or token budget")
        for v in (self.seconds, self.recovery_seconds):
            if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
                raise ValueError("invalid verification time budget")


@dataclass(frozen=True)
class Target:
    role: str
    rank: int
    pid: int
    epoch: int
    name: str
    kind: str
    sample: str
    generation: int = 0
    graphs: tuple[str, ...] = ()
    parameters: tuple[tuple[str, int], ...] = ()

    @property
    def key(self):
        return (self.role, self.rank, self.kind, self.name, self.sample)

    def __post_init__(self):
        if self.role not in ("worker", "engine", "api") or self.kind not in ("python", "triton", "graph", "helper"):
            raise ValueError("unknown owner or verification adapter")
        if not all(type(i) is int and i >= 0 for i in (self.rank, self.epoch, self.generation, self.pid)):
            raise ValueError("invalid participant")
        if not self.pid or not self.name or not self.sample or len(self.graphs) != len(set(self.graphs)):
            raise ValueError("incomplete or duplicate target identity")
        if len(dict(self.parameters)) != len(self.parameters) or any(type(v) is not int for _, v in self.parameters):
            raise ValueError("invalid expected specialization")


@dataclass(frozen=True)
class VerificationPlan:
    tx: str
    candidate: str
    parent: str
    inventory: str
    targets: tuple[Target, ...]
    policy: Policy
    budget: Budget
    version: str = VERSION

    def __post_init__(self):
        keys = {t.key for t in self.targets}
        if self.version != VERSION or not all((self.tx, self.candidate, self.parent, self.inventory)):
            raise ValueError("invalid version or missing verification identity")
        if not keys or len(keys) != len(self.targets):
            raise ValueError("empty or duplicate verification target")

    @property
    def id(self):
        return digest(asdict(self))

    def export(self):
        return json.loads(encode(asdict(self)))

    @classmethod
    def read(cls, record):
        payload = dict(record)
        rows = payload.pop("targets")
        policy = Policy.parse(payload.pop("policy"))
        budget = Budget(**payload.pop("budget"))
        targets = tuple(Target(**{**t, "graphs": tuple(t["graphs"]),
                                  "parameters": tuple(tuple(a) for a in t["parameters"])}) for t in rows)
        return cls(**payload, targets=targets, policy=policy, budget=budget)


@dataclass(frozen=True)
class EvidenceBundle:
    plan_id: str
    tx: str
    candidate: str
    records: tuple[dict[str, Any], ...]
    phase: str = "candidate"

    def export(self):
        return json.loads(encode(asdict(self)))


@dataclass(frozen=True)
class VerificationReport:
    plan_id: str
    candidate: str
    checks: tuple[dict[str, Any], ...]
    recovery: str | None = None
    active_version: str | None = None
    elapsed_s: float | None = None

    def export(self):
        failed = next((r for r in self.checks if r["status"] != PASS), None)
        return {**asdict(self), "version": VERSION, "checks": list(self.checks),
                "first_failure": failed, "status": verdict([self.candidate] + ([self.recovery] if self.recovery else []))}

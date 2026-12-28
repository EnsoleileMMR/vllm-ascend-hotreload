"""Deterministic rules shared by transactions, FULL, and offline audits."""
from .adapters.aclgraph import replay
from .adapters.python import execution
from .adapters.triton import launch
from .model import PASS, FAIL, INCONCLUSIVE, VerificationReport, verdict

_RULES = {"python": execution, "helper": execution, "triton": launch, "graph": replay}


def evaluate(plan, evidence, reference=None):
    checks = []

    def check(status, reason, **data):
        checks.append({"status": status, "reason": reason, **data})

    expected = {t.key: t for t in plan.targets}
    seen = set()
    if (evidence.plan_id, evidence.tx, evidence.candidate, evidence.phase) != (
            plan.id, plan.tx, plan.candidate, "candidate"):
        check(FAIL, "WRONG_BUNDLE")
    for row in evidence.records:
        try:
            key = tuple(row["key"])
            if key in seen or key not in expected:
                check(FAIL, "DUPLICATE_OR_UNKNOWN", key=list(key))
                continue
            seen.add(key)
            target = expected[key]
            if any(row.get(k) != v for k, v in (("tx", plan.tx), ("epoch", target.epoch), ("pid", target.pid),
                                                ("generation", target.generation), ("candidate", plan.candidate))):
                check(FAIL, "STALE_EVIDENCE", key=list(key))
                continue
            check(*_RULES[target.kind](target, row), key=list(key))
        except (TypeError, ValueError, KeyError, AttributeError):
            check(INCONCLUSIVE, "MALFORMED_RECORD")
    for key in sorted(expected.keys() - seen):
        check(INCONCLUSIVE, "MISSING_EVIDENCE", key=list(key))
    if reference is not None:
        from .accuracy import compare_sample
        check(**compare_sample(reference["expected"], reference["actual"], plan.policy))
    return VerificationReport(plan.id, verdict(r["status"] for r in checks), tuple(checks))

"""Portable evidence and untrusted receipt replay. Historical receipts remain readable."""
from .model import EvidenceBundle, VerificationPlan, VERSION, PASS, INCONCLUSIVE, digest
from .rules import evaluate


def package(plan, evidence, reference, **context):
    report = evaluate(plan, evidence, reference).export()
    return {**report, **context, "plan": plan.export(), "evidence": evidence.export(), "reference": reference}


def audit(report):
    if not isinstance(report, dict) or report.get("version") != VERSION:
        return {"status": INCONCLUSIVE, "reason": "UNVERSIONED_OR_UNKNOWN"}
    try:
        plan = VerificationPlan.read(report["plan"])
        bundle = EvidenceBundle(**report["evidence"])
        result = evaluate(plan, bundle, report.get("reference")).export()
        fields = ("checks", "plan_id", "first_failure", "candidate")
        if digest([result[f] for f in fields]) != digest([report[f] for f in fields]):
            return {"status": INCONCLUSIVE, "reason": "INCONSISTENT_REPORT"}
        return result
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
        return {"status": INCONCLUSIVE, "reason": "MALFORMED_REPORT"}


def passed(report):
    return (audit(report)["status"] == PASS and report.get("status") == PASS and report.get("reference")
            is not None and report.get("clean") is True)

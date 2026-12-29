"""On-demand verification. Importing this module never installs inference hooks."""
from .model import Budget, EvidenceBundle, Policy, VerificationPlan, VerificationReport
from .planning import plan
from .rules import evaluate


class Verifier:
    plan = staticmethod(plan)
    evaluate = staticmethod(evaluate)


__all__ = ["Budget", "EvidenceBundle", "Policy", "VerificationPlan", "VerificationReport", "Verifier"]

"""Resolve impact to frozen requirements. No imports of vLLM, torch or a driver."""
from dataclasses import asdict
import json
import os

from .model import Budget, Policy, Target, VerificationPlan, VERSION, digest


def plan(impact, inventory, policy=None, budget=None):
    targets = []
    for row in inventory:
        item = dict(row)
        parameters = tuple(sorted(item.pop("parameters", {}).items()))
        graphs = tuple(sorted(map(str, item.pop("graphs", ()))))
        targets.append(Target(**item, parameters=parameters, graphs=graphs))
    return VerificationPlan(impact["tx"], impact["candidate"], impact["parent"], digest(impact["deployment"]),
                            tuple(sorted(targets, key=lambda x: x.key)), policy or Policy(), budget or Budget())


def mode(*, requested=False):
    """Deployment policy. Normal inference never enters this module."""
    selected = os.getenv("ASCEND_HOTRELOAD_VERIFICATION", "light").strip().upper()
    if selected not in {"FULL", "LIGHT"}:
        raise ValueError("ASCEND_HOTRELOAD_VERIFICATION must be light or full")
    return "FULL" if requested else selected


def actions(runtime):
    """Describe only the steps that will actually run for a light publication."""
    if not runtime.get("actions") or runtime["kind"] not in ("python", "triton"):
        return runtime
    replacements = {"verify_outputs": "verify_execution_and_tokens",
                    "remove_probes_and_reverify": "collect_and_seal"}
    sequence = [replacements.get(k, k) for k in runtime["actions"]]
    if "commit" in sequence and "collect_and_seal" not in sequence:
        sequence.insert(sequence.index("commit"), "collect_and_seal")
    return {**runtime, "actions": sequence}



def configured():
    raw = json.loads(os.environ.get("ASCEND_HOTRELOAD_VERIFIER", "{}"))
    if type(raw) is not dict or raw.keys() - {"accuracy", "budget"}:
        raise ValueError("expected verification accuracy and budget")
    return Policy.parse(raw.get("accuracy")), Budget(**raw.get("budget", {}))


def scoped_dispatch(runtime):
    """v0.2 receiver / driver / branch proofs are not all-receivers-hit claims.

    The managed executor and restart_reference check these receipts against
    the signed plan, including partial coverage and newly introduced buckets.
    """
    targets = runtime.get("capture_targets", ())
    return bool(runtime.get("conditional_dispatch") or "runner.capture_model" in targets
                or len(targets) > 1 and not runtime.get("capture_owners"))


def contract(value, *, frozen=None):
    """Pin the admission policy & all planning inputs. PID/graph entries bind at prepare."""
    spec = value["spec"]
    if (spec.get("kind") not in ("python", "triton") or "L3" in value["runtime"]["levels"]
            or scoped_dispatch(value["runtime"])):
        return None
    if frozen is None:
        policy, budget = configured()
    else:
        policy, budget = Policy.parse(frozen["accuracy"]), Budget(**frozen["budget"])
    requirements = spec.get("targets") or [spec["site"]]
    fields = ("instance", "base_revision", "topology", "features", "source", "runtime", "spec", "workload",
              "logprob_ref", "modify")
    source = value.get("source") or {}
    requested = bool(spec.get("site", "").startswith(("api.", "engine."))
                               or value.get("workload") or value.get("logprob_ref") or value["runtime"].get("pair")
                               or source.get("approved_pin") or source.get("validation") == "cold_target")
    tier = mode(requested=requested) if frozen is None else frozen["mode"]
    if tier not in ("LIGHT", "FULL") or requested and tier != "FULL":
        raise ValueError("wrong verification policy")
    return {"version": VERSION, "mode": tier, "accuracy": asdict(policy), "budget": asdict(budget),
            "inputs": digest({k: value.get(k) for k in fields}), "objects": requirements,
            "workload": digest(value.get("workload")), "participants": value["modify"]}

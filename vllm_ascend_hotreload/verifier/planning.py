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


def configured():
    raw = json.loads(os.environ.get("ASCEND_HOTRELOAD_VERIFIER", "{}"))
    if type(raw) is not dict or raw.keys() - {"accuracy", "budget"}:
        raise ValueError("expected verification accuracy and budget")
    return Policy.parse(raw.get("accuracy")), Budget(**raw.get("budget", {}))


def contract(value):
    """Pin the admission policy & all planning inputs. PID/graph entries bind at prepare."""
    spec = value["spec"]
    if spec.get("kind") not in {"python", "triton"} or "L3" in value["runtime"]["levels"]:
        return None
    policy, budget = configured()
    requirements = spec.get("targets") or [spec["site"]]
    fields = ("instance", "base_revision", "topology", "features", "source", "runtime", "spec", "workload",
              "logprob_ref", "modify")
    return {"version": VERSION, "accuracy": asdict(policy), "budget": asdict(budget),
            "inputs": digest({k: value.get(k) for k in fields}), "objects": requirements,
            "workload": digest(value.get("workload")), "participants": value["modify"]}

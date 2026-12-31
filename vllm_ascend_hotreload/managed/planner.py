"""Create immutable engine-specific plans. A site and an invalidation level are distinct."""

from dataclasses import dataclass
import hashlib
import json
import re

from .ipc import encode


class Rejected(Exception):
    def __init__(self, code, reason):
        self.code = code
        super().__init__(reason)


def level(value):
    if not isinstance(value, str) or not re.fullmatch("L[0-6]", value):
        raise Rejected("INVALID_LIMIT", "expected an L0 through L6 maximum")
    return int(value[1])


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


@dataclass(frozen=True)
class Plan:
    """A frozen description, not a pointer to an editable working tree."""
    snapshot: bytes
    id: str

    @classmethod
    def inputs(cls, frontend, spec, runtime, cap, source=None, logprob_ref=None, workload=None):
        limit = level(cap)
        if not runtime.get("levels"):
            raise Rejected("UNKNOWN_DEPENDENCIES", "no verified execution levels")
        if max(map(level, runtime["levels"])) > limit:
            raise Rejected("LEVEL_EXCEEDED", f"required {runtime['levels']} exceeds {cap}")
        if (source or {}).get("requires_recapture") and not (
                runtime.get("recapture") and runtime.get("capture_targets") and "L2" in runtime["levels"]):
            raise Rejected("CAPTURE_DEPENDENCY", "withdrawal requires a verified graph rebuild")
        tp = frontend["topology"]["tp"]
        scope = ["api", "engine", *[f"worker:{i}" for i in range(tp)]]
        affected = set()
        for item in (runtime["actions"] if runtime.get("kind") == "batch" else [runtime]):
            site = item["site"]
            if item.get("owner") == "mixed":
                affected.update(scope[1:])
            elif site.startswith("api."):
                affected.add("api")
            elif site.startswith("engine.") or site.startswith("scheduler.") or item.get("owner") == "engine":
                affected.add("engine")
            else:
                affected.update(scope[2:])
        targets = [x for x in scope if x in affected]
        if runtime.get("scope") == "frontend_group":
            targets = scope = [f"api:{i}" for i in range(frontend["topology"]["api"])]
        elif runtime.get("scope") == "engine_group":
            topology = frontend["topology"]
            engines = [f"engine:{i}" for i in range(topology["dp"])]
            workers = [f"worker:{i}:{j}" for i in range(topology["dp"])
                       for j in range(tp * topology.get("pcp", 1))]
            scope = [f"api:{i}" for i in range(topology["api"])] + engines + workers
            targets = engines if "engine" in affected else []
            if any(item.startswith("worker:") for item in affected):
                targets = targets + workers
        value = {
            "instance": frontend["instance"], "base_revision": frontend["revision"],
            "spec": spec, "runtime": runtime, "max_level": cap,
            "modify": targets, "fence": scope, "verify": scope,
            "topology": frontend["topology"], "features": frontend["features"],
            "source": source,
            "invalidate_prefix_cache": (runtime.get("scope") != "frontend_group"
                                        and bool(frontend["features"].get("prefix_cache"))),
        }
        if logprob_ref is not None:
            blocker = frontend["features"].get("prompt_scoring_blocker")
            if blocker:
                raise Rejected("UNSUPPORTED", blocker)
            if runtime.get("scope") == "frontend_group":
                raise Rejected("UNSUPPORTED", "teacher forcing requires an engine verification adapter")
            value["logprob_ref"] = logprob_ref
        if workload is not None:
            from .workload import validate
            validate(workload)
            if runtime.get("scope") == "frontend_group" or runtime.get("pair"):
                raise Rejected("UNSUPPORTED", "a custom batch requires a local engine verification endpoint")
            value["workload"] = workload
        return value

    @classmethod
    def create(cls, frontend, spec, runtime, cap, source=None, logprob_ref=None, workload=None):
        value = cls.inputs(frontend, spec, runtime, cap, source, logprob_ref, workload)
        from ..verifier.planning import contract
        try:
            requirements = contract(value)
            if requirements and requirements["mode"] == "LIGHT":
                from ..verifier.planning import actions
                value["runtime"] = actions(runtime)
                requirements = contract(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise Rejected("INVALID_POLICY", str(exc)) from exc
        if requirements:
            value["verification"] = requirements
        snapshot = encode(value)
        return cls(snapshot, hashlib.sha256(snapshot).hexdigest())

    def as_dict(self):
        return {"plan_id": self.id, **json.loads(self.snapshot)}

    def check(self, frontend, cap):
        value = self.as_dict()
        from ..verifier.planning import contract
        if value.get("verification") != contract(value) or digest(json.loads(self.snapshot)) != self.id:
            raise Rejected("STALE_PLAN", "verification policy or plan changed")
        if (value["base_revision"] != frontend["revision"]
                or any(value[k] != frontend[k] for k in ("instance", "topology", "features"))):
            raise Rejected("STALE_PLAN", "engine, revision or deployment changed")
        if max(map(level, value["runtime"]["levels"])) > level(cap):
            raise Rejected("LEVEL_EXCEEDED", "requested limit excludes this plan")
        return value["spec"]

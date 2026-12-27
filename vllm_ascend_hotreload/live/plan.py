"""A change's implementation type and the resources it invalidates are independent."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Plan:
    kind: str
    site: str
    variant: str
    levels: tuple[str, ...]
    actions: tuple[str, ...]
    recapture: bool
    targets: tuple[str, ...] = ()
    capture_targets: tuple[str, ...] = ()

    def to_dict(self):
        result = asdict(self)
        if self.capture_targets:
            result["capture_targets"] = list(self.capture_targets)
        else:
            result.pop("capture_targets")
        if self.targets:
            result["targets"] = list(self.targets)
        else:
            result.pop("targets")
        return result

    def spec(self):
        data = dict(kind=self.kind, site=self.site, variant=self.variant)
        if self.targets:
            data["targets"] = list(self.targets)
        return data


def classify(kind, site, variant, *, in_model, graphs, compiled=False, dispatched=False):
    if kind == "scheduler":
        if site == "scheduler.kv_quota":
            return Plan(kind, site, variant, ("L4",), ("drain", "reserve_blocks", "verify_pool", "verify_outputs"), False)
        if site != "scheduler.limits":
            raise ValueError("unknown scheduler resource")
        return Plan(kind, site, variant, ("L4",), ("drain", "set_limits", "verify_limits"), False)
    if kind not in ("python", "triton", "native"):
        raise ValueError("unknown code kind")
    if kind == "native" and not in_model:
        raise ValueError("kernel requires a model site")
    if dispatched and (kind != "python" or not site.startswith("definitions.") or not in_model):
        raise ValueError("only discovered operator implementations have a dispatcher boundary")
    if in_model and compiled and not dispatched:
        raise ValueError("cannot invalidate a compiled graph safely")
    graph = bool(in_model and graphs)
    level = {"python": "L2" if graph else "L0", "triton": "L1", "native": "L3"}[kind]
    levels = (level, "L2") if graph and level != "L2" else (level,)
    actions = ["drain", {"python": "bind_method", "triton": "warm_and_bind_jit",
                         "native": "verify_abi_and_bind"}[kind]]
    if dispatched:
        actions.insert(1, "verify_dispatch_schema")
        levels = ("L0", "L2") if graph else ("L0",)
    if graph:
        actions += ["retire_graphs", "recapture_plan", "check_replay"]
    actions += ["verify_outputs", "verify_resources", "commit"]
    return Plan(kind, site, variant, levels, tuple(actions), graph)

"""A change's implementation type and the resources it invalidates are independent."""

from dataclasses import asdict, dataclass, replace

from .activation import SAMPLING_PROBES, sampling_probes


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
    decode_layers: int = 0
    capture_owners: tuple[str, ...] = ()
    probe_rows: tuple[int, ...] = ()
    custom_logprobs: bool = False
    sampling_penalties: bool = False
    conditional_dispatch: bool = False

    def definitions(self, targets, live, bundle=None, *, engine=False, thresholds=(), effects=()):
        """Compose one ordered revision across Python, JIT, native and graph resources."""
        if engine and (bundle or self.recapture):
            raise ValueError("scheduler cannot own device resources")
        levels = list(self.levels)
        links = []
        if effects:
            if any(path.startswith("engine.") or kind in ("container", "unresolved") for path, kind, _ in effects):
                links.append("unsupported_trial_state")
            else:
                links.append("check_trial_state")
        if bundle:
            levels = ["L0"]
            if any(m["views"] for m in bundle.get("private_methods", {}).values()):
                links.append("checkpoint_cpu_mirrors")
            if bundle.get("artifacts"):
                links.append("load_extensions")
            links.append("link_revision")
            if bundle["jit"]:
                links.append("rebuild_changed_jit")
                levels.append("L1")
            if bundle.get("artifacts"):
                levels.append("L3")
            if self.recapture:
                levels.append("L2")
        actions = []
        for step in self.actions:
            if step == "bind_method":
                actions.extend(links)
                actions.append("swap_definition")
            elif step == "commit":
                actions.extend(("remove_probes_and_reverify", "commit"))
            elif not (engine and step == "verify_resources"):
                actions.append(step)
        captured = tuple(k for k in targets if self.recapture and k in live and live[k].in_model)
        rows = set()
        probes = set()
        if not engine:
            for n in set(thresholds).union((bundle or {}).get("thresholds", ())):
                rows.update((n - 1, n))
            probes = sampling_probes(live[k] for k in targets if k in live)
            if probes:
                rows.add(3)
        # The dev linker can describe a workspace that only some routes
        # touch, or a shape-dependent tile cap rather than a fixed constexpr.
        conditional = bool(bundle and (bundle.get("owned_state") or any(
            isinstance(value, dict) for site in bundle.get("parameters", {}).values()
            for value in site.values())))
        return replace(self, conditional_dispatch=conditional, actions=tuple(actions), levels=tuple(levels), targets=targets, capture_targets=captured,
                       probe_rows=tuple(sorted(n for n in rows if n > 0)[:8]),
                       **{key: key in probes for key in SAMPLING_PROBES})

    def to_dict(self):
        result = asdict(self)
        for key in SAMPLING_PROBES:
            if not result[key]:
                result.pop(key)
        if not self.conditional_dispatch:
            result.pop("conditional_dispatch")
        if self.probe_rows:
            result["probe_rows"] = list(self.probe_rows)
        else:
            result.pop("probe_rows")
        if not self.decode_layers:
            result.pop("decode_layers")
        if self.capture_owners:
            result["capture_owners"] = list(self.capture_owners)
        else:
            result.pop("capture_owners")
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

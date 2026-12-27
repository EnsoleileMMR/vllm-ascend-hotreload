"""The supported subset of RFC 73184's desired state. Missing fields stay unchanged."""

import re

from .planner import Rejected

LIMITS = {"max_num_active_reqs", "max_num_scheduled_tokens", "long_prefill_token_threshold",
          "kv_allocatable_blocks"}
ALIASES = {"max_num_seqs": "max_num_active_reqs", "max_num_batched_tokens": "max_num_scheduled_tokens"}
TOPOLOGY = {"data_parallel_size": "dp", "tensor_parallel_size": "tp", "pipeline_parallel_size": "pp",
            "enable_expert_parallel": "ep", "prefill_context_parallel_size": "pcp",
            "decode_context_parallel_size": "dcp"}
PHYSICAL_KV = {"kv_cache_dtype", "kv_cache_memory_bytes", "num_gpu_blocks", "gpu_memory_utilization",
               "mamba_ssm_cache_dtype", "kv_offloading_size"}
STARTUP = {"max_model_len", "block_size", "enforce_eager", "enable_prefix_caching", "async_scheduling"}
COLD = {"model", "dtype", "quantization"}
BOOLEANS = {"enable_expert_parallel", "enforce_eager", "enable_prefix_caching", "async_scheduling"}


class SettingsBlocked(Rejected):
    """Report every unavailable transition, ordered independently of requested key order."""

    def __init__(self, blocked):
        order = {"COLD_START_REQUIRED": 0, "REQUIRES_L6": 1, "REQUIRES_L5": 2, "UNSUPPORTED_L4": 3}
        self.blocked = sorted(blocked, key=lambda row: (order[row["code"]], row["setting"]))
        first = self.blocked[0]
        reasons = {
            "COLD_START_REQUIRED": "model identity and weight format require an independent cold deployment",
            "REQUIRES_L6": "process topology requires a new layout or an elastic parallelism adapter",
            "REQUIRES_L5": "startup configuration requires a restart; no warm restart adapter is active",
            "UNSUPPORTED_L4": "a physical KV change requires a pool rebuild adapter or restart",
        }
        super().__init__(first["code"], first["setting"] + " - " + reasons[first["code"]])


def _read_only_change(key, value, settings):
    if key in COLD:
        # Do not expose checkpoint paths, or compare textual paths as weight identities.
        valid(type(value) is str and value, f"invalid setting {key}")
        return "COLD_START_REQUIRED"
    if key in BOOLEANS:
        valid(type(value) is bool, f"expected boolean {key}")
    elif key in {"kv_cache_dtype", "mamba_ssm_cache_dtype"}:
        valid(type(value) is str and value, f"invalid dtype {key}")
    elif key in {"gpu_memory_utilization", "kv_offloading_size"}:
        valid(type(value) in (int, float) and 0 < value < float("inf"), f"invalid size {key}")
        valid(key != "gpu_memory_utilization" or value <= 1, "gpu_memory_utilization must be <= 1")
    else:
        valid(type(value) is int and value > 0, f"expected positive integer {key}")
    if key in settings and settings[key] == value:
        return None
    if key in TOPOLOGY:
        return "REQUIRES_L6"
    return "UNSUPPORTED_L4" if key in PHYSICAL_KV else "REQUIRES_L5"


def unpack(spec):
    return spec["changes"] if spec.get("kind") == "batch" else [spec]


def current(state):
    settings = dict(state.get("startup_limits", {}))
    settings.update(state.get("startup_settings", {}))
    topology = state.get("topology", {})
    settings.update({key: topology[short] for key, short in TOPOLOGY.items() if short in topology})
    active = {}
    for item in state.get("publications", ()):
        for spec in unpack(item["spec"]):
            if spec["kind"] == "scheduler":
                settings.update(spec["limits"])
            else:
                active[spec["site"]] = spec
    return settings, active


def view(state):
    settings, active = current(state)
    code, kernels = [], []
    for site, spec in sorted(active.items()):
        if spec["kind"] == "native":
            kernels.append({"site": site, "package": spec["variant"]})
        else:
            code.append({"kind": spec["kind"], "target": site, "source": spec["variant"]})
            if "targets" in spec:
                code[-1]["targets"] = spec["targets"]
    return {"settings": settings, "code": code, "kernels": kernels}


def valid(value, message):
    if not value:
        raise Rejected("INVALID_SPEC", message)


def native_manifest(desired):
    """A local HC build may nominate exactly one site, ABI and digest. Never a filesystem path."""
    kernels = desired.get("kernels") if isinstance(desired, dict) else None
    if (isinstance(kernels, list) and len(kernels) == 1 and isinstance(kernels[0], dict)
            and set(kernels[0]) == {"site", "package", "abi"} and set(desired) == {"kernels"}):
        kernel = kernels[0]
        source = {"scope": "native_artifact", "site": kernel["site"], "abi": kernel["abi"],
                  "sha256": kernel["package"]}
        return {"kernels": [{"site": kernel["site"], "package": kernel["package"]}]}, source
    return desired, None


def diff(desired, state):
    valid(type(desired) is dict and set(desired) <= {"settings", "code", "kernels"},
          "expected settings, code or kernels")
    settings, active = current(state)
    updates, seen, changes = {}, set(), []
    requested = desired.get("settings", {})
    valid(type(requested) is dict, "settings must be a JSON object")
    blocked = []
    for key, value in requested.items():
        if key in TOPOLOGY or key in STARTUP or key in PHYSICAL_KV or key in COLD:
            code = _read_only_change(key, value, settings)
            if code:
                blocked.append({"setting": key, "code": code, "observed": key in settings})
            continue
        field = ALIASES.get(key, key)
        if field not in LIMITS:
            raise Rejected("UNKNOWN_SETTING", f"{key} has no registered in-place action")
        valid(field not in seen, f"duplicate setting {field}")
        valid(type(value) is int and value >= int(field != "long_prefill_token_threshold"),
              f"invalid limit {key}")
        seen.add(field)
        if settings.get(field) != value:
            updates[field] = value
    if blocked:
        raise SettingsBlocked(blocked)
    for kind in ("code", "kernels"):
        values = desired.get(kind, [])
        valid(type(values) is list, f"{kind} must be an array")
        for entry in values:
            valid(type(entry) is dict, "expected a site record")
            if kind == "code":
                valid(set(entry) - {"targets"} == {"kind", "target", "source"}
                      and entry["kind"] in ("python", "triton", "forward"), "invalid code fields")
                site, variant = entry["target"], entry["source"]
                label = "python" if entry["kind"] == "forward" else entry["kind"]
            else:
                valid(set(entry) == {"site", "package"}, "invalid kernel fields")
                site, variant, label = entry["site"], entry["package"], "native"
            valid(type(site) is str and len(site) <= 512 and re.fullmatch(r"[\w.]+", site), "invalid call site")
            valid(type(variant) is str and re.fullmatch(r"[a-zA-Z0-9_]{1,64}", variant),
                  "use a registered variant or a signed package digest")
            valid(site not in seen, f"duplicate target {site}")
            seen.add(site)
            change = {"kind": label, "site": site, "variant": variant}
            if "targets" in entry:
                from ..live.family import validate_family
                change["targets"] = entry["targets"]
                try:
                    validate_family(change)
                except ValueError as exc:
                    raise Rejected("INVALID_SPEC", str(exc)) from exc
            if active.get(site) != change:
                changes.append(change)
    if "kv_allocatable_blocks" in updates:
        changes.append({"kind": "scheduler", "limits": {"kv_allocatable_blocks": updates.pop("kv_allocatable_blocks")}})
    if updates:
        valid("long_prefill_token_threshold" not in updates or len(updates) == 1,
              "the long-prefill threshold needs an independent scheduler transition")
        changes.append({"kind": "scheduler", "limits": updates})
    valid(len(changes) <= 8, "at most eight transitions per revision")
    if not changes:
        return None
    if len(changes) == 1:
        return changes[0]
    return {"kind": "batch", "changes": changes}

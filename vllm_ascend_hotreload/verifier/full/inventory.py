"""Inventory trusted source roots, recipe availability and the actual live owners separately."""
import ast
from pathlib import Path
import sys

from ...triton_variants import catalog

# These are trusted package registrations. Ignore arbitrary caller-supplied module names.
MODULES = ("vllm_ascend.ops.triton.qwen4_exp.hc", "vllm_ascend.worker.v2.sample.logprob",
           "vllm_ascend.ops.triton.fused_gdn_gating")


def source(root):
    """Read tracked Python kernels without importing a model or initializing an accelerator."""
    root = Path(root).resolve(strict=True)
    found = []
    for prefix in ("vllm_ascend", "vllm"):
        for path in sorted((root/prefix).rglob("*.py")):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            body = path.read_bytes()
            if b"jit" not in body:
                continue
            tree = ast.parse(body, filename=str(path))
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                decorators = [ast.unparse(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list]
                if any(d == "jit" or d.endswith(".jit") for d in decorators):
                    name = ".".join(path.relative_to(root).with_suffix("").parts)
                    found.append({"symbol": name+"."+node.name, "file": path.relative_to(root).as_posix(),
                                  "line": node.lineno, "decorators": decorators})
    return found


def terminals(worker=None):
    """Only resolve known, already imported JIT objects. A loaded module is not a hit."""
    from ...live.kernel_window import _terminal
    from ...triton_live import active_variants
    available, profile = {}, {}
    for module in MODULES:
        mod = sys.modules.get(module)
        if mod is None:
            continue
        if module.endswith(".hc") and hasattr(mod, "get_current_hardware_profile"):
            hw = mod.get_current_hardware_profile()
            capability = getattr(getattr(mod, "HardwareCapability", None), "QWEN4EXP_HC_GATE_MIX_ROW_BLOCK", None)
            if capability is not None:
                profile = {"gate_row_block": bool(hw.supports(capability)),
                           "threshold": hw.qwen4exp_hc_gate_mix_row_block_min_rows}
        for name, value in list(vars(mod).items()):
            if not name.endswith("_kernel") or not callable(getattr(value, "run", None)):
                continue
            kernel = _terminal(value)
            if getattr(getattr(kernel, "fn", None), "__module__", None) == module:
                available[module+"."+name] = value
    routes = {}
    if worker is not None:
        # The Qwen4 CANN TextGatedResidual path can bypass Triton even when
        # the entire HC module was imported into every Worker.
        for _, layer in worker.runner.get_model().named_modules():
            if type(layer).__name__ == "AscendTextGatedResidual":
                value = vars(layer).get("_textgr_enabled", None)
                key = "textgr_cann" if value is True else "textgr_fallback" if value is False else "unresolved"
                routes[key] = routes.get(key, 0) + 1
    return available, {"loaded": sorted(available), "adapters": active_variants(),
                       "hardware": profile, "routes": routes}


def summarize(sources, windows):
    loaded = [set(r["inventory"]["loaded"]) for w in windows for r in w["ranks"]]
    hits = [set.intersection(*(set(row["hits"]) for row in wave["ranks"])) for wave in windows]
    registry = {r.module+"."+k: name for name, r in catalog().items() for k in r.kernels}
    entries = {s["symbol"]: s for s in sources}
    for name in registry:
        if name not in entries:
            entries[name] = {"symbol": name, "file": None}
    return [{**row, "adapter": registry.get(symbol),
             "in_inspected_modules": symbol.rpartition(".")[0] in MODULES,
             "all_loaded": bool(loaded) and all(symbol in rank for rank in loaded),
             "workloads": [w["id"] for w, reached in zip(windows, hits) if symbol in reached]}
            for symbol, row in sorted(entries.items())]


def coverage(rows, windows, trials):
    """A discovered live kernel requires a verified trial on every participating rank."""
    seen, observed = set(), set()
    for window in windows:
        rank_sets = []
        for rank in window["ranks"]:
            loaded = set(rank["inventory"]["loaded"])
            seen.update(loaded)
            rank_sets.append(loaded.intersection(rank["hits"]))
        if not rank_sets or any(item != rank_sets[0] for item in rank_sets):
            raise ValueError("partial-rank kernel coverage in discovery")
        observed.update(rank_sets[0])
    available = {row["symbol"] for row in rows if row["all_loaded"]}
    if not seen <= available or observed != {row["symbol"] for row in rows if row["workloads"]}:
        raise ValueError("inconsistent kernel inventory or workload coverage")
    covered = {}
    registry = catalog()
    for name in sorted(observed):
        bare = name.rsplit(".", 1)[1]
        routes = [site for site, recipe in registry.items()
                  if recipe.module+"."+bare == name and bare in recipe.kernels]
        matches = []
        for case, trial in trials.items():
            targets = trial["targets"]
            # Abbreviated terminal names only have meaning at the exact
            # registered JIT site. No suffix matching across packages.
            if name in targets or (bare in targets and trial.get("site") in routes):
                matches.append(case)
        if not matches:
            raise ValueError("no verified trial for discovered kernel: " + name)
        covered[name] = matches
    return {"verified": covered, "loaded_unreached": sorted(seen-observed)}

"""Session diagnostics from normal control receipts. Never a planning grant."""
import sys
from importlib import metadata
from pathlib import Path
import os


def environment():
    result = {"python": sys.version.split()[0]}
    for name in ("vllm", "vllm-ascend", "torch", "torch_npu", "triton", "triton-ascend"):
        try:
            result[name] = metadata.version(name)
        except Exception:
            result[name] = None
    result["cann"] = None
    for root in (os.getenv("ASCEND_HOME_PATH"), "/usr/local/Ascend/cann/latest",
                 "/usr/local/Ascend/ascend-toolkit/latest"):
        if not root or not Path(root).is_absolute():
            continue
        try:
            for path in Path(root).glob("*-linux/ascend*install.info"):
                if not path.is_file():
                    continue
                with path.open(errors="replace") as stream:
                    for line in stream.read(8192).splitlines():
                        if line.startswith("version="):
                            result["cann"] = line[8:].strip()[:100]
                            return result
        except OSError:
            continue
    return result


def scope(members, revision):
    return revision, tuple((row.get("instance"), row.get("pid")) for row in members)


def observed(result):
    """Record only confirmed routes, not the set of requested levels."""
    if result.get("code") != "TRIAL_RESTORED" or result.get("baseline_restored") is not True:
        return {}
    evidence = result.get("evidence") or {}
    engine = evidence.get("engine") or evidence
    workers = engine.get("workers") or []
    if not workers or not all(w.get("ok") is True for w in workers):
        return {}
    runtime = (result.get("plan") or {}).get("runtime") or {}
    stats = [(w.get("active") or {}).get("stats") or {} for w in workers]
    joint = [s.get("joint") or {} for s in stats]
    proven = {}
    if runtime.get("kind") == "python" and all(s.get("calls") for s in stats):
        proven["python"] = "AVAILABLE"
    if all(any(row.get("launches", {}).values()) for row in joint):
        proven["triton_jit"] = "AVAILABLE"
    if all(row.get("compiled_programs") for row in joint):
        proven["compiled_kernel"] = "PARTIAL"
    if all(row.get("rebuilt_executors") for row in joint):
        proven["executor_rebuild"] = "PARTIAL"
    if all(any(row.get("native", {}).values()) for row in joint):
        proven["native_operator"] = "PARTIAL"
    if runtime.get("recapture") and all((w.get("graph") or {}).get("ready")
            and any(w["graph"].get("replays", {}).values()) for w in workers):
        proven["graph_recapture"] = "AVAILABLE"
    closed = (engine.get("restoration") or {}).get("resource_delta") or {}
    if closed.get("programs_closed") and not closed.get("programs_pending"):
        proven["program_release"] = "PARTIAL"
    return proven


def record(control, members, result):
    current = scope(members, result.get("revision"))
    if getattr(control, "_scope", None) != current or result.get("code") != "TRIAL_RESTORED":
        control._scope, control._observed = current, {}
    try:
        for name, state in observed(result).items():
            control._observed[name] = (state, result["request_id"])
    except (AttributeError, KeyError, TypeError, ValueError):
        # Optional diagnostics must never affect the verified transaction.
        control._observed.clear()


def report(control, members, code, revision):
    if not hasattr(control, "_environment"):
        control._environment = environment()
    current = scope(members, revision)
    seen = getattr(control, "_observed", {})
    if (code not in ("READY", "GROUP_READY") or getattr(control, "_scope", None) != current):
        seen = {}
    states = dict.fromkeys(("python", "triton_jit", "compiled_kernel", "executor_rebuild",
                            "native_operator", "graph_recapture", "program_release"), "UNKNOWN")
    if members and all((m.get("startup_settings") or {}).get("enforce_eager") is True for m in members):
        states["graph_recapture"] = "NOT_APPLICABLE"
    for key, (state, _) in seen.items():
        states[key] = state
    return {"controller_environment": control._environment, "capabilities": states,
            "trial_evidence": {k: v[1] for k, v in seen.items()}}

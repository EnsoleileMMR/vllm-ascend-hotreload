"""Only count real launches in the selected window and stream captures."""
import hashlib
import sys

from ..model import FAIL, INCONCLUSIVE, PASS
from .python import execution


def launch(target, record):
    status, reason = execution(target, record)
    if status != PASS:
        return status, reason
    if record.get("synchronized") is not True:
        return INCONCLUSIVE, "UNCONFIRMED_DEVICE"
    if record.get("mismatches"):
        return FAIL, "PARAMETER_MISMATCH"
    actual = record.get("launches")
    if not actual or record.get("unidentified"):
        return INCONCLUSIVE, "UNIDENTIFIED_JIT"
    seen = 0
    expected = dict(target.parameters)
    for entry in actual:
        if not entry.get("binary") or not entry.get("site") or entry.get("warmup") is not False:
            return INCONCLUSIVE, "INCOMPLETE_LAUNCH"
        if type(entry.get("count")) is not int or entry["count"] <= 0:
            return INCONCLUSIVE, "INVALID_LAUNCH_COUNT"
        params = entry.get("parameters", {})
        if any(type(params.get(k)) is not int or params[k] != v for k, v in expected.items()):
            return FAIL, "PARAMETER_MISMATCH"
        seen += entry["count"]
    if seen != (sum(record["recordings"].values()) if target.graphs else record["delta"]):
        return FAIL, "LAUNCH_COUNT_MISMATCH"
    return PASS, "LAUNCHED"


class Launches:
    """Compress identical launches. Retain neither tensors nor compiled objects."""

    def __init__(self):
        self.events = {}
        self.overflow = False
        self.selected = None
        self.link = None

    def record(self, symbol, kernel, args, kwargs, compiled, capture, *, caller=None, path="jit_run"):
        if kwargs.get("warmup", False):
            return
        binary = getattr(compiled, "hash", None)
        if not isinstance(binary, (str, bytes)) or not binary.strip():
            return
        raw = binary.encode() if isinstance(binary, str) else binary
        key = hashlib.sha256(raw).hexdigest()
        bound = dict(zip(getattr(kernel, "arg_names", ()), args))
        bound.update(kwargs)
        parameters = tuple(sorted((k, v) for k, v in bound.items()
                                  if type(v) is int and (k.isupper() or k.lower().startswith("block"))))
        grid = kwargs.get("grid")
        if isinstance(grid, (tuple, list)) and all(type(v) is int for v in grid):
            grid = tuple(grid)
        else:
            grid = None
        caller_id = None
        if not caller:
            frame = sys._getframe(1)
            for _ in range(16):
                if not frame:
                    break
                module = frame.f_globals.get("__name__", "")
                if module.startswith(("vllm.", "vllm_ascend.")):
                    caller = f"{module}.{frame.f_code.co_name}:{frame.f_lineno}"
                    if self.link and not capture and path == "jit_run":
                        try:
                            caller_id = self.link(frame, symbol, kernel)
                        except Exception:
                            # A missing optional link must never lose the actual dispatch.
                            caller_id = None
                    break
                frame = frame.f_back
            del frame
        tag = (symbol, caller or symbol, capture, key, parameters, grid)
        if self.selected is not None:
            # Only explicit scalar keys. A launch option and the value the compiler
            # retained are different facts; do not substitute the former for the latter.
            wanted = {k.removeprefix("capture.").removeprefix("triton.") for k in self.selected
                      if not k.startswith("arg.")}
            # A bool is a scalar only for an explicitly selected kernel argument.
            # Include its type in the compression key (False == 0 in Python).
            names = getattr(kernel, "arg_names", ())
            source = tuple(sorted((k, bound[k], "keyword" if k in kwargs else "positional",
                                   type(bound[k]).__name__) for k in wanted
                                  if type(bound.get(k)) is int or (type(bound.get(k)) is bool
                                  and k in names and k not in ("num_warps", "num_stages", "warmup"))))
            effective = []
            if wanted & {"num_warps", "num_stages"}:
                meta = getattr(compiled, "metadata", None)
                for k in sorted(wanted & {"num_warps", "num_stages"}):
                    value = meta.get(k) if type(meta) is dict else getattr(meta, k, None)
                    if type(value) is int:
                        effective.append((k, value))
            tag += ((path, source, tuple(effective), caller_id),)
        if tag not in self.events and len(self.events) >= 512:
            self.overflow = True
            return
        self.events[tag] = self.events.get(tag, 0) + 1

    def export(self):
        result = []
        for (symbol, site, capture, binary, params, grid, *extra), n in self.events.items():
            event = dict(symbol=symbol, site=site, capture=capture, binary=binary, parameters=dict(params),
                         grid=list(grid) if grid else None, warmup=False, count=n)
            if extra:
                path, actual, effective, caller_id = extra[0]
                if caller_id:
                    event["caller_id"] = caller_id
                event["parameters"].update({k: v for k, v, _, _ in actual})
                event.update(path=path, parameter_sources={k: src for k, _, src, _ in actual},
                             compiled_options=dict(effective))
            result.append(event)
        return result


def obligations(proposal, stats):
    joint = stats.get("joint")
    if not joint:
        names = [stats["edited_symbol"]] if stats.get("edited_symbol") else stats["required_launches"]
        if not names:
            raise ValueError("no declared terminal kernels")
        for name in names:
            yield name, "triton", (proposal["recapture"] and not proposal.get("decode_layers")), (
                stats["expected_parameters"].get(name, {}))
        return
    for label, kind in (("helpers", "helper"), ("launches", "triton")):
        for name in joint[label]:
            yield name, kind, name in joint["in_graph"], joint["expected_parameters"].get(name, {})


def observe(target, proposal, stats, base, row):
    joint = "joint" in stats
    current, previous = (stats["joint"], base["joint"]) if joint else (stats, base)
    name = target.name
    label = "helpers" if target.kind == "helper" else "launches"
    observed = {"delta": current[label].get(name, 0) - previous[label].get(name, 0),
                "retired": current.get("retired_calls")}
    if target.graphs:
        if joint:
            observed["recordings"] = {k: v.get(name, 0) for k, v in current["recordings"].items()}
        else:
            observed["recordings"] = {k: v.get(name, 0) for k, v in row["member_recordings"].items()}
    if target.kind == "helper":
        return observed
    observed["unidentified"] = current.get("unidentified", current.get("unidentified_jit_launches"))
    observed["mismatches"] = current.get("parameter_misses", 0)
    events = []
    for event in current["observations"]:
        if event["symbol"] != name or event["capture"] != bool(target.graphs):
            continue
        count = event["count"]
        if not target.graphs:
            for old in previous["observations"]:
                if {**event, "count": old["count"]} == old:
                    count -= old["count"]
                    break
        if count:
            events.append({**event, "count": count})
    observed["launches"] = events
    return observed


def specialization(event):
    from ..model import digest
    return digest([event["binary"], event["parameters"], event.get("grid")])

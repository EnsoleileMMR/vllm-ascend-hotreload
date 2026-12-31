"""V3 named observations. Pure, shared CLI/SDK/wire grammar, no runtime imports."""
import re

from ...contracts.wire import valid_id
from ...contracts.messages import require

KERNEL = {"triton.launch", "triton.params", "triton.artifact", "triton.retired"}
ENUMS = {
    "graph": ("inventory", "binding", "capture", "replay", "route"),
    "output": ("tokens", "logits"),
    "performance": ("wave", "reload", "pause"),
    "recovery": ("binding", "state", "graph"),
}
EXECUTION = ("entry", "coverage", "retired")
FLAGS = ("binding", "resources")
NAMES = (*FLAGS, "execution", "parameters", *ENUMS)
VIEW = 1
FIELDS = re.compile(r"(?:(?:arg|triton)\.|capture\.(?:triton\.)?)?[A-Za-z_][A-Za-z0-9_]{0,95}")


def features():
    return {"verify_selectors": list(NAMES), "view_version": VIEW, "answer_version": 1,
            "recorded_parameters": True, "base_triton": True, "base_graph_window": True, "rollback_reference": True,
            "requested_coverage": True, "triton_argument_types": ["int", "bool"],
            "compact_record": True, "graph_context": True,
            "execution": list(EXECUTION), **{k: list(v) for k, v in ENUMS.items()},
            "sources": ["direct", "base", "capture"], "max_fields": 32,
            "max_logit_bytes": 262144, "inference": "explicit_only",
            "launch_attribution": "HOST_DISPATCH", "resolve_hints": True}


def _items(name, value):
    if isinstance(value, str):
        value = value.split(",")
    require(isinstance(value, (tuple, list)) and 0 < len(value) <= 32
            and all(type(x) is str and x.strip() for x in value), "invalid " + name)
    return list(dict.fromkeys(x.strip() for x in value))


def pack(op, options):
    """Keep legacy calls byte-compatible. Never reinterpret a low-level check."""
    args = {k: v for k, v in options.items() if v is not None}
    if op == "recorded" and "checks" not in args:
        if "parameters" in args:
            args["parameters"] = _items("parameters", args["parameters"])
        return op, dict(args, view_version=VIEW)
    if op not in ("arm", "collect"):
        return op, args
    selected = {}
    for name in NAMES:
        value = args.pop(name, None)
        if value is None or value is False and name in (*FLAGS, "execution"):
            continue
        if name in FLAGS:
            require(value is True, "expected boolean " + name)
        elif name == "execution":
            value = "entry" if value is True else value
        else:
            value = _items(name, value)
        selected[name] = value
    if not selected:
        return op, args
    require(not args.keys() & {"checks", "selection", "view_version"}, "do not mix selection and checks")
    if "from_request" in args and op == "collect":
        op = "receipt"
    return op, dict(args, selection=selected, view_version=VIEW)


def _validate(op, data):
    s = data.get("selection")
    require(type(data.get("view_version")) is int and data["view_version"] == VIEW
            and type(s) is dict and s and s.keys() <= set(NAMES) and "checks" not in data,
            "invalid selector view")
    for name, value in s.items():
        if name in FLAGS:
            require(value is True, "invalid flag")
        elif name == "execution":
            require(value in EXECUTION, "invalid execution")
        else:
            require(type(value) is list and _items(name, value) == value, "invalid " + name)
            if name == "parameters":
                require(all(FIELDS.fullmatch(k) and not k.startswith("arg._") for k in value),
                        "invalid parameter key")
            else:
                require(set(value) <= set(ENUMS[name]), "unknown " + name)
    if op == "receipt":
        require(valid_id(data.get("from_request")) and data["from_request"] not in (".", "..")
                and s.keys() <= {"performance", "recovery"} and "wave" not in s.get("performance", ()),
                "only completed management receipts can be projected")
    else:
        require("recovery" not in s and set(s.get("performance", ())) <= {"wave"},
                "receipt queries require from_request")
    return s


def parameters(selection, source="direct"):
    """Separate launch-time arguments from previously recorded graph facts."""
    direct, capture, arguments = [], [], []
    for field in selection.get("parameters", ()):
        if field.startswith("arg."):
            arguments.append(field[4:])
        elif field.startswith("capture.") or source == "capture":
            capture.append(field.removeprefix("capture."))
        else:
            direct.append(field)
    return direct, capture, arguments


def expand(op, data):
    """Materialize the minimal set of existing probes on the trusted side only."""
    s = _validate(op, data)
    if op == "receipt":
        return data
    graph = set(s.get("graph", ()))
    source = data.get("source", "capture" if op == "arm" else "direct")
    direct, captured, args = parameters(s, source)
    if op == "arm":
        require(s.keys() <= {"parameters", "graph"} and graph <= {"capture"} and not args,
                "arm only observes rebuilding graphs and their kernel fields")
    if source == "base":
        require(s.get("execution") != "retired", "base has no retired implementation")
        if captured or graph:
            # This source selects the *direct* entries only. The graph witness is
            # still pinned to the current program by captures_for, never by name.
            require(op == "collect" and data.get("objects") and
                    (direct or args or s.get("execution") or s.get("binding")),
                    "combine graph facts only with an explicit live base observation")
    if "descriptors" in data:
        require(graph or captured, "descriptor requires a graph selection")
    checks = {k for k in FLAGS if k in s}
    if graph & {"inventory", "binding"}:
        checks.add("graph.binding")
    if "capture" in graph:
        checks.add("graph.capture")
    if graph & {"replay", "route"}:
        checks.add("graph.replay")
    if args or s.get("execution") in ("entry", "coverage"):
        checks.add("python.execution")
    if s.get("execution") == "entry":
        checks.add("triton.launch")
    if s.get("execution") == "retired":
        checks.add("triton.retired")
    if "performance" in s:
        checks.add("timing")
    checks.update("output." + x for x in s.get("output", ()))

    def kernel(fields):
        return {"triton.artifact" if k == "artifact" else "triton.params" for k in fields}

    checks.update(kernel(direct))
    capture = kernel(captured)
    return dict(data, checks=sorted(checks | capture), _capture=sorted(capture),
                _capture_only=sorted(capture - checks))


def unique(names, kind):
    if len(names) > 1:
        require(False, "select --object for " + kind + ": " + ", ".join(sorted(names)[:6])[:230],
                "AMBIGUOUS_TARGET")


def scope(data, workers, captures):
    """Use the open-window inventory, never re-resolve or issue a second RPC."""
    if not data.get("selection"):
        return
    direct, captured, args = parameters(data["selection"], data.get("source"))
    py, kernels, recorded = set(), set(), set()
    descriptors = 0
    for i, worker in enumerate(workers):
        if data.get("ranks") and i not in data["ranks"]:
            continue
        descriptors += len(data.get("descriptors") or worker.get("graph", {}).get("entries", {}))
        for slot in worker["active_slots"]:
            spec = slot["scope"]
            kernels.update(spec["parameters"])
            py.update(set(spec["required"]) - spec["parameters"].keys())
        if i < len(captures):
            rec = captures[i] or {}
            recorded.update(rec.get("proof", {}).get("expected_parameters", {}))
    count = len(data.get("objects") or py | kernels | recorded) or 1
    rank_count = len(data.get("ranks") or workers)
    estimated = rank_count * count * max(len(direct) + len(args), 1)
    if captured or "capture" in data["selection"].get("graph", ()):
        estimated += descriptors * count * max(1, len(captured))
    require(estimated <= 16384, "reduce parameter or capture scope", "BUDGET_EXCEEDED")
    if data.get("objects"):
        return
    if args:
        unique(py, "Python")
    if direct:
        unique(kernels, "Triton")
    if captured:
        unique(recorded or kernels, "capture")


def aliases(data, plan):
    """Expand a frozen Python source symbol to the enrolled receiver slots."""
    source = plan.get("source") or {}
    declared = {m["module"] + "." + m["qualname"]: m["receivers"]
                for m in source.get("definitions", ()) if m.get("receivers")}
    names = list(dict.fromkeys(site for key in data["objects"] for site in declared.get(key, (key,))))
    require(len(names) <= 512, "reduce receiver scope", "BUDGET_EXCEEDED")
    return dict(data, objects=names)

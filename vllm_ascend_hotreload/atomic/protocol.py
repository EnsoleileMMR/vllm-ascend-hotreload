"""Pure wire validation. No Worker, model, or accelerator imports."""
from math import isfinite

from ..managed.receipts import valid_id
from vllm_ascend_hotreload.tools import protocol as v2
from . import diagnostics, selection

SCHEMA = "hr.agent/3"
Invalid, require = v2.Invalid, v2.require
READ = v2.READ | {"checkpoint.list", "checkpoint.info", "checkpoint.startup", "receipt"}
DECISIONS = {"commit", "abort", "rollback.execute", "checkpoint.restore"}
TICKET_TARGET = {"apply": "plan_id", "abort": "tx_id", "rollback": "point_id", "restore": "checkpoint_id"}
STATIC = {"binding", "python.binding", "triton.binding", "graph.binding", "graph.capture",
          "ranks", "resources", "cleanup"}
KERNEL = {"triton.launch", "triton.params", "triton.artifact", "triton.retired"}
DYNAMIC = KERNEL | {"python.execution", "graph.replay", "output.tokens", "output.logits", "timing"}
SELECT = {"checks", "objects", "descriptors", "ranks"}
OPTIONS = {
    "diff": {"spec"}, "resolve": {"diff_id", "max_level", "hints"},
    "apply": {"plan_id", "lease_ms", "observe_id"}, "abort": {"tx_id", "observe_id"},
    "commit": {"tx_id", "dry_run"}, "status": {"tx_id", "receipt_id"},
    "collect": SELECT | {"tx_id", "inputs", "baseline_id", "source", "positions", "vocab_ids", "max_bytes",
                         "selection", "view_version", "reuse"},
    "arm": SELECT | {"plan_id", "tx_id", "point_id", "checkpoint_id", "on", "source", "selection", "view_version"},
    "receipt": {"from_request", "selection", "view_version"},
    "baseline": {"plan_id", "inputs", "reuse", "positions", "vocab_ids", "max_bytes"},
    "import_reference": {"checkpoint_id", "reference_id"},
    "last": set(), "recorded": SELECT | {"evidence_id", "compare_to", "view_version", "parameters", "compact"},
    "rollback.status": set(), "rollback.info": set(), "rollback.preflight": {"parent_id", "point_id"},
    "rollback.execute": {"parent_id", "point_id", "observe_id"},
    "checkpoint.list": set(), "checkpoint.info": {"name", "checkpoint_id"},
    "checkpoint.create": {"name", "reference_id"},
    "checkpoint.update": {"name", "reference_id", "if_current", "keep_old"},
    "checkpoint.release": {"name", "checkpoint_id", "if_current", "dry_run"},
    "checkpoint.restore": {"name", "checkpoint_id", "if_current", "mode", "dry_run", "observe_id"},
    "checkpoint.startup": {"checkpoint_id"},
}
REQUIRED = {**v2.REQUIRED, "baseline": {"inputs"}, "import_reference": {"checkpoint_id", "reference_id"},
            "checkpoint.create": {"name"}, "checkpoint.update": {"name", "if_current"},
            "checkpoint.startup": {"checkpoint_id"}}
OK = v2.SUCCEEDED | {"OBSERVER_ARMED", "REFERENCE_IMPORTED", "CHECKPOINT_CREATED", "CHECKPOINT_UPDATED",
                     "CHECKPOINT_INFO", "CHECKPOINT_LIST", "CHECKPOINT_RESTORED", "CHECKPOINT_RELEASED",
                     "ONLINE_READY", "STARTUP_SPEC", "RELEASED"}


def owned(op, data):
    if op == "resolve" and data.get("hints") is True:
        return True
    return op in {"apply", "commit", "abort", "arm", "rollback.execute", "checkpoint.restore"} or (
        op == "collect" and "tx_id" in data)


def result(op, code, **fields):
    row = v2.result(op, code, **fields)
    row["schema"] = SCHEMA
    if code in OK and code not in v2.SUCCEEDED:
        row.update(errors=fields.get("errors", []), complete=fields.get("complete", True))
    return row


def exit_code(row):
    return 0 if row.get("code") in OK else v2.exit_code(row)


def _ids(values, *, numbers=False):
    require(type(values) is list and 0 < len(values) <= 512, "expected a bounded selection")
    if numbers:
        require(all(type(x) is int and 0 <= x < 2**31 for x in values), "invalid index")
    else:
        require(all(type(x) is str and 0 < len(x) <= 1024 for x in values), "invalid object")
    require(len(values) == len(set(values)), "duplicate selection")


def inputs(value):
    require(type(value) is dict and value.keys() == {"schema", "sampling", "waves"}
            and value["schema"] in ("hr.input/1", "hr.input/2"), "invalid input")
    rows = value["waves"]
    require(type(rows) is list and 1 <= len(rows) <= 64, "invalid wave count")
    if value["schema"] == "hr.input/1":
        diagnostics.check_bytes(value)
        return v2.validate_inputs(value)
    p = value["sampling"]
    require(type(p) is dict and {"temperature", "ignore_eos"} <= p.keys() <= {
        "temperature", "ignore_eos", "seed", "top_p", "top_k"}, "invalid sampling")
    require(type(p["temperature"]) in (int, float) and isfinite(p["temperature"])
            and p["temperature"] == 0 and p.get("top_p", 1) == 1 and p.get("top_k", -1) == -1,
            "shared execution does not isolate stochastic state", "UNSUPPORTED_SAMPLING")
    require(type(p["ignore_eos"]) is bool and type(p.get("seed", 0)) is int
            and 0 <= p.get("seed", 0) < 2**31, "invalid seed or eos mode")
    for row in rows:
        require(type(row) is dict and {"prompts", "count"} <= row.keys() <= {"prompts", "count", "id"}
                and valid_id(row.get("id", "wave")) and type(row["count"]) is int and 1 <= row["count"] <= 128
                and type(row["prompts"]) is list and row["prompts"]
                and all(type(seq) is list and seq and all(type(t) is int and t >= 0 for t in seq)
                        for seq in row["prompts"]), "invalid wave")
    diagnostics.check_bytes(value)


def validate(op, data):
    require(type(op) is str and op in OPTIONS and type(data) is dict, "unknown action", "UNSUPPORTED_PROTOCOL")
    common = {"expected_revision", "instance", "detail"}
    if op not in READ:
        require(valid_id(data.get("request_id")), "missing request_id")
        common.add("request_id")
    require(REQUIRED.get(op, set()) <= data.keys() <= OPTIONS[op] | common, "invalid fields for " + op)
    for k, v in data.items():
        if k.endswith("_id") or k in {"instance", "name", "if_current"}:
            require(valid_id(v) and v not in (".", ".."), "invalid " + k)
        if k in ("reuse", "dry_run", "detail", "keep_old", "hints"):
            require(type(v) is bool, "expected boolean " + k)
        if k in SELECT | {"positions", "vocab_ids"}:
            _ids(v, numbers=k in {"ranks", "positions", "vocab_ids"})
    rev = data.get("expected_revision", 0)
    require(type(rev) is int and rev >= 0, "invalid revision")
    require(data.get("max_level", "L2") in ("L0", "L1", "L2"), "invalid level")
    require(data.get("mode", "online") == "online", "only explicit online restore is supported")
    require(not (op == "status" and "tx_id" in data and "receipt_id" in data), "ambiguous status")
    if "spec" in data:
        require(type(data["spec"]) is dict and data["spec"], "invalid spec")
    lease = data.get("lease_ms", 5000)
    require(type(lease) is int and 100 <= lease <= 10000, "invalid lease")
    if "inputs" in data:
        inputs(data["inputs"])
    if op in {"checkpoint.info", "checkpoint.release", "checkpoint.restore"}:
        require(("name" in data) != ("checkpoint_id" in data), "select a single name or ID")
        require(not (data.get("dry_run") and "observe_id" in data), "a preflight cannot consume a ticket")
        if op != "checkpoint.info":
            require(("name" in data) == ("if_current" in data), "named mutation requires if_current")
    if op == "receipt":
        selection.expand(op, data)
        return
    if "compact" in data:
        require("view_version" in data and type(data["compact"]) is bool and not (
            data["compact"] and data.get("detail")), "compact requires a named record without detail")
    if "parameters" in data:
        require(op == "recorded" and "view_version" in data and "compare_to" in data,
                "field comparison requires two named reports")
        selection.expand("recorded", dict(view_version=data["view_version"],
                                          selection={"parameters": data["parameters"]}))
    if op == "recorded" and "view_version" in data:
        require(type(data["view_version"]) is int and data["view_version"] == selection.VIEW
                and "checks" not in data and valid_id(data.get("compare_to", "none"))
                and data.get("compare_to") not in (".", ".."), "invalid record view")
        return
    require("compare_to" not in data, "compare_to requires an unfiltered record view")
    if "selection" in data or "view_version" in data:
        data = selection.expand(op, data)
    if op in {"arm", "collect", "recorded"}:
        checks = set(data.get("checks", ()))
        require(checks, "select at least one check", "CHECKS_REQUIRED")
        require(checks <= STATIC | DYNAMIC, "unknown observation")
        require("objects" not in data or checks - {"resources", "cleanup", "ranks", "timing",
                "output.tokens", "output.logits"}, "object check required")
        source = data.get("source", "capture" if op == "arm" else "direct")
        require(source in ("capture", "direct", "base"), "unsupported source")
        if source == "base":
            require(op == "collect" and "tx_id" not in data and data.get("objects")
                    and checks & {"python.execution", "python.binding", "binding", "triton.binding",
                                  "triton.params", "triton.artifact", "triton.launch"}
                    and not checks & {"triton.retired", "graph.capture", "graph.replay", "graph.binding"}
                    and (data.get("selection") or not checks & (KERNEL | {"triton.binding"})),
                    "base observations require explicit enrolled Worker targets")
        if source == "capture":
            require(checks <= STATIC | {"triton.params", "triton.artifact"} and checks & (KERNEL | {"graph.capture"}),
                    "invalid capture selection")
        if op == "arm":
            require(type(data.get("on", "apply")) is str, "invalid observation operation")
            key = TICKET_TARGET.get(data.get("on", "apply"))
            require(source == "capture" and checks <= {"graph.capture", "triton.params", "triton.artifact"}
                    and data.keys() & set(TICKET_TARGET.values()) == {key}, "invalid arm target")
        elif op == "collect":
            if "reuse" in data:
                require(data.get("selection") and "tx_id" not in data and "baseline_id" in data,
                        "restored reference requires a stable named output comparison")
            dynamic = (checks & DYNAMIC) - set(data.get("_capture_only", ()))
            require((source != "capture" and bool(dynamic)) == ("inputs" in data),
                    "dynamic checks need explicit inputs, static observations do not")
            require("baseline_id" not in data or checks & {"output.tokens", "output.logits"},
                    "comparison requires output")
    numeric = op == "baseline" and "positions" in data or "output.logits" in data.get("checks", ()) and op == "collect"
    if numeric or data.keys() & {"positions", "vocab_ids", "max_bytes"}:
        limit = data.get("max_bytes", 65536)
        require(numeric and "positions" in data and "vocab_ids" in data and type(limit) is int
                and 0 < limit <= 1048576, "select bounded logit positions and vocabulary IDs")

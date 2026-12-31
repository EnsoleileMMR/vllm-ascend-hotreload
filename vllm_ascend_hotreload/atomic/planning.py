"""Worktree to structural contract. Only the current and parent own source bytes."""
from collections import OrderedDict
from time import perf_counter_ns

from ..managed import definition_plan
from ..managed.planner import Plan, digest, Rejected
from ..managed.tools import _freeze
from .protocol import require, result


class Book:
    def __init__(self):
        self.diffs = OrderedDict()
        self.plans = OrderedDict()
        self.current = self.parent = self.pending = None
        self.undone = None

    def pin(self, store, record):
        key = digest(record)
        store[key] = record
        while len(store) > 128:
            store.popitem(last=False)
        return key

    def source(self, state):
        if self.current:
            plan = self.current["plan"]
            if plan.get("source"):
                lineage = state.get("active_lineage")
                require(lineage and lineage[-1] == plan["spec"]["variant"],
                        "source is no longer current", "STALE_REVISION")
                return dict(plan, _live_lineage=lineage)
        return None


async def freeze(ctl, cost):
    start = perf_counter_ns()
    snapshot = await _freeze(ctl)
    cost["freeze_ns"] = perf_counter_ns() - start
    return snapshot


def rolled_back(book, revision):
    """Remember only the last changed paths and content IDs. Never read or write the checkout."""
    removed = book.current["plan"].get("source") if book.current else None
    restored = book.parent["plan"].get("source") if book.parent else None
    before = {v["path"]: v for v in (removed or {}).get("files", ())}
    after = {v["path"]: v for v in (restored or {}).get("files", ())}
    changes = {}
    for path in sorted(before.keys() | after.keys()):
        base = (before.get(path) or after[path])["base"]
        a, b = (table[path]["target"] if path in table else base for table in (before, after))
        if a != b:
            changes[path] = (base, a, b)
    book.undone = revision, changes
    return dict(action="PRESERVED", checked=False, affected_paths=list(changes), inspect="diff")


def _workspace(book, state, files):
    if not book.undone or book.undone[0] != state["revision"]:
        return {}
    items = []
    for path, (base, removed, restored) in book.undone[1].items():
        current = files[path]["target"] if path in files else base
        status = ("ALIGNED" if current == restored else
                  "REAPPLY_RISK" if current == removed else "EDITED_SINCE")
        items.append(dict(path=path, status=status, workspace=current, restored=restored, removed=removed))
    return {"workspace": dict(action="PRESERVED", checked=bool(items), scope="rollback_paths",
                              status="CHECKED" if items else "UNKNOWN", paths=items)}


async def diff(ctl, state, data):
    book = ctl.atomic
    cost = dict(freeze_ns=0, requests=0, extra_requests=0)
    extra = {}
    if "spec" in data:
        meta = {"spec": data["spec"]}
        changes = [{"spec_digest": digest(data["spec"])}]
    else:
        snapshot = await freeze(ctl, cost)
        active = book.source(state)
        old = {v["path"]: v for v in (active or {}).get("source", {}).get("files", ())}
        new = {v["path"]: v for v in snapshot.report()["files"]}
        extra = _workspace(book, state, new)
        changes = [dict(path=p, previous=old[p]["target"] if p in old else new[p]["base"],
                        target=new[p]["target"] if p in new else old[p]["base"])
                   for p in sorted(old.keys() | new.keys()) if old.get(p) != new.get(p)]
        if not changes:
            return result("diff", "NO_CHANGE", changes=[], cost=cost, **extra)
        meta = {"snapshot": snapshot.id}
    key = book.pin(book.diffs, dict(instance=state["instance"], revision=state["revision"], **meta))
    return result("diff", "DIFF_READY", diff_id=key, changes=changes, cost=cost, **meta, **extra)


def pinned(store, state, key):
    item = store.get(key)
    require(item and digest(item) == key and item["instance"] == state["instance"]
            and item.get("base_revision", item.get("revision")) == state["revision"],
            "unknown or outdated plan", "STALE_PLAN")
    return item


async def prepare(ctl, path, state, change, level, delivery, *, frozen=None, restoring=False, cost=None):
    # Keep observations outside the signed, reproducible plan.
    if cost is None:
        cost = {}
    cost.update(freeze_ns=0, source_targets_ns=0)
    prior = ctl.atomic.source(state)
    if "snapshot" in change:
        if frozen is None:
            frozen = await freeze(ctl, cost)
        require(frozen.id == change["snapshot"], "source changed after diff", "STALE_WORKSPACE")

        async def lookup(identity):
            start = perf_counter_ns()
            targets = await ctl.request(path, state, "source_targets", identity)
            cost["source_targets_ns"] += perf_counter_ns() - start
            return targets

        proposal = await definition_plan.resolve(ctl.workspace,
            {"worktree": str(ctl.workspace.root), "auto_resolve": True, "atomic": True},
            state["revision"], lookup, current=prior, frozen=frozen, delivery=delivery,
            reconcile=restoring or bool(prior and prior["source"].get("reconciled")))
        if proposal["code"] != "OK":
            raise Rejected(proposal["code"], str(proposal.get("reason", "unsupported update")))
        spec, source = proposal["spec"], proposal["source"]
    else:
        spec, source = change["spec"], None
        require(spec.get("kind") == "python" and type(spec.get("site")) is str
                and spec.keys() == {"kind", "site", "variant"} and not spec["site"].startswith(
                ("definitions.", "engine.", "api.", "scheduler.", "sample.token_ranks", "sample.log_softmax")),
                "use a complete Python/Triton worktree for definition changes", "UNSUPPORTED")
    require(not ctl.atomic.current or source and prior, "overlapping independent publication", "UNSUPPORTED")
    start = perf_counter_ns()
    runtime = await ctl.request(path, state, "plan", spec)
    cost["runtime_plan_ns"] = perf_counter_ns() - start
    require(runtime["code"] == "OK", runtime.get("reason", "planning refused"), runtime["code"])
    body = runtime["plan"]
    plan = Plan.inputs(state, spec, body, level, source=source)
    plan.pop("verify", None)
    require(set(body["levels"]) <= {"L0", "L1", "L2"} and spec["kind"] == "python"
            and all(target.startswith("worker:") for target in plan["modify"])
            and not (source or {}).get("artifacts"), "only managed Worker Python/Triton changes", "UNSUPPORTED")
    actions = set(body["actions"])
    require("unsupported_trial_state" not in actions, "irreversible state", "UNSUPPORTED_STATE")
    if actions & {"checkpoint_cpu_mirrors", "check_trial_state"}:
        require(state["topology"]["tp"] == 1 and tuple(body["levels"]) == ("L0",) and not state["publications"],
                "protected scratch requires startup eager TP1", "UNSUPPORTED_STATE")
    if prior:
        require(not set(prior["runtime"]["actions"]) & {"checkpoint_cpu_mirrors", "check_trial_state"},
                "cannot supersede a protected data owner", "UNSUPPORTED_STATE")
    return plan, frozen


async def resolve(ctl, path, state, data, transfer):
    book = ctl.atomic
    diff_id = data["diff_id"]
    change = pinned(book.diffs, state, diff_id)
    cost = dict(requests=0, extra_requests=0)
    plan, frozen = await prepare(ctl, path, state, change, data.get("max_level", "L2"), transfer, cost=cost)
    layout = await ctl.request(path, state, "v3.layout", {"recapture": plan["runtime"]["recapture"]})
    require(layout["code"] == "LAYOUT", "live layout unavailable", layout["code"])
    key = book.pin(book.plans, plan)
    source = plan.get("source") or {}
    objects = sorted(set(plan["spec"].get("targets") or [plan["spec"]["site"]]) |
                     set(source.get("launches", ())) |
                     {v["symbol"] for v in source.get("changes", []) if v["kind"] == "python"})
    actions = [a for a in plan["runtime"]["actions"] if a not in
               ("verify_outputs", "check_replay", "remove_probes_and_reverify", "verify_execution_and_tokens")]
    # Preserve the original worker contract internally for prepare comparisons. Do
    # not advertise V2-only probe or canary steps as actions in a V3 transaction.
    public = dict(plan, runtime=dict(plan["runtime"], actions=actions))
    from . import readonly
    extra = {}
    if data.get("hints"):
        extra["hints"] = readonly.hints(ctl, plan, layout, objects, data["owner"])
        if frozen is not None and source:
            from ..live.python_points import preview
            extra["coverage_hints"] = preview(source, frozen, (book.current or {}).get("snapshot"))
    else:
        readonly.discard(ctl, key)
    return result("resolve", "PLANNED", plan_id=key, diff_id=diff_id, plan=public, layout=layout,
                  levels=plan["runtime"]["levels"], objects=objects, actions=actions, cost=cost, **extra)

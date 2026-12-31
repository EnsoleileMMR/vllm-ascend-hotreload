"""One explicitly selected LIGHT observation, scoped to an existing in-memory subject."""
from collections import OrderedDict
from time import monotonic, perf_counter_ns, time_ns
from uuid import uuid4

from . import active, archive, baseline, light, observations, workloads
from .model import digest
from ..live import transaction as tx, definition_history
from vllm_ascend_hotreload.tools.protocol import require, Invalid


class Store:
    """Small immutable reports only. Neither LRU owns the actual parent credential."""
    report_limit = 64
    byte_limit = 8 * 1024**2

    def __init__(self):
        self.samples = OrderedDict()
        self.reports = OrderedDict()
        self.latest = None
        self.published_sample = None

    def save(self, c, report):
        key = report.setdefault("evidence_id", uuid4().hex)
        report["time_ns"] = time_ns()
        rec = archive.Record.seal(report)
        self.reports[key] = rec
        size = sum(len(r.data) for r in self.reports.values())
        while len(self.reports) > self.report_limit or (len(self.reports) > 1 and size > self.byte_limit):
            count = len(self.reports)
            old, removed = self.reports.popitem(last=False)
            self.evicted(old, "REPORT_LIMIT" if count > self.report_limit else "BYTE_LIMIT")
            size -= len(removed.data)
        self.latest = (c.light_archive.recent, rec)
        return rec.read()

    def evicted(self, key, reason):
        """V3 can retain a bounded reason without extending the report lifetime."""

    def reference(self, key):
        rec = self.samples.get(key)
        if rec is None:
            raise Invalid("unknown baseline", "NO_BASELINE")
        value = rec.read()
        require(value["id"] == key and value["expires"] >= monotonic(),
                "expired baseline", "STALE_EVIDENCE")
        return value

    def remember(self, c, slot, engine):
        # A pending publication has no authority until the controller has
        # durably released it. Only retain references to immutable evidence.
        self.published_sample = archive.Record.seal(dict(
            tx=slot.tx_id, expires=slot.baseline["expires"], reference=digest(slot.baseline["inputs"]),
            sample=digest(engine["before"]), proof=engine["verification"]["proof_id"],
            current=c.light_archive.pair[0].checksum))

    def pin(self, c, plan_id, settings, groups, inputs, sample, *, prior=None):
        key = uuid4().hex
        entry = dict(id=key, deployment=archive.deployment(c), subject=archive.version(c), plan_id=plan_id,
                     stamp=baseline.stamp(c, groups, settings), inputs=inputs, actual=sample,
                     expires=prior["expires"] if prior else monotonic()+600)
        if prior:
            entry["source_tx"] = prior["tx"]
        self.samples[key] = archive.Record.seal(entry)
        while len(self.samples) > 32:
            self.samples.popitem(last=False)
        return key


def store(c):
    if not hasattr(c, "_tool_evidence"):
        c._tool_evidence = Store()
    return c._tool_evidence


def content(c):
    return c.active_digest if c.active_digest != "base" else c.engine_code.active_digest


def last(c, detail=False):
    book = getattr(c, "_tool_evidence", None)
    if not book or not book.latest or book.latest[0] is not c.light_archive.recent:
        return active.last(c, detail=detail)
    try:
        report = book.latest[1].read()
    except (ValueError, AttributeError, TypeError):
        return {"code": "REPORT_UNREADABLE"}
    known = not c.quarantined and not c.lock.locked()
    current = archive.version(c) if known else None
    matches = current == report["active"] if known else None
    if not detail:
        report.pop("raw", None)
    return dict(code="LAST_REPORT", report=report, current=current, active_matches=matches,
                current_known=known, tested_matches=bool(matches and report["tested"] == content(c)) if known else None)


def recorded(c, data, slot):
    records = getattr(c, "_tool_evidence", None)
    rec = records.reports.get(data["evidence_id"]) if records else None
    require(rec is not None, "unknown observation", "EVIDENCE_MISSING")
    item = rec.read()
    checks, objects = set(data["checks"]), set(data.get("objects", ()))
    descriptors = set(data.get("descriptors", ()))
    rows = [r for r in item["observations"] if r["check"] in checks
            and (not objects or r.get("object") in objects or "object" not in r)
            and (not descriptors or "descriptor" not in r or r["descriptor"] in descriptors)]
    missing = [m for m in item["missing"] if m.get("check") in checks
               and (not objects or "object" not in m or m["object"] in objects)
               and (not descriptors or "descriptor" not in m or m["descriptor"] in descriptors)]
    missing.extend({"check": k} for k in sorted(checks - {r["check"] for r in rows}))
    missing.extend({"object": k} for k in sorted(objects - {r.get("object") for r in rows}))
    missing.extend({"descriptor": k} for k in sorted(descriptors - {r.get("descriptor") for r in rows}))
    match = (not c.quarantined and item.get("active") == archive.version(c)
             and (item.get("tx_id") is None and not c.lock.locked()
                  or slot and slot.tx_id == item.get("tx_id") and slot.state == "CANDIDATE"))
    return dict(item, code="RECORDED", action="recorded", source="recorded", original_evidence_id=item["evidence_id"],
                original_request_id=item["request_id"], request_id=None, still_applicable=bool(match),
                observations=rows, selection=sorted(checks), missing=missing, complete=not missing,
                cost=dict(waves_submitted=0, requests=0, extra_requests=0))


def waves(c, inputs, settings):
    config = c.client.vllm_config.model_config
    seed = inputs["sampling"]["seed"]
    try:
        prepared = tuple(workloads.Wave(tuple(map(tuple, w["prompts"])), w["count"], False, seed)
                         .validate(config.max_model_len, int(getattr(config, "get_vocab_size", lambda: 32000)()),
                                   settings["max_num_active_reqs"], settings.get("max_num_scheduled_tokens", 2048))
                         for w in inputs["waves"])
        active.Inference(c)._budget(prepared)
        return prepared
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise Invalid("request exceeds the model or LIGHT budget") from exc


def _roles(c, slot):
    roles = {"worker": tx.ranks}
    if c.engine_code.code_stack or slot and "engine" in slot.plans:
        roles["engine"] = tx._cores
    return roles


def _payload(slot, role, resources=False):
    params = {"tool_inventory": True, "resources": resources}
    if slot and role in slot.plans:
        params["pending_tx"] = slot.pending_tx
    return params


async def inventory(c, slot=None, *, resources=False, base=None, binding=None):
    extra = {"atomic": True, "base_observation": base} if base else {}
    if binding is not None and not base:
        extra = dict(atomic=True, selection={"binding": True}, objects=binding)
    return {role: await call(c, "status", dict(_payload(slot, role, resources), **extra))
            for role, call in _roles(c, slot).items()}


def identity(groups):
    return digest([(role, row["rank"], row["pid"], row["epoch"], row["stage"], row["verification_tx"],
                    row["lineage"], row["active_slots"], row.get("resources"),
                    archive.application._graph(row), archive.application._binding(row))
                   for role, rows in sorted(groups.items()) for row in rows])


def _check(c, groups, doc, slot):
    if slot:
        slot.check_current(groups)
        return
    tx._healthy(c, groups["worker"])
    if "engine" in groups:
        tx._check_version(groups["engine"], c.engine_code.code_epoch, "clean", c.engine_code.active_digest)
    if doc is not None and digest(archive.physical(groups)) != digest(doc["facts"]):
        raise tx.Uncertain("live identity differs from the sealed version")
    if doc is None and any(row["active"] for rows in groups.values() for row in rows):
        raise tx.Uncertain("unattributed execution object")


async def _observe(c, slot, data, doc, batch, window, credit, *, driver=None, check=None, window_options=None):
    check = check or _check
    checks = set(data.get("checks", ()))
    watched = "graph" in checks
    probe = bool(checks & {"execution", "graph", "kernel", "numeric"})
    before, after, opened = {}, {}, {}
    spans = {"open_ns": 0, "close_ns": 0, "inventory_ns": 0, "inference_ns": 0}
    started = perf_counter_ns()
    resources = "resources" in checks
    selection = (window_options or {}).get("base_observation")
    if not probe:
        # A binding-only query can use the same read-only V0 edge as a dispatch
        # window, without opening a probe or adding a second inventory RPC.
        binding = data.get("objects", []) if (window_options or {}).get(
            "selection", {}).get("binding") else None
        before = await inventory(c, slot, resources=resources and not batch, base=selection, binding=binding)
        spans["inventory_ns"] = perf_counter_ns() - started
    try:
        if probe:
            for role, call in _roles(c, slot).items():
                args = dict(_payload(slot, role, resources), window_id=window, checks=sorted(checks),
                            objects=data.get("objects", []), watch_graph=watched and role == "worker",
                            credit=credit, **(window_options or {}))
                opened[role] = (call, args)
                before[role] = await call(c, "tool-open", args)
                if any(row.get("observed_tx") != window or not row.get("entered") for row in before[role]):
                    raise tx.Uncertain("incorrect window ownership")
            spans["open_ns"] = perf_counter_ns() - started
        check(c, before, doc, slot)
        start = perf_counter_ns()
        output = None
        if batch:
            driver = driver or active.Inference(c)
            driver.tracking = {"submitted": 0, "completed": 0}
            if slot:
                driver.window_deadline = slot.deadline
            try:
                output = await driver.sample(batch)
            except tx.Refused as exc:
                progress = driver.tracking
                complete = progress["completed"]
                failed = {"waves_completed": complete, "waves_started": progress["submitted"],
                          "completed_requests": sum(len(w.prompts) for w in batch[:complete]),
                          "incomplete_waves": list(range(complete, len(batch))),
                          "unstarted_waves": list(range(progress["submitted"], len(batch))),
                          "reason": str(exc)[:180]}
                if slot:
                    slot.interrupted = failed
                exc.observation = failed
                raise
            spans["inference_ns"] = perf_counter_ns() - start
    finally:
        closing = perf_counter_ns()
        failed = []
        for role, (call, args) in reversed(list(opened.items())):
            try:
                after[role] = await call(c, "tool-close", args)
            except BaseException as exc:
                failed.append(exc)
        if failed or opened and len(before) != len(opened):
            raise tx.Uncertain("unconfirmed cleanup") from (failed[0] if failed else None)
        if opened:
            spans["close_ns"] = perf_counter_ns() - closing
            for group in after.values():
                for row in group:
                    if (row.get("observed_tx") != window or row.get("synced") is not True or row["probe_active"]
                            or any(p["probes"] or p["errors"] or any(p["captures"].values())
                                   for p in row["live_proofs"].values())):
                        raise tx.Uncertain("invalid probe window or cleanup")
    if not probe:
        started = perf_counter_ns()
        after = await inventory(c, slot, resources=resources, base=selection, binding=binding) if batch else before
        spans["inventory_ns"] += perf_counter_ns() - started
    check(c, after, doc, slot)
    if identity(before) != identity(after):
        raise tx.Uncertain("bindings, graph or process changed during observation")
    return before, after, output, watched, spans


def _reference(c, slot, data, batch, doc):
    if "baseline_id" not in data:
        return None
    key = data["baseline_id"]
    entry = slot.baseline if slot and slot.baseline["id"] == key else store(c).reference(key)
    samples = dict(zip(entry["actual"]["waves"], entry["actual"]["ids"]))
    require(entry["deployment"] == archive.deployment(c) and all(w.key in samples for w in batch),
            "reference input or deployment changed", "STALE_EVIDENCE")
    if slot:
        require(entry["subject"] == slot.parent and entry["plan_id"] == slot.plan_id,
                "reference has a different parent or plan", "STALE_EVIDENCE")
    elif entry["subject"] != archive.version(c):
        cases = archive.requests(doc) if doc else {}
        require(doc and all(w.key in cases and digest(cases[w.key]["ids"]) == digest(samples[w.key])
                            for w in batch), "unrelated baseline", "STALE_EVIDENCE")
    return dict(entry, actual=light.sample(batch, [samples[w.key] for w in batch]))


async def _reuse(c, data, book, doc, start):
    """Reissue a plan-bound ticket only. No pause, probes, sampling or fallback."""
    require(c.gate.open and "checkpoint" not in data and not getattr(c, "_trial_buffers", None),
            "unavailable or mutable parent", "UNSUPPORTED_STATE")
    require(doc and book.published_sample, "missing verified publication", "NO_BASELINE")
    prior = book.published_sample.read()
    require(prior["tx"] == doc["version"]["rollback_target"]
            and prior["current"] == c.light_archive.pair[0].checksum
            and prior["expires"] > monotonic() and prior["reference"] == digest(data["inputs"]),
            "changed or expired parent sample", "STALE_EVIDENCE")
    _, status, receipt = c.receipts[prior["tx"]]
    require(status == 200 and receipt["code"] == "COMMITTED" and receipt.get("release_pending") is False
            and receipt["verification"]["proof_id"] == prior["proof"]
            and prior["sample"] == digest(receipt["before"]) == digest(receipt["after"]),
            "publication receipt not confirmed", "EVIDENCE_MISSING")
    settings = await tx.sched(c)
    require(archive.settings_id(settings) == doc["settings"], "scheduler changed", "STALE_EVIDENCE")
    batch = waves(c, data["inputs"], settings)
    cases = archive.requests(doc)
    require(all(w.key in cases for w in batch), "reference not in parent archive", "STALE_EVIDENCE")
    actual = light.sample(batch, [cases[w.key]["ids"] for w in batch])
    require(digest(actual) == prior["sample"], "inconsistent parent archive", "EVIDENCE_MISSING")
    groups = await inventory(c)
    _check(c, groups, doc, None)
    require(doc["version"] == archive.version(c) and c.gate.open and prior["expires"] > monotonic(),
            "parent unavailable", "STALE_EVIDENCE")
    key = book.pin(c, data["plan_id"], settings, groups, data["inputs"], actual, prior=prior)
    # Reuse does not manufacture a new observation or change --last.
    return dict(code="BASELINE_REUSED", baseline_id=key, plan_id=data["plan_id"], source_tx=prior["tx"],
                proof_id=prior["proof"], input_digest=prior["reference"], token_digest=actual["tokens"],
                published=content(c), revision=c.epoch, gate_open=True, reused=True,
                cost=dict(requests=0, waves_submitted=0, extra_requests=0, inference_ns=0,
                          admission_closed_ns=0, elapsed_ns=perf_counter_ns()-start))


async def collect(c, op, data, *, slot=None):
    # Caller owns the management lock. Only a staged operation owns an existing fence.
    start = perf_counter_ns()
    window = uuid4().hex
    book = store(c)
    parent = archive.version(c)
    pair = c.light_archive.pair
    dynamic = "inputs" in data
    fenced = dynamic and slot is None
    detail = None
    if not slot:
        definition_history.protect(c)
    try:
        doc = None if slot else c.light_archive.read(c)
    except (ValueError, AttributeError, TypeError, KeyError) as exc:
        raise Invalid(str(exc), "EVIDENCE_MISSING") from exc
    if op == "baseline" and data.get("reuse"):
        return await _reuse(c, data, book, doc, start)
    checkpoint_data = {}
    if fenced:
        try:
            settings = await tx._drain(c)
        except tx.Refused as exc:
            if not c.gate.open:
                raise tx.Uncertain("drain failed") from exc
            raise Invalid(str(exc), "TX_BUSY") from exc
    else:
        settings = slot.settings if slot else None
    try:
        batch = waves(c, data["inputs"], settings) if dynamic else ()
        if op == "baseline":
            require(not slot and len({w.key for w in batch}) == len(batch),
                    "a recovery reference needs distinct batches")
            if "checkpoint" in data:
                config = data["checkpoint"]
                checkpoint_data["plan"] = config["runtime"]
                try:
                    await tx.trial_state.begin(c, config["spec"], checkpoint_data)
                except tx.Refused as exc:
                    raise Invalid(str(exc), "UNSUPPORTED_STATE") from exc
        if doc and dynamic:
            require(archive.settings_id(settings) == doc["settings"], "scheduler changed", "STALE_EVIDENCE")
        if fenced and not checkpoint_data:
            await tx.trial_state.reopen(c, checkpoint_data)
        entry = _reference(c, slot, data, batch, doc)
        credit = bool(slot and slot.accepts(batch))
        before, after, output, watched, spans = await _observe(c, slot, data, doc, batch, window, credit)
        if dynamic and not fenced:
            await tx._confirm_drain(c)
        if parent != archive.version(c) or pair != c.light_archive.pair:
            raise tx.Uncertain("public version or rollback right changed")
        if not slot:
            definition_history.protect(c)
        ref = data.get("baseline_id")
        if op == "baseline":
            ref = book.pin(c, data["plan_id"], settings, before, data["inputs"], output)
        project_start = perf_counter_ns()
        report = observations.project(op, data, before, after, window_id=window, candidate=slot is not None,
                                      doc=doc, output=output, expected=entry["actual"] if entry else None,
                                      reference=entry["subject"] if entry else None, baseline_id=ref, watched=watched)
        report.update(request_id=data["request_id"], instance=c.instance, revision=c.epoch, active=parent,
                      published=content(c), resident=slot.candidate if slot else content(c),
                      tested=slot.candidate if slot else content(c), tx_id=slot.tx_id if slot else None,
                      plan_id=slot.plan_id if slot else data.get("plan_id"), evidence_id=window,
                      cleanup=dict(probes=0, confirmed_ranks=[r["rank"] for r in after["worker"]],
                                   identity_verified=True), input_digest=digest(data["inputs"]) if dynamic else None,
                      cost=dict(waves_submitted=len(batch), requests=sum(len(w.prompts) for w in batch),
                                extra_requests=0, **spans))
        if slot:
            slot.record(report, after, batch, output, credit)
        if data.get("detail"):
            report["raw"] = {role: [{k: row[k] for k in ("role", "rank", "pid", "stage", "epoch",
                             "observed_tx", "live_proofs", "synced", "local_spans") if k in row} for row in rows]
                             for role, rows in after.items()}
        report["cost"]["projection_ns"] = perf_counter_ns() - project_start
    except Invalid as exc:
        detail = exc
    if fenced:
        await tx._confirm_drain(c)
        if checkpoint_data:
            await tx.trial_state.reset(c, "baseline_final", finish=True)
        await tx._release(c)
        c.gate.open = True
    if detail:
        raise detail
    if checkpoint_data:
        report["cleanup"]["checkpoint_verified"] = checkpoint_data["trial_buffers"]["verified"]
    report["cost"]["admission_closed_ns"] = perf_counter_ns() - c.gate_closed_ns if fenced else 0
    report["cost"].update(elapsed_ns=perf_counter_ns()-start)
    return book.save(c, report)

"""One explicit V3 observation. Never part of apply, commit, abort or rollback."""
from time import perf_counter_ns, monotonic
from uuid import uuid4

from ..live import transaction as tx, trial_state
from ..managed.ipc import encode, MAX_OUT
from ..verifier import active, archive, tools
from ..verifier.model import digest
from . import evidence, samples, numeric, recovery, selection
from .protocol import KERNEL, Invalid, require, result
from .transaction import inspect, guard, confirmed, stamp


def store(c):
    if c._atomic.observations is None:
        c._atomic.observations = samples.Store()
    return c._atomic.observations


def read(c, op, data):
    if op == "recorded" and "checks" not in data:
        from . import readonly
        return readonly.recorded(c, data)
    book = c._atomic.observations
    if op == "last":
        if not book or not book.latest:
            return result(op, "NO_REPORT")
        rec = book.latest[1]
    else:
        rec = book and book.reports.get(data["evidence_id"])
        if not rec:
            from .readonly import unavailable
            return unavailable(book, data["evidence_id"], "current")
    doc = rec.read()
    slot = c._atomic.slot
    current = not c.quarantined and not c.lock.locked() and doc["active"] == archive.version(c)
    current = bool(current and (slot.tx_id if slot else None) == doc["tx_id"] and
                   doc["facts"] == (slot.built if slot else c._atomic.facts or doc["facts"]))
    if not data.get("detail"):
        doc.pop("raw", None)
    cost = dict(requests=0, extra_requests=0, admission_closed_ns=0)
    if op == "last":
        if doc.get("view_version") and not data.get("detail"):
            from .views import compact
            doc = compact(doc)
        return result(op, "LAST_REPORT", report=doc, still_applicable=current, cost=cost,
                      retention=book.retention(doc["evidence_id"]),
                      published=c.active_digest, gate_open=c.gate.open)
    rows = [r for r in doc["observations"] if r["check"] in data["checks"] and all(
            key not in r or field not in data or r[key] in data[field] for key, field in
            (("object", "objects"), ("rank", "ranks"), ("descriptor", "descriptors")))]
    missing = evidence.missing(rows)
    for key, field in (("check", "checks"), ("rank", "ranks"), ("object", "objects"), ("descriptor", "descriptors")):
        missing.extend({key: val, "result": "NOT_RECORDED"} for val in data.get(field, ())
                       if not any(r.get(key) == val for r in rows))
    return result(op, "RECORDED", evidence_id=doc["evidence_id"], still_applicable=current,
                  tested=doc["tested"], published=c.active_digest, original_request_id=doc["request_id"],
                  observations=rows, complete=not missing, missing=missing, cost=cost)


def _check(c, groups, doc, slot):
    if slot:
        slot.check_current(groups)
    else:
        tx._healthy(c, groups["worker"])
        facts = inspect(c, groups["worker"])
        confirmed(c._atomic.facts is None or c._atomic.facts == facts, "published identity changed")


def _options(data, spec):
    checks = set(data["checks"])
    types = set(checks & {"resources"})
    if (checks & KERNEL) - set(data.get("_capture_only", ())) and data.get("source") != "capture":
        types.add("kernel")
    if "python.execution" in checks:
        types.add("execution")
    if "graph.replay" in checks:
        types.add("graph")
    if spec:
        types.add("numeric")
    options = dict(ranks=data.get("ranks"), numeric=spec, watch_retired="triton.retired" in checks, atomic=True)
    if data.get("selection"):
        direct, _, args = selection.parameters(data["selection"], data.get("source"))
        options["selection"] = dict(data["selection"], parameters=direct + ["arg." + k for k in args])
    if data.get("source") == "base":
        options["base_observation"] = list(data["objects"])
    return dict(data, checks=sorted(types)), options, bool(types - {"resources"})


async def _measure(c, op, data, slot, book, settings):
    subject = archive.version(c)
    window = uuid4().hex
    driver = active.Inference(c)
    driver.terminations, driver.wave_ns = [], []
    batch, vocab = samples.requests(c, data["inputs"], settings, driver) if data.get("inputs") else ((), 0)
    spec = numeric.validate(data, batch, vocab, c.tp)
    if spec:
        require(not getattr(c.client.vllm_config, "speculative_config", None),
                "step attribution unavailable", "UNSUPPORTED_LOGITS")
    ref = book.lookup(c, slot, data, settings)
    payload, options, instrumented = _options(data, spec)
    captures = slot.captures if slot else c._atomic.captures

    def check(control, groups, doc, candidate):
        _check(control, groups, doc, candidate)
        if ref and ref["kind"] == "restored_parent":
            require(samples.layout(groups["worker"]) == ref["layout"],
                    "restored graph layout changed", "STALE_EVIDENCE")
        if data.get("selection"):
            selection.scope(data, groups["worker"], captures)
    if not slot:
        driver.window_deadline = monotonic() + min(75., getattr(c.gate, "timeout", 90.) - 15.)
    before, after, output, _, spans = await tools._observe(c, slot, payload, None, batch, window, False,
        driver=driver, check=check, window_options=options)
    guard(c)
    confirmed(subject == archive.version(c), "subject changed during observation")
    facts = stamp(after["worker"])
    start = perf_counter_ns()
    selected = data.get("selection")
    if selected and ("graph" in selected or data.get("_capture")):
        from . import graph_view
        data = dict(data, prior_tx=slot.tx_id if slot else c._atomic.previous.get("tx_id"), instance=c.instance)
        captures = graph_view.captures_for(data, before, after, captures)
    rows = evidence.project(data, before, after, captures, output, ref, spans, driver, instrumented)
    extra = {}
    if selected:
        from . import views
        graph = graph_view.project(data, before, after, captures, rows) if "graph" in selected else None
        extra = views.project(dict(data, ranks=data.get("ranks") or [r["rank"] for r in facts]), rows, graph)
    missing = evidence.missing(rows)
    spans["projection_ns"] = perf_counter_ns() - start
    measured = sum(len(w.prompts) for w in batch)
    generated = sum(len(ids) for wave in output["ids"] for ids in wave) if output else 0
    tested = slot.candidate if slot else c.active_digest
    key = data.get("baseline_id")
    if op == "baseline":
        numbers = [r["numeric"] for r in after["worker"]] if spec else None
        key = book.sample(c, settings, facts, data, output, numbers, graph_layout=samples.layout(after["worker"]))
    report = result(op, "BASELINE_RECORDED" if op == "baseline" else "OBSERVED", mode="LIGHT",
        evidence_id=window, window_id=window, tx_id=slot.tx_id if slot else None,
        plan_id=slot.plan_id if slot else data.get("plan_id"), request_id=data["request_id"],
        published=c.active_digest, resident=tested, tested=tested, active=subject, revision=c.epoch,
        instance=c.instance, facts=facts, instrumented=instrumented, complete=not missing,
        observations=rows, missing=missing, selection=data["checks"], objects=sorted(
        {r["object"] for r in rows if r.get("object")}), requested_scope={
            k: data[k] for k in ("objects", "ranks", "descriptors") if k in data},
        source="observed" if op == "baseline" else data.get("source", "direct"), baseline_id=key,
        reference={k: ref[k] for k in ("kind", "subject", "id", "publication_id", "receipt_id",
                   "restored_revision") if k in ref} if ref else None,
        token_digest=output["tokens"] if output and "output.tokens" in data["checks"] else None,
        input_digest=digest(data["inputs"]) if batch else None, terminations=driver.terminations,
        cleanup=dict(confirmed=True, open_windows=0, confirmed_ranks=[r["rank"] for r in facts]),
        cost=dict(waves_submitted=len(batch), requests=measured, extra_requests=0, generated_tokens=generated,
                  input_tokens=sum(sum(map(len, w.prompts)) for w in batch), **spans), **extra)
    if data.get("detail"):
        report["raw"] = [{k: row[k] for k in ("rank", "pid", "epoch", "live_proofs", "local_spans",
                          "active_slots", "graph") if k in row} for row in after["worker"]]
    require(len(encode(report)) <= MAX_OUT - 65536, "reduce observation scope", "REPORT_TOO_LARGE")
    if slot:
        slot.calls += measured
        slot.windows += int(instrumented)
        slot.reports.append(window)
        if selected:
            slot.report_index.append(dict(evidence_id=window, selectors=sorted(selected),
                                          objects_digest=digest(report["objects"]), tested=tested,
                                          input_digest=report["input_digest"]))
            slot.report_index = slot.report_index[-32:]
        if "output.tokens" in data["checks"]:
            book.compared_sample(c, slot, ref, output, window, settings, instrumented)
    elif not c._atomic.facts:
        c._atomic.facts = facts
    return report


async def observe(c, op, data, *, slot=None):
    start = perf_counter_ns()
    book = store(c)
    guard(c)
    if op == "export_reference":
        return await book.export(c, data)
    if op == "import_reference":
        return await book.load(c, data)
    if op == "baseline":
        if data.get("reuse"):
            return await book.reuse(c, data)
        data = dict(data, checks=["output.tokens"] + (["output.logits"] if "positions" in data else []))
    if data.get("source") == "base":
        require(not slot and not c.code_stack and c.active_digest == "base",
                "current subject is not the unpatched version", "NOT_APPLICABLE")
    if op == "collect" and data.get("reuse"):
        ref = book.reference(data["baseline_id"])
        require(ref["inputs"] == data["inputs"] and ref["deployment"] == archive.deployment(c)
                and (not data.get("positions") or (ref["positions"] == data["positions"]
                and ref["vocab_ids"] == data["vocab_ids"])), "input or deployment mismatch", "STALE_EVIDENCE")
        samples.restored(c, ref)  # reject unusable references before admission is paused
    require(all(r < c.tp for r in data.get("ranks", ())), "rank outside deployment")
    dynamic = "inputs" in data
    fenced = dynamic and not slot
    settings = await tx._drain(c) if fenced else slot.settings if slot else None
    scratch = {}
    try:
        if fenced and data.get("scratch"):
            cfg = data["scratch"]
            scratch["plan"] = cfg["runtime"]
            await trial_state.begin(c, cfg["spec"], scratch)
        elif fenced:
            await trial_state.reopen(c, scratch)
        report = await _measure(c, op, data, slot, book, settings)
    except (Invalid, tx.Refused) as exc:
        if dynamic:
            await finish(c, slot, scratch)
        if isinstance(exc, Invalid):
            raise
        if data.get("selection") and hasattr(exc, "observation"):
            timed_out = isinstance(exc.__cause__, TimeoutError) or str(exc) in (
                "LIGHT inference deadline exceeded", "LIGHT request timed out")
            return result(op, "OBSERVATION_TIMEOUT" if timed_out else "INTERRUPTED",
                          progress=exc.observation, reason=str(exc), gate_open=c.gate.open,
                          cleanup={"confirmed": True, "open_windows": 0})
        raise Invalid(str(exc), exc.outcome or "OBSERVATION_INTERRUPTED") from exc
    if dynamic:
        report.update(await finish(c, slot, scratch, report["facts"]))
    report["gate_open"] = c.gate.open
    report["cost"].update(elapsed_ns=perf_counter_ns()-start,
                          admission_closed_ns=perf_counter_ns()-c.gate_closed_ns if fenced else 0)
    report["cleanup"]["data_restored"] = bool(dynamic and (
        "data_recovery" in report or getattr(c, "_trial_buffers", None)))
    saved = book.save(c, report)
    if data.get("selection"):
        saved["retention"] = book.retention(saved["evidence_id"])
    return saved


async def finish(c, slot, scratch, facts=None):
    verified = {}
    await tx._confirm_drain(c)
    await trial_state.reset(c, "observation" if slot else "baseline_final", finish=not slot)
    if not slot:
        if scratch.get("trial_buffers", {}).get("verified"):
            if facts is None:
                trial_state.attestation(scratch)
            else:
                verified = recovery.proof(scratch, "baseline_final", facts)
        await tx._release(c)
        c.gate.open = True
    return verified

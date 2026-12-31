"""One explicit V3 observation. Never part of apply, commit, abort or rollback."""
from time import perf_counter_ns, monotonic
from uuid import uuid4

from ..live import transaction as tx, trial_state
from ..live import observation as io
from ..verifier.workloads import deployment
from ..contracts.identity import digest, version
from ..verifier.v3 import recorded as reports, numeric, selection
from . import samples, recovery, readonly
from .protocol import Invalid, require, result
from ..verifier.v3 import window as observation
from ..verifier.v3.window import options as _options
from .transaction import inspect, guard, confirmed, stamp


def store(c):
    if c._atomic.observations is None:
        c._atomic.observations = samples.Store()
    return c._atomic.observations


def read(c, op, data):
    if op == "recorded" and "checks" not in data:
        return readonly.recorded(c, data)
    return reports.read(c._atomic.observations, op, data, applicable=readonly.applicability(c),
                        published=c.active_digest, gate_open=c.gate.open)


def _check(c, groups, doc, slot):
    if slot:
        slot.check_current(groups)
    else:
        tx._healthy(c, groups["worker"])
        facts = inspect(c, groups["worker"])
        confirmed(c._atomic.facts is None or c._atomic.facts == facts, "published identity changed")


async def _measure(c, op, data, slot, book, settings):
    subject = version(c)
    window = uuid4().hex
    driver = io.Inference(c)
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
    before, after, output, _, spans = await io.observe(c, slot, payload, None, batch, window, False,
        driver=driver, check=check, window_options=options)
    guard(c)
    confirmed(subject == version(c), "subject changed during observation")
    facts = stamp(after["worker"])
    selected = data.get("selection")
    tested = slot.candidate if slot else c.active_digest
    key = uuid4().hex if op == "baseline" else data.get("baseline_id")
    identity = observation.Subject(instance=c.instance, published=c.active_digest, revision=c.epoch,
        tested=tested, active=subject, tx_id=slot.tx_id if slot else None,
        plan_id=slot.plan_id if slot else data.get("plan_id"), previous=c._atomic.previous.get("tx_id"))
    report = observation.project(op, data, subject=identity, window=window, facts=facts,
        before=before, after=after, captures=captures, batch=batch, output=output, ref=ref, key=key,
        spans=spans, measurements=observation.Measurements(driver.terminations, driver.wave_ns),
        instrumented=instrumented)
    if op == "baseline":
        # Do not evict a usable reference if projection or the report size check failed.
        numbers = [r["numeric"] for r in after["worker"]] if spec else None
        book.sample(c, settings, facts, data, output, numbers, graph_layout=samples.layout(after["worker"]), key=key)
    if slot:
        slot.calls += report["cost"]["requests"]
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
        require(ref["inputs"] == data["inputs"] and ref["deployment"] == deployment(c)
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

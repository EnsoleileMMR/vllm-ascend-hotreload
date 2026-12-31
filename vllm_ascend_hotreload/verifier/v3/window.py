"""Plan one explicitly requested window and project evidence after verified cleanup."""
from dataclasses import dataclass
from time import perf_counter_ns

from ...contracts.identity import digest
from ...contracts.messages import require, v3_result as result
from ...contracts.wire import encode, MAX_OUT
from . import selection, graph_view, views, evidence
from .selection import KERNEL


@dataclass(frozen=True)
class Subject:
    """Only value facts, no candidate, model or service references."""
    instance: str
    published: str
    revision: int
    tested: str
    active: dict
    tx_id: str | None
    plan_id: str | None
    previous: str | None


@dataclass(frozen=True)
class Measurements:
    terminations: list
    wave_ns: list


def options(data, spec):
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


def project(op, data, *, subject, window, facts, before, after, captures, batch, output, ref, key,
            spans, measurements, instrumented):
    start = perf_counter_ns()
    selected = data.get("selection")
    if selected and ("graph" in selected or data.get("_capture")):
        data = dict(data, prior_tx=subject.tx_id or subject.previous, instance=subject.instance)
        captures = graph_view.captures_for(data, before, after, captures)
    rows = evidence.project(data, before, after, captures, output, ref, spans, measurements, instrumented)
    extra = {}
    if selected:
        graph = graph_view.project(data, before, after, captures, rows) if "graph" in selected else None
        extra = views.project(dict(data, ranks=data.get("ranks") or [r["rank"] for r in facts]), rows, graph)
    missing = evidence.missing(rows)
    spans["projection_ns"] = perf_counter_ns() - start
    measured = sum(len(w.prompts) for w in batch)
    generated = sum(len(ids) for wave in output["ids"] for ids in wave) if output else 0
    report = result(op, "BASELINE_RECORDED" if op == "baseline" else "OBSERVED", mode="LIGHT",
        evidence_id=window, window_id=window, tx_id=subject.tx_id,
        plan_id=subject.plan_id, request_id=data["request_id"],
        published=subject.published, resident=subject.tested, tested=subject.tested,
        active=subject.active, revision=subject.revision,
        instance=subject.instance, facts=facts, instrumented=instrumented, complete=not missing,
        observations=rows, missing=missing, selection=data["checks"], objects=sorted(
        {r["object"] for r in rows if r.get("object")}), requested_scope={
            k: data[k] for k in ("objects", "ranks", "descriptors") if k in data},
        source="observed" if op == "baseline" else data.get("source", "direct"), baseline_id=key,
        reference={k: ref[k] for k in ("kind", "subject", "id", "publication_id", "receipt_id",
                   "restored_revision") if k in ref} if ref else None,
        token_digest=output["tokens"] if output and "output.tokens" in data["checks"] else None,
        input_digest=digest(data["inputs"]) if batch else None, terminations=measurements.terminations,
        cleanup=dict(confirmed=True, open_windows=0, confirmed_ranks=[r["rank"] for r in facts]),
        cost=dict(waves_submitted=len(batch), requests=measured, extra_requests=0, generated_tokens=generated,
                  input_tokens=sum(sum(map(len, w.prompts)) for w in batch), **spans), **extra)
    if data.get("detail"):
        report["raw"] = [{k: row[k] for k in ("rank", "pid", "epoch", "live_proofs", "local_spans",
                          "active_slots", "graph") if k in row} for row in after["worker"]]
    require(len(encode(report)) <= MAX_OUT - 65536, "reduce observation scope", "REPORT_TOO_LARGE")
    return report

"""Pure projections of real per-window observations. No publication or retry decisions."""
from ..verifier import archive
from ..verifier.model import digest
from ..verifier.observations import _hit
from . import numeric
from .protocol import KERNEL

MISSING = {"NOT_OBSERVED", "NOT_RECORDED", "NOT_HIT", "NOT_INSTALLED", "NOT_APPLICABLE",
           "STALE_EVIDENCE", "NO_BASELINE", "INCOMPLETE", "GROUP_ONLY", "NOT_MANAGED", "UNOBSERVABLE",
           "STALE_TARGET"}
OBJECT = KERNEL | {"binding", "triton.binding", "python.binding", "python.execution"}
GRAPH = {"graph.binding", "graph.capture", "graph.replay"}


def missing(rows):
    return [{k: v for k, v in row.items() if k in ("object", "rank", "role", "check", "descriptor",
                                                     "wave", "prompt", "result")}
            for row in rows if row["result"] in MISSING]


def kernel(check, name, proof, capture):
    expected = proof.get("expected_parameters", {}).get(name)
    if expected is None:
        return dict(result="NOT_RECORDED" if capture else "NOT_OBSERVED")
    if check == "triton.retired":
        paths = proof.get("retired_paths", 0)
        count = proof.get("retired_calls")
        return dict(result=("NOT_OBSERVED" if not paths or count is None else
                            "RETIRED_EXECUTION" if count else "OBSERVED"),
                    watched_paths=paths, count=count if paths else None, attribution="GROUP_ONLY")
    events = [e for e in proof["observations"] if e["symbol"] == name and e["capture"] is capture
              and e.get("warmup") is False]
    n = sum(e["count"] for e in events)
    hits = proof["captures" if capture else "calls"].get(name)
    item = dict(launches=events, count=n, intercepted=hits, device_completion="NOT_OBSERVED")
    if proof["unidentified"] or hits != n or any(not e["site"] for e in events):
        code = "NOT_OBSERVED"
    elif not n:
        code = "NOT_HIT"
    elif check == "triton.params":
        item.update(expected=expected, expected_source="installation")
        if not expected:
            code = "OBSERVED" if all(e["parameters"] for e in events) else "NOT_OBSERVED"
        elif any(k not in e["parameters"] for e in events for k in expected):
            code = "NOT_OBSERVED"
        elif any(type(e["parameters"][k]) is not type(v) or e["parameters"][k] != v
                 for e in events for k, v in expected.items()):
            code = "PARAMETER_MISMATCH"
        else:
            code = "MATCH"
    elif check == "triton.artifact":
        if all(e.get("binary") for e in events):
            item.update(specializations=[archive.specialization(e) for e in events], comparison="NO_REFERENCE")
            code = "OBSERVED"
        else:
            code = "NOT_OBSERVED"
    else:
        code = "HIT"
    return dict(item, result=code)


def graph(check, row, opening, selected, requested, capture):
    g = row["graph"]
    entries = g.get("entries", {})
    if not entries:
        yield dict(result="NOT_APPLICABLE" if not g.get("shapes") else "NOT_OBSERVED")
        return
    for desc in selected or sorted(entries):
        if desc not in entries:
            yield dict(descriptor=desc, result="NOT_INSTALLED")
            continue
        item = dict(descriptor=desc, generation=g["rebuilds"], program=digest(entries[desc]))
        if check == "graph.binding":
            yield dict(item, ready=g["ready"], result="OBSERVED" if g["ready"] else "NOT_OBSERVED")
        elif check == "graph.replay":
            count = g.get("replays", {}).get(desc, 0)
            terminal = g.get("terminal_replays", {}).get(desc, 0)
            code = _hit(count)
            if (count != terminal or g.get("replays", {}).get("unexpected")
                    or g.get("terminal_replays", {}).get("unexpected") or entries != opening["graph"]["entries"]):
                code = "GRAPH_MISMATCH"
            yield dict(item, dispatch=count, terminal=terminal, result=code, source="replay",
                       attribution="GRAPH_ONLY", observed_descriptors=sorted(k for k, n in
                       g.get("terminal_replays", {}).items() if n))
        else:
            calls = capture.get("captures", {}).get(desc, {})
            names = sorted(requested or calls)
            if not names:
                yield dict(item, result=capture.get("result", "NOT_RECORDED"))
            for name in names:
                value = calls.get(name)
                yield dict(item, object=name, count=value, result=_hit(value) if value is not None else
                           capture.get("result", "NOT_RECORDED"), capture_window=capture.get("window"),
                           source="capture")


def captured_kernels(checks, row, selected, capture, descriptors):
    """A capture event can be on an unmodified base after abort. Keep its own identity."""
    proof = capture.get("proof", {})
    for check in sorted(checks):
        if not row["graph"].get("entries"):
            yield dict(check=check, result="NOT_APPLICABLE", source="capture")
            continue
        for desc in descriptors or sorted(row["graph"]["entries"]):
            entries = row["graph"]["entries"]
            if desc not in entries:
                yield dict(check=check, descriptor=desc, result="NOT_INSTALLED", source="capture")
                continue
            names = sorted(selected or proof.get("expected_parameters", {}))
            for name in names or [None]:
                header = dict(check=check, descriptor=desc, object=name, source="capture",
                              program=digest(entries[desc]), generation=row["graph"]["rebuilds"],
                              capture_window=capture.get("window"))
                if capture.get("fields"):
                    header["recorded_fields"] = capture["fields"]
                if not name or check not in capture.get("checks", ()) or desc not in capture.get("events", {}):
                    yield dict(header, result=capture.get("result", "NOT_RECORDED"))
                else:
                    blob = dict(proof, observations=capture["events"][desc], captures=capture["captures"][desc])
                    yield dict(header, **kernel(check, name, blob, True))


def _mixed_python(row, selected, checks):
    """Only disambiguate explicit heterogeneous targets confirmed on this Rank."""
    # If only one backend was requested, the other explicit targets still
    # need a NOT_APPLICABLE row. Never make a target disappear from the report.
    if (len(selected) < 2 or not (checks & {"binding", "graph.capture"} or
            "python.execution" in checks and checks & KERNEL)):
        return set()
    python, kernels = set(), set()
    for slot in row["active_slots"]:
        spec = slot["scope"]
        names = selected.intersection(spec["required"])
        kernels.update(names.intersection(spec["parameters"]))
        python.update(names - spec["parameters"].keys())
    # Unknown, ambiguous and single-kind requests must keep their gaps.
    return python - kernels if kernels - python else set()


def objects(checks, row, selected, *, mixed=False, named=False):
    seen = set()
    for index, slot in enumerate(row["active_slots"]):
        spec = slot["scope"]
        proof = row.get("live_proofs", {}).get(str(index), {})
        for name in spec["required"]:
            if selected and name not in selected:
                continue
            seen.add(name)
            kind = "triton" if name in spec["parameters"] else "python"
            common = dict(object=name, kind=kind, site=slot["site"], digest=slot["digest"],
                          identity=slot["identities"][name])
            base = slot.get("origin") == "LIVE_BASE"
            if base:
                common.update(origin="LIVE_BASE", patch_installed=False)
            elif name in slot.get("cold_bindings", {}):
                common["cold_binding"] = slot["cold_bindings"][name]
            for check in sorted(checks):
                if check == "binding" or check == kind + ".binding":
                    yield dict(common, check=check, result="OBSERVED" if base else "MATCH",
                               declared=spec["parameters"].get(name))
                elif check == "python.execution" and kind == "python":
                    count = proof.get("calls", {}).get(name)
                    yield dict(common, check=check, result=_hit(count), count=count, source="direct",
                               attribution="RECEIVER_AND_CODE", fallback=proof.get("fallback"),
                               **proof.get("python", {}).get(name, {}))
                elif check in KERNEL and kind == "triton":
                    item = kernel(check, name, proof, False)
                    yield dict(common, check=check, source="direct", **item)
                elif selected and not mixed:
                    yield dict(common, check=check, result="NOT_APPLICABLE")
    for name in sorted(selected - seen):
        for check in sorted(checks):
            if named and name in row.get("base_gaps", {}):
                yield dict(check=check, object=name, result=row["base_gaps"][name])
            elif named and name in row.get("base_available", ()):
                yield dict(check=check, object=name, result="NOT_MANAGED", available_source="base")
            else:
                yield dict(check=check, object=name, result="NOT_INSTALLED")


def project(data, before, after, captures, output, ref, spans, driver, instrumented):
    checks = set(data["checks"])
    selected = set(data.get("objects", ()))
    rows = []
    for idx, row in enumerate(after["worker"]):
        if data.get("ranks") and idx not in data["ranks"]:
            continue
        head = dict(role="worker", rank=idx, pid=row["pid"], epoch=row["epoch"])
        records = []
        if "ranks" in checks:
            records.append(dict(check="ranks", result="OBSERVED", stage=row["stage"],
                                installed=(row["active"] or {}).get("digest", "base"), generation=row["graph"]["rebuilds"]))
        if "cleanup" in checks:
            records.append(dict(check="cleanup", result="OBSERVED", probe_active=row["probe_active"],
                                retired_graphs=row["graph"].get("pending_retirements", 0)))
        if "resources" in checks:
            m = row["measurement"]
            fields = ("rss_kb", "pss_bytes", "allocated", "reserved", "device_bytes", "retired_graphs")
            absent = [k for k in fields if m.get(k) is None]
            records.append(dict(check="resources", measurement=m, unavailable=absent,
                                units="bytes except *_kb (KiB) and counts", result="INCOMPLETE" if absent else "OBSERVED"))
        cap = (captures[idx] or {}) if idx < len(captures) else {}
        if cap and (cap["generation"] != row["graph"]["rebuilds"]
                    or cap["graph_id"] != digest(row["graph"].get("entries", {}))):
            cap = {"result": "STALE_EVIDENCE"}
        if "graph.capture" not in cap.get("checks", ()):
            view = {"result": cap.get("result", "NOT_RECORDED")}
        else:
            view = cap
        for check in sorted(checks & GRAPH):
            records.extend(dict(r, check=check) for r in graph(check, row, before["worker"][idx],
                           data.get("descriptors"), selected, view))
        if checks & OBJECT:
            live = checks & OBJECT
            # A named request may combine a Python call with a kernel in one
            # window. Keep both for graph.capture, but only kernels owe fields.
            py = _mixed_python(row, selected, checks) if data.get("selection") else set()
            capture = set(data.get("_capture", checks & KERNEL if data.get("source") == "capture" else ()))
            if capture:
                records.extend(captured_kernels(capture, row, selected - py, cap, data.get("descriptors")))
                live -= set(data.get("_capture_only", capture))
            records.extend(objects(live, row, selected, mixed=bool(py), named=bool(data.get("selection"))))
            for check in sorted(checks & OBJECT - {o["check"] for o in records}):
                records.append(dict(check=check, result="NOT_APPLICABLE" if row["active_slots"] else "NOT_INSTALLED"))
        if "output.logits" in checks:
            base = ref["numeric"][idx] if ref else None
            item = numeric.compare(row["numeric"], base)
            records.append(dict(check="output.logits", positions=data["positions"], vocab_ids=data["vocab_ids"],
                                **item))
        rows.extend(dict(head, **item) for item in records)
    if "output.tokens" in checks:
        for i, wave in enumerate(output["ids"]):
            for j, seq in enumerate(wave):
                actual = list(seq)
                goal = ref["actual"]["ids"][i][j] if ref else None
                code = "OBSERVED" if goal is None else "MATCH" if actual == goal else "OUTPUT_MISMATCH"
                first = None
                if code == "OUTPUT_MISMATCH":
                    first = next((k for k, (a, b) in enumerate(zip(actual, goal)) if a != b), min(len(actual), len(goal)))
                rows.append(dict(check="output.tokens", wave=i, prompt=j, expected=goal, actual=actual,
                                 token_digest=digest(actual), first_diff_index=first, result=code,
                                 **driver.terminations[i][j]))
    if "timing" in checks:
        rows.append(dict(check="timing", scope="internal", wave_ns=driver.wave_ns, result="OBSERVED",
                         instrumented=instrumented, phases_ns=spans, synchronization="request_completion",
                         compilation="included_if_triggered"))
    return rows

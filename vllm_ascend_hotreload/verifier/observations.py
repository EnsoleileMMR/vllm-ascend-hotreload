"""Pure projections of one observation. No actuator, policy or inference calls."""
from . import archive
from .application import _graph
from .model import digest
from vllm_ascend_hotreload.tools.protocol import result


def _hit(value):
    if type(value) is not int or value < 0:
        return "NOT_OBSERVED"
    return "HIT" if value else "NOT_HIT"


def _kernel(proof, name, hits, reference):
    events = [e for e in proof["observations"] if e["symbol"] == name and e["capture"] is False]
    wanted = proof["expected_parameters"][name]
    item = dict(expected=wanted, launches=events, hits=hits, retired_calls=proof["retired_calls"],
                specializations=[archive.specialization(e) for e in events])
    if proof["parameter_misses"] or any(type(e["parameters"].get(k)) is not int or e["parameters"][k] != v
                                        for e in events for k, v in wanted.items()):
        code = "PARAMETER_MISMATCH"
    elif proof["retired_calls"]:
        code = "RETIRED_EXECUTION"
    elif (proof["unidentified"] or hits != sum(e["count"] for e in events)
          or any(not e["binary"] or e["warmup"] is not False or not e["site"] for e in events)):
        code = "NOT_OBSERVED"
    elif reference is not None and any(key not in reference for key in item["specializations"]):
        code = "SPECIALIZATION_MISMATCH"
    else:
        code = _hit(hits)
    return dict(item, result=code)


def _graph_rows(row, opening, slots, saved, selection, watched, candidate):
    g = row.get("graph", {})
    entries = g.get("entries", {})
    if g.get("kind") == "eager" or not entries:
        yield dict(check="graph", result="NOT_APPLICABLE" if not g.get("shapes") else "EVIDENCE_MISSING")
        return
    for desc in selection.get("descriptors") or sorted(entries):
        if desc not in entries:
            yield dict(check="graph", descriptor=desc, result="NOT_INSTALLED")
            continue
        program = digest(entries[desc])
        captures = {}
        for slot in slots:
            if not slot["replay"]:
                continue
            slot_fact = saved.get(archive._bind(slot), {})
            if candidate:
                records = dict((row.get("member_recordings") or {}).get(desc, {}))
                joint = row["active"]["stats"].get("joint", {})
                records.update(joint.get("recordings", {}).get(desc, {}))
                names = archive.capture_sites(slot)
                if not records and len(names) == 1 and len(slot["scope"]["required"]) == 1:
                    records[names[0]] = (row.get("recordings") or {}).get(desc)
                for name in names:
                    if not selection.get("objects") or name in selection["objects"]:
                        captures[name] = records.get(name)
            else:
                recorded = slot_fact.get("capture") or {}
                item = recorded.get("programs", {}).get(desc, {})
                same = recorded.get("graph") == _graph(row) and item.get("program") == program
                for name in archive.capture_sites(slot):
                    if not selection.get("objects") or name in selection["objects"]:
                        captures[name] = item.get("calls", {}).get(name) if same else None
        hits = g.get("replays", {}).get(desc, 0) if watched else None
        terminal = g.get("terminal_replays", {}).get(desc, 0) if watched else None
        code = _hit(hits)
        if (g.get("replays", {}).get("unexpected") or entries != opening["graph"].get("entries")
                or watched and hits != terminal):
            code = "GRAPH_MISMATCH"
        elif any(type(n) is not int or n < 1 for n in captures.values()):
            code = "EVIDENCE_MISSING"
        yield dict(check="graph", descriptor=desc, generation=g["rebuilds"], program=program,
                   capture=captures, capture_source="install" if candidate else "archive",
                   replay_hits=hits, terminal_hits=terminal, result=code)


def project(op, selection, before, after, *, window_id, candidate=None, doc=None, output=None,
            expected=None, reference=None, baseline_id=None, watched=False):
    checks = set(selection.get("checks", ("output",)))
    rows, objects, missing = [], set(), []
    requested = set(selection.get("objects", ()))
    ids = []
    for role, group in after.items():
        for rank, row in enumerate(group):
            owner = dict(role=role, rank=rank, pid=row["pid"], epoch=row["epoch"])
            ids.append(owner)
            if "ranks" in checks:
                rows.append(dict(owner, check="ranks", result="OBSERVED", stage=row["stage"],
                                 installed=(row["active"] or {}).get("digest", "base"),
                                 generation=row.get("graph", {}).get("rebuilds")))
            if "resources" in checks:
                measured = row["measurement"]
                fields = ("rss_kb", "pss_bytes", "allocated", "reserved", "device_bytes", "retired_graphs")
                absent = [k for k in fields if measured.get(k) is None] if role == "worker" else []
                rows.append(dict(owner, check="resources", measurement=measured, missing=absent,
                                 units="bytes except *_kb (KiB) and counts", result="OBSERVED"))
                missing.extend(dict(owner, check="resources", field=k) for k in absent)
            slots = row["active_slots"]
            saved = (doc or {}).get("evidence", {}).get(archive._key(owner), {})
            for i, slot in enumerate(slots):
                proof = row.get("live_proofs", {}).get(str(i), {})
                spec = slot["scope"]
                ref = saved.get(archive._bind(slot), {})
                for name in spec["required"]:
                    if requested and name not in requested:
                        continue
                    objects.add(name)
                    kind = "triton" if name in spec["parameters"] else "python"
                    target = dict(owner, object=name, kind=kind, site=slot["site"], digest=slot["digest"],
                                  identity=slot["identities"][name])
                    if "binding" in checks:
                        rows.append(dict(target, check="binding", result="MATCH",
                                         expected_parameters=spec["parameters"].get(name)))
                    hits = proof.get("calls", {}).get(name)
                    if "execution" in checks:
                        rows.append(dict(target, check="execution", hits=hits,
                                         source="direct", result=_hit(hits)))
                    if "kernel" in checks and kind == "triton":
                        known = ref.get("kernels", {}).get(name) if reference else None
                        if not proof or name not in proof.get("expected_parameters", {}):
                            item = dict(result="NOT_OBSERVED", hits=None)
                        else:
                            item = _kernel(proof, name, hits, known)
                        if name in spec["graphs"]:
                            # The restored parent may have been recaptured. Never substitute
                            # old installation counters for the current physical programs.
                            stats = row["active"]["stats"]
                            events = (stats.get("joint", stats).get("observations", ()) if candidate
                                      else ref.get("capture_events", ()))
                            captured = [e for e in events if e["capture"] and e["symbol"] == name]
                            item["capture"] = dict(events=captured, source="install" if candidate else "archive",
                                                   specializations=ref.get("recorded_kernels", {}).get(name))
                            if any(type(e["parameters"].get(k)) is not int or e["parameters"][k] != v
                                   for e in captured for k, v in spec["parameters"][name].items()):
                                item["result"] = "PARAMETER_MISMATCH"
                            elif hits == 0 and captured and item["result"] == "NOT_HIT":
                                item["result"] = "CAPTURED_ONLY"
                        rows.append(dict(target, check="kernel", **item))
            if "graph" in checks and role == "worker":
                rows.extend(dict(owner, **item) for item in _graph_rows(
                    row, before[role][rank], slots, saved, selection, watched, candidate))
    for name in sorted(requested - objects):
        rows.append(dict(check="binding" if "binding" in checks else "scope", object=name, result="NOT_INSTALLED"))
    for check in sorted(checks & {"execution", "binding", "kernel"}):
        if not any(r["check"] == check for r in rows):
            rows.append(dict(check=check, result="NOT_INSTALLED" if not objects else "NOT_APPLICABLE"))
    if "output" in checks and output:
        for index, batch in enumerate(output["ids"]):
            for seq, actual in enumerate(batch):
                goal = expected["ids"][index][seq] if expected is not None else None
                diff = next((j for j, pair in enumerate(zip(actual, goal)) if pair[0] != pair[1]), None) if goal else None
                code = ("REFERENCE" if op == "baseline" else "NO_BASELINE" if goal is None
                        else "MATCH" if list(actual) == list(goal) else "OUTPUT_MISMATCH")
                rows.append(dict(check="output", wave=index, prompt=seq, baseline_id=baseline_id,
                                 expected=goal, actual=actual, first_diff_index=diff, result=code))
    for entry in rows:
        if entry["result"] in {"NOT_OBSERVED", "NOT_HIT", "NOT_INSTALLED", "EVIDENCE_MISSING", "NO_BASELINE",
                              "CAPTURED_ONLY"}:
            missing.append({k: v for k, v in entry.items() if k in
                            ("role", "rank", "check", "object", "descriptor", "wave", "prompt", "result")})
    return result(op, "BASELINE_RECORDED" if op == "baseline" else "OBSERVED", mode="LIGHT",
                  selection=sorted(checks), window_id=window_id, participants=ids, observations=rows,
                  objects=sorted(objects | requested), missing=missing, complete=not missing,
                  baseline_id=baseline_id, source="live", reference=reference)

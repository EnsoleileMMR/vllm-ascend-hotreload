"""Read-only joins over the current Worker inventory and one sealed capture ticket."""
from collections import defaultdict

from ..verifier.model import digest


def _same_window(rank, before, after):
    left, right = before["graph"], after["graph"]
    return (before["rank"] == after["rank"] == rank and before["pid"] == after["pid"]
            and before["epoch"] == after["epoch"] and before.get("observed_tx") == after.get("observed_tx")
            and left["ready"] and right["ready"] and all(left[k] == right[k]
                for k in ("rebuilds", "entries", "descriptors")))


def _current(data, rank, opening, worker, cap):
    graph, origin = worker["graph"], cap["origin"]
    # Only a controller-confirmed publication can bridge the one epoch between
    # the build and its released version. An abort restores at the same epoch.
    candidate = worker["stage"] == "built"
    advanced = not candidate and not origin["recovery"]
    return (data.get("instance") and origin["instance"] == data["instance"]
            and origin["tx_id"] and origin["tx_id"] == data.get("prior_tx")
            and (not candidate or worker["verification_tx"] == origin["tx_id"] and not origin["recovery"])
            and _same_window(rank, opening, worker)
            and origin["rank"] == rank and origin["pid"] == worker["pid"]
            and origin["epoch"] + int(advanced) == worker["epoch"]
            and origin["binding"] == (worker.get("active") or {}).get("digest", "base")
            and origin["descriptors"] == digest(graph["descriptors"])
            and origin["generation"] == cap["generation"] == graph["rebuilds"]
            and origin["programs"] == cap["graph_id"] == digest(graph["entries"])
            and cap["checksum"] == digest({k: v for k, v in cap.items()
                                           if k not in ("generation", "graph_id", "checksum")}))


def captures_for(data, before, after, captures):
    """Reject stale attribution *before* projecting any captured kernel fields."""
    if not data.get("_capture") and "graph.capture" not in data.get("checks", ()):
        return captures
    records = []
    for i, worker in enumerate(after["worker"]):
        cap = captures[i] if i < len(captures) else None
        if cap:
            try:
                valid = _current(data, i, before["worker"][i], worker, cap)
            except (KeyError, TypeError, IndexError, ValueError):
                valid = False
            if not valid:
                graph = worker["graph"]
                cap = dict(result="STALE_EVIDENCE", graph_id=digest(graph["entries"]),
                           generation=graph["rebuilds"])
        records.append(cap)
    return records


def _coverage(keys, covered):
    return dict(expected=len(keys), covered=len(keys & covered),
                uncovered=[dict(rank=i, descriptor=d) for i, d in sorted(keys - covered)])


def replay_context(doc, rows):
    """Keep graph-only observations outside the selected object rows and counts."""
    axes = ("role", "pid", "rank", "epoch", "descriptor", "generation", "program")
    index = defaultdict(list)
    for row in doc["observations"]:
        if row["check"] == "graph.replay":
            index[tuple(row.get(k) for k in axes)].append(row)
    entries = {}
    for link in rows:
        if link["check"] != "graph.provenance" or not link.get("object"):
            continue
        key = tuple(link.get(k) for k in axes)
        hits = index.get(key, ())
        if (None in key or len(hits) != 1 or not link.get("capture_window")
                or link.get("binding") != doc["tested"] or link["result"] not in ("HIT", "NOT_HIT")):
            continue
        event = hits[0]
        count = event.get("terminal")
        if (type(count) is not int or count < 0 or count != link.get("terminal")
                or count != event.get("dispatch") or event.get("source") != "replay"
                or event.get("attribution") != "GRAPH_ONLY" or event["result"] != ("HIT" if count else "NOT_HIT")):
            continue
        item = entries.setdefault(key, dict(zip(axes, key), check="graph.replay", attribution="GRAPH_ONLY",
                                            result=event["result"], terminal=count, dispatch=count,
                                            evidence_id=doc["evidence_id"], related_objects=[]))
        if link["object"] not in item["related_objects"]:
            item["related_objects"].append(link["object"])
    return list(entries.values())


def _route(worker, replay):
    seen = worker.get("routes", {})
    graph = worker["graph"]
    dispatch, terminal = graph.get("replays", {}), graph.get("terminal_replays", {})
    # A descriptor filter restricts positive coverage, not the actual route.
    # Keep evidence about other programs separate from the requested cells.
    active = {d: n for d, n in terminal.items() if d in graph["entries"]
              and graph["descriptors"][d]["kind"] == "full" and type(n) is int
              and n > 0 and n == dispatch.get(d)}
    eager = seen.get("eager", 0)
    mode = "MIXED" if active and eager else "GRAPH" if active else "EAGER" if eager else "UNKNOWN"
    result = "OBSERVED"
    if (not graph["ready"] or dispatch != terminal or set(terminal) - graph["entries"].keys()
            or any(r["result"] == "GRAPH_MISMATCH" for r in replay)):
        result = "GRAPH_MISMATCH"
    elif (mode == "UNKNOWN" or seen.get("unknown") or not seen.get("root_observable")
          or any(r["result"] == "NOT_OBSERVED" for r in replay)):
        result = "NOT_OBSERVED" if mode == "UNKNOWN" else "INCOMPLETE"
    return dict(check="graph.route", role="worker", rank=worker["rank"], pid=worker["pid"],
                epoch=worker["epoch"], result=result, paths=mode, replay=active,
                direct=seen, fallback="OBSERVED" if seen.get("fallback") else "NOT_OBSERVED",
                attribution="WINDOW")


def _verify(item, worker, desc, opened):
    """A terminal count must agree with both the dispatch and the Worker snapshot."""
    graph = worker["graph"]
    expected = digest(graph["entries"][desc])
    if (not opened or item["pid"] != worker["pid"] or item["epoch"] != worker["epoch"]
            or item.get("program") != expected or item.get("generation") != graph["rebuilds"]):
        item["result"] = "GRAPH_MISMATCH"
    if item["check"] != "graph.replay":
        return
    count = item.get("terminal")
    if ("terminal_replays" not in graph or "replays" not in graph
            or graph["descriptors"][desc]["kind"] != "full"):
        item["result"] = "NOT_OBSERVED"
    elif (type(count) is not int or count < 0 or item.get("dispatch") != count
            or count != graph.get("terminal_replays", {}).get(desc, 0)
            or count != graph.get("replays", {}).get(desc, 0)
            or item["result"] != ("HIT" if count else "NOT_HIT")):
        item["result"] = "GRAPH_MISMATCH"


def _join(meta, cap, capture, replay):
    name = capture.get("object")
    count = capture.get("count")
    code = capture["result"]
    if code in ("MATCH", "OBSERVED", "PARAMETER_MISMATCH"):
        # A factually wrong launch parameter still has a real invocation.
        code = "HIT" if count else "NOT_HIT"
    if code in ("HIT", "NOT_HIT"):
        if (not name or not capture.get("capture_window") or capture["capture_window"] != cap.get("window")
                or type(count) is not int or count < 0 or (count > 0) != (code == "HIT")
                or count != cap.get("captures", {}).get(meta["descriptor"], {}).get(name)):
            code = "GRAPH_MISMATCH"
        elif not replay:
            code = "NOT_OBSERVED"
        elif code == "HIT" or replay["result"] not in ("HIT", "NOT_HIT"):
            code = replay["result"]
    return dict(meta, check="graph.provenance", object=name, source="capture_replay",
                result=code, count=count, terminal=replay.get("terminal") if replay else None,
                capture_window=capture.get("capture_window"), tx_id=cap.get("origin", {}).get("tx_id"))


def project(data, before, after, captures, rows):
    """Keep the requested coverage separate from the entire rebuilt inventory."""
    modes = set(data["selection"]["graph"])
    replay = "replay" in modes
    capture = "capture" in modes
    join = replay and (capture or bool(data.get("_capture")))
    workers = after["worker"]
    all_keys = {(i, d) for i, w in enumerate(workers) for d in w["graph"]["entries"]}
    rebuilt = {(i, d) for i, d in all_keys if workers[i]["graph"]["rebuilds"] > 0}
    selected, covered = set(), set()
    by_key = defaultdict(list)
    for row in rows:
        if row["check"].startswith("graph.") or row.get("source") == "capture":
            by_key[row["rank"], row.get("descriptor")].append(row)
    joins, inventory, routes, missing = [], [], [], []
    for i in data.get("ranks") or range(len(workers)):
        worker = workers[i]
        graph = worker["graph"]
        cap = (captures[i] or {}) if i < len(captures) else {}
        ok = _same_window(i, before["worker"][i], worker)
        observed = []
        for desc in data.get("descriptors") or sorted(graph["entries"]):
            key = i, desc
            selected.add(key)
            if key not in all_keys:
                missing.append(dict(rank=i, descriptor=desc, result="NOT_INSTALLED"))
                continue
            spec = graph["descriptors"][desc]
            meta = dict(role="worker", rank=i, pid=worker["pid"], epoch=worker["epoch"],
                        descriptor=desc, generation=graph["rebuilds"], owner=spec["owner"],
                        kind=spec["kind"], descriptor_id=digest(spec), program=digest(graph["entries"][desc]),
                        binding=(worker.get("active") or {}).get("digest", "base"))
            events = by_key[key]
            for event in events:
                _verify(event, worker, desc, ok)
            replays = [r for r in events if r["check"] == "graph.replay"]
            hit = replays[0] if len(replays) == 1 else None
            observed.extend(replays)
            captures_here = [r for r in events if r["check"] == "graph.capture"] if capture else [
                r for r in events if r.get("source") == "capture" and r["check"].startswith("triton.")]
            record = dict(meta, ready=graph["ready"])
            if "inventory" in modes:
                record["fields"] = spec["fields"]
            if hit:
                record.update(replay=hit["result"], dispatch=hit["dispatch"], terminal=hit["terminal"])
            if capture:
                record["captures"] = [{k: r.get(k) for k in ("object", "count", "result")} for r in captures_here]
            inventory.append(record)
            # A single activation may provide both parameters and artifact.
            # One provenance link per target, with any missing evidence preserved.
            links_by_object = {}
            if join:
                for event in captures_here:
                    link = _join(meta, cap, event, hit)
                    if link["object"] not in links_by_object or link["result"] != "HIT":
                        links_by_object[link["object"]] = link
            links = list(links_by_object.values())
            joins.extend(links)
            needs = []
            if modes & {"inventory", "binding"}:
                needs.append(any(r["check"] == "graph.binding" and r["result"] == "OBSERVED" for r in events))
            if replay or "route" in modes:
                needs.append(hit is not None and hit["result"] == "HIT")
            if join:
                needs.append(bool(links) and all(r["result"] == "HIT" for r in links))
            elif capture:
                needs.append(bool(captures_here) and all(r["result"] in
                    ("HIT", "OBSERVED", "MATCH", "PARAMETER_MISMATCH") for r in captures_here))
            if ok and needs and all(needs):
                covered.add(key)
            if not ok or (replay and not hit) or ((capture or join) and not captures_here):
                missing.append(dict(rank=i, descriptor=desc, result="NOT_OBSERVED"))
        if "route" in modes:
            routes.append(_route(worker, observed))
        if not graph["entries"] and modes - {"route", "inventory"}:
            missing.append(dict(rank=i, result="NOT_APPLICABLE"))
    if "route" in modes and not replay:
        rows[:] = [r for r in rows if r["check"] != "graph.replay"]
    rows.extend(routes)
    rows.extend(joins)
    for r in rows:
        if r["check"].startswith("graph.") and r["result"] not in ("HIT", "OBSERVED", "NOT_HIT"):
            missing.append({k: r[k] for k in ("check", "rank", "descriptor", "object", "result") if k in r})
    return dict(selected=_coverage(selected, covered), rebuilt=_coverage(rebuilt, covered),
                inventory=inventory, routes=routes, joins=joins, missing=missing, complete=not missing)

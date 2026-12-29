"""Re-evaluate the exact parent evidence before opening admission."""
from .model import PASS, VERSION, digest


def _target(role, rank, worker, scope):
    if (rank != worker["rank"] or role != worker["role"] or not scope["required"]
            or set(scope["graphs"]) - set(scope["required"])
            or set(scope["parameters"]) - set(scope["required"])):
        raise ValueError("invalid pinned restoration scope")
    g = worker.get("graph", {})
    return {"role": role, "rank": rank, "pid": worker["pid"], "targets": scope,
            "binding": (worker["active"] or {}).get("digest", "base"),
            "resources": digest(worker.get("resources")),
            "layout": digest([g.get(k) for k in ("kind", "shapes", "descriptors", "owners")])}


def freeze(prepared, original):
    """Bind recovery to the pre-mutation receiver list, JIT constants and storage."""
    if (not prepared or set(prepared) != set(original)
            or any(len(rows) != len(original[role]) for role, rows in prepared.items())):
        raise ValueError("incomplete restoration plan")
    for rows in prepared.values():
        if len({digest(p["restore_targets"]) for p in rows}) != 1:
            raise ValueError("ranks disagree on restoration targets")
    return digest([_target(role, p["rank"], before, p["restore_targets"])
                   for role in sorted(prepared) for before, p in zip(original[role], prepared[role])])


def identity(proof, groups):
    ordered = sorted(proof["rows"], key=lambda r: (r["role"], r["rank"]))
    if not ordered or len(ordered) != sum(map(len, groups.values())):
        raise ValueError("incomplete restoration proof")
    evidence = []
    for entry in ordered:
        role, rank, p = entry["role"], entry["rank"], entry["proof"]
        row = groups[role][rank]
        if row["pid"] != entry["pid"]:
            raise ValueError("replaced parent Worker")
        scope = {"required": sorted(p["required"]), "graphs": sorted(p["in_graph"]),
                 "parameters": p["expected_parameters"]}
        evidence.append(_target(role, rank, row, scope))
    return digest(evidence)


def collect(data, plans, built, finished):
    rows = []
    for role, group in finished.items():
        for rank, row in enumerate(group):
            first = built[role][rank]
            a = first.get("graph", {})
            b = row.get("graph", {})
            if (row["observation_tx"] != data["tx"] or not row["synced"] or row["probe_active"]
                    or a.get("entries") != b.get("entries") or a.get("rebuilds") != b.get("rebuilds")
                    or (first["pid"], first["rank"], first["epoch"]) != (row["pid"], rank, row["epoch"])):
                raise ValueError("parent identity changed during recovery")
            before = first["parent_proof"]
            current = row["parent_proof"]
            if (before["required"] != current["required"] or before["in_graph"] != current["in_graph"]
                    or before["expected_parameters"] != current["expected_parameters"]):
                raise ValueError("inconsistent parent requirements")
            recapture = plans[role]["recapture"]
            from .session import _capture_graphs, _graphs
            graphs = list(_graphs(b))
            captured = list(_capture_graphs(b, plans[role])) if recapture else []
            if recapture and b.get("kind") == "full" and b["terminal_replays"] != b["replays"]:
                raise ValueError("incomplete parent graph program replay")
            rows.append({"role": role, "rank": rank, "pid": row["pid"], "tx": data["tx"],
                         "epoch": row["epoch"], "generation": b.get("rebuilds"), "entries": digest(b.get("entries")),
                         "required": before["required"], "start": before["calls"], "proof": current,
                         "capture_graphs": captured,
                         "graphs": graphs if recapture else [], "rebuilt": bool(recapture and data.get("building")),
                         "recordings": row.get("member_recordings", {}) if recapture else {},
                         "replays": b.get("replays", {}) if recapture else {}})
    result = {"version": VERSION, "kind": "parent", "rows": rows, "status": PASS}
    validate(result, data["tx"])
    return result


def validate(result, tx):
    rows = result["rows"]
    if (result["kind"] != "parent" or result["version"] != VERSION or not rows or result["status"] != PASS
            or len({(r["role"], r["rank"]) for r in rows}) != len(rows)):
        raise ValueError("incomplete parent proof")
    for row in rows:
        p = row["proof"]
        required = set(row["required"])
        graph = set(row["graphs"])
        captured = set(row.get("capture_graphs", row["graphs"]))
        if captured - graph or graph and not captured:
            raise ValueError("invalid capture scope")
        if (row["tx"] != tx or not required or len(required) != len(p["required"])
                or type(row["rank"]) is not int or row["rank"] < 0 or type(row["epoch"]) is not int
                or type(row["pid"]) is not int or row["pid"] < 1 or type(row["rebuilt"]) is not bool
                or len(graph) != len(row["graphs"]) or row["rebuilt"] and not graph
                or required != set(row["start"]) or required != set(p["captures"])
                or any(type(n) is not int or n < 0 for field in (row["start"], p["calls"], p["captures"],
                                                                   p["kernel_calls"]) for n in field.values())
                or any(p["captures"][name] > p["calls"][name] for name in required)
                or any(e["symbol"] not in p["kernel_calls"] for e in p["observations"]) or
                len(required) != len(row["required"]) or required != set(p["calls"]) or required != set(p["required"])
                or set(p["in_graph"]) - required or set(p["kernel_calls"]) - required
                or p["errors"] or p["probes"] or p["parameter_misses"] or p["unidentified"] or p["retired_calls"]):
            raise ValueError("invalid parent witness")
        if graph and (graph != set(row["replays"]) or any(type(n) is not int or n <= 0 for n in row["replays"].values())):
            raise ValueError("missing replay of restored graph")
        for key in required:
            if key in p["in_graph"]:
                if not graph:
                    raise ValueError("missing parent graph")
                if row["rebuilt"]:
                    recorded = row["recordings"]
                    if (set(recorded) != captured or any(type(r.get(key)) is not int or r[key] <= 0
                                                       for r in recorded.values())
                            or sum(r[key] for r in recorded.values()) > p["captures"][key]):
                        raise ValueError("missing parent recording for " + key)
            elif p["calls"][key] <= row["start"][key]:
                raise ValueError("parent target was not reached: " + key)
        if set(p["expected_parameters"]) != set(p["kernel_calls"]):
            raise ValueError("missing restored kernel")
        for name, count in p["kernel_calls"].items():
            hits = [e for e in p["observations"] if e["symbol"] == name]
            if (sum(e["count"] for e in hits) != count or p["calls"][name] != count
                    or sum(e["count"] for e in hits if e["capture"]) != p["captures"][name]
                    or count <= 0 and (row["rebuilt"] or name not in p["in_graph"])):
                raise ValueError("parent launch was not identified")
            for event in hits:
                if (not event["binary"] or not event["site"] or event["warmup"] is not False
                        or type(event["capture"]) is not bool or type(event["count"]) is not int or event["count"] <= 0
                        or any(type(event["parameters"].get(k)) is not int or event["parameters"][k] != v
                               for k, v in p["expected_parameters"][name].items())):
                    raise ValueError("restored kernel parameters changed")

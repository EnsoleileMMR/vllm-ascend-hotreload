"""Rollback diagnostics and mandatory scratch recovery proof. No binding capabilities."""
from re import fullmatch

from ..live import trial_state
from ..live.transaction import Uncertain
from ..managed.ipc import encode


def _incomplete():
    return dict(affected_objects=[], parameter_changes=[], scope_complete=False)


def sources(owner):
    """Read only the live undo recipe during rollback preflight. No code or handles."""
    from .base import available
    result = dict(base_available=available(owner) if not owner.layers else [])
    joint = getattr(owner.active, "joint", None)
    if joint:
        from ..live.restored import _parameters
        try:
            result["recovery_parameters"] = {symbol: _parameters(joint, symbol, True) for symbol in joint.launches}
        except (AttributeError, KeyError, TypeError, ValueError):
            # This describes declarations, never the actual capability used for undo.
            result["recovery_parameters"] = None
    return result


def impact(info, rows):
    """Describe the direct parent using already checked rollback preflight replies."""
    try:
        return _impact(info, rows)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return _incomplete()


def _impact(info, rows):
    if not rows or len(info["participants"]) != len(rows):
        return _incomplete()
    spec = info["spec"]
    targets = set(spec.get("targets") or [spec["site"]])
    scope = None
    for i, row in enumerate(rows):
        installed = row.get("active") or {}
        old = info["participants"][i]
        if (row["rank"] != i or old["rank"] != i or row["pid"] != old["pid"]
                or installed.get("digest") != info["published"] or old["binding"] != info["parent_id"]
                or row["lineage"][-2:] != ([info["published"]] if info["parent_id"] == "base"
                                            else [info["parent_id"], info["published"]])):
            return _incomplete()
        active = installed["stats"].get("joint", {})
        affected = targets.union(active.get("helpers", ()), active.get("launches", ()))
        parent = row.get("recovery_parameters", {})
        current = active.get("expected_parameters", {})
        if not isinstance(parent, dict) or set(active.get("launches", ())) != parent.keys():
            return _incomplete()
        # JSON distinguishes bool and int even in unchanged declarations.
        local = encode([sorted(affected), parent, current])
        if scope is not None and local != scope:
            return _incomplete()
        scope = local
    changes = []
    for name in sorted(affected.intersection(parent.keys() | current.keys())):
        previous_args, args = parent.get(name, {}), current.get(name, {})
        for key in sorted(previous_args.keys() | args.keys()):
            a, b = args.get(key), previous_args.get(key)
            if type(a) is not type(b) or a != b:
                changes.append(dict(object=name, field=key, installed=a, parent=b,
                                    comparable=key in args and key in previous_args))
    return dict(affected_objects=sorted(affected), parameter_changes=changes,
                scope_complete=True, scope_source="INSTALLED_BINDINGS",
                parameter_source="DECLARATION", ranks=[r["rank"] for r in rows])


def released(check, current, reply):
    """Join advisory scope only after the controller has verified release."""
    d = reply["transaction"]
    keys = ("affected_objects", "parameter_changes", "scope_complete", "scope_source",
            "parameter_source", "ranks", "point_id", "publication_id")
    if (d["code"] != "ROLLED_BACK" or not all(k in check for k in keys)
            or check["scope_complete"] is not True or check["publication_id"] != current.get("tx_id")
            or check.get("published") != d["prior_version"] or check.get("parent_id") != d["version"]
            or check.get("revision") != d["expected_revision"] or check.get("spec") != current["plan"]["spec"]
            or check["ranks"] != [p["rank"] for p in d["before"]]):
        return _incomplete()
    return {k: check[k] for k in keys}


def graph_scope(before, after, workers):
    """Summarise the exact rows used for recovery, outside the version stamp."""
    ranks = []
    for old, new, worker in zip(before, after, workers):
        graph = worker["graph"]
        delta = new["generation"] - old["generation"]
        count = len(graph.get("entries", {}))
        ranks.append(dict(rank=new["rank"], mode=graph.get("kind"), generation_delta=delta,
                          active_descriptors=count, rebuilt_descriptors=count if delta > 0 else 0))
    modes = {r["mode"] for r in ranks}
    return dict(mode=next(iter(modes)) if len(modes) == 1 else "mixed", by_rank=ranks,
                replay="NOT_OBSERVED", scope="ACTIVE_DESCRIPTORS")


def proof(out, stage, participants):
    """Recompute the attestation before projecting field facts for the caller."""
    if "trial_buffers" not in out:
        return {}
    info = out["trial_buffers"]
    signature = trial_state.attestation(out)
    events = info["events"]
    first, last = events[0], events[-1]
    # The LIGHT driver resets before each wave and the V3 boundary resets
    # after each explicit observation. Neither event releases the binding.
    if (len(participants) != 1 or first["pid"] != participants[0]["pid"] or last["stage"] != stage
            or any(e["stage"] not in ("observation", "light_active") for e in events[1:-1])):
        raise Uncertain("unexpected scratch participant or restoration stage")
    fields = []
    for index, source in enumerate(first["fields"]):
        size, saved = source["bytes"], source["saved"]
        if (type(size) is not int or size < 0 or (size == 0 and saved is not None)
                or (size > 0 and not (isinstance(saved, str) and fullmatch(r"[0-9a-f]{64}", saved)))):
            raise Uncertain("missing scratch checksum")
        edits = [e["fields"][index]["changed"] for e in events[1:]]
        if any(type(v) is not bool for v in edits) or (not size and any(edits)):
            raise Uncertain("inconsistent scratch restoration count")
        fields.append(dict(field=source["field"], bytes=size, binding_only=size == 0,
                           saved=saved, post=last["fields"][index]["post"], version=source["version"],
                           changed_restores=sum(edits)))
    return dict(data_recovery=dict(confirmed=True, stage=stage, rank=0, pid=first["pid"],
                                   released=last["released"], restores=len(events)-1,
                                   before_waves=sum(e["stage"] == "light_active" for e in events),
                                   fields=fields, **signature))

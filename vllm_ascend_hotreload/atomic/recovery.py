"""Bounded public proof for a finished scratch checkpoint. No binding capabilities."""
from re import fullmatch

from ..live import trial_state
from ..live.transaction import Uncertain


def impact(spec, before, installed):
    """The bindings in this transaction, never the global observation registry.

    A complete snapshot may rebind dependencies as well as edited symbols.
    Values here are declarations from the installed plan, not launch samples.
    """
    def joint(row):
        return (row.get("active") or {}).get("stats", {}).get("joint", {})

    targets = set(spec.get("targets") or [spec["site"]])
    scopes = []
    for old, new in zip(before, installed):
        active, previous = joint(new), joint(old)
        affected = targets.union(active.get("helpers", ()), active.get("launches", ()))
        parent = previous.get("expected_parameters", {}) if old.get("active") else new.get("cold_parameters", {})
        current = active.get("expected_parameters", {})
        changes = []
        for name in sorted(affected.intersection(parent.keys() | current.keys())):
            previous_args, args = parent.get(name, {}), current.get(name, {})
            for key in sorted(previous_args.keys() | args.keys()):
                a, b = args.get(key), previous_args.get(key)
                if type(a) is not type(b) or a != b:
                    changes.append(dict(object=name, field=key, installed=a, parent=b,
                                        comparable=key in args and key in previous_args))
        scopes.append(dict(affected_objects=sorted(affected), parameter_changes=changes))
    if not scopes or not all(item == scopes[0] for item in scopes):
        return dict(affected_objects=[], parameter_changes=[], scope_complete=False)
    return dict(scopes[0], scope_complete=True, scope_source="INSTALLED_BINDINGS",
                parameter_source="DECLARATION", ranks=[r["rank"] for r in installed])


def graph_scope(before, after):
    """Inventory after a confirmed transition. No replay inference."""
    ranks = []
    for old, new in zip(before, after):
        delta = new["generation"] - old["generation"]
        ranks.append(dict(rank=new["rank"], mode=new.get("graph_kind"), generation_delta=delta,
                          active_descriptors=new.get("graph_entries"),
                          rebuilt_descriptors=new.get("graph_entries") if delta else 0))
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

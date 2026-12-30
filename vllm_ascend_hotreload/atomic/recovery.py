"""Bounded public proof for a finished scratch checkpoint. No binding capabilities."""
from re import fullmatch

from ..live import trial_state
from ..live.transaction import Uncertain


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

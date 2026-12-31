"""V3 adapter: resolve live sources and authenticate scratch attestations."""
from ..live import trial_state
from ..live.transaction import Uncertain
from ..rollback import evidence
from ..rollback.point import IntegrityError
from ..rollback.evidence import (
    _incomplete as _incomplete,
    impact as impact,
    _impact as _impact,
    released as released,
    graph_scope as graph_scope,
)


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


def proof(out, stage, participants):
    if "trial_buffers" not in out:
        return {}
    signature = trial_state.attestation(out)
    try:
        return evidence.proof(out, stage, participants, signature)
    except IntegrityError as exc:
        raise Uncertain(str(exc)) from exc

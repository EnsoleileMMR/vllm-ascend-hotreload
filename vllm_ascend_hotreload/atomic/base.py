"""An opt-in, short-lived view of named live receivers at a clean startup version."""
from types import SimpleNamespace

from ..live.active_window import function_identity
from ..live.light_owners import check
from ..verifier.model import digest


def entries(owner, names):
    # Only explicit, previously enrolled sites. Never resolve caller-supplied
    # attribute chains, import code from the checkout or keep the last patch.
    if owner.active or owner.layers or owner.pending or owner.tx or owner.role != "worker":
        raise RuntimeError("base observation requires an unpatched worker")
    members = [SimpleNamespace(site=key, target=owner.sites[key])
               for key in names if key in owner.sites]
    if not members:
        return []
    check(owner.runner, owner.worker, members)
    return [(SimpleNamespace(members=members, kind="python"),
             SimpleNamespace(kind="python", recapture=False))]


def describe(view):
    identities = {m.site: digest([id(m.target.owner), function_identity(m.target.method)]) for m in view.members}
    return dict(scope=dict(required=sorted(identities), graphs=[], parameters={}),
                site="base", digest="base", kind="python", identities=identities,
                origin="LIVE_BASE", decode_layers=0, replay=False)

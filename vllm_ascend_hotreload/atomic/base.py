"""Ephemeral views of previously enrolled V0 receivers and terminal dispatch sites."""
import sys
from types import SimpleNamespace
from weakref import ref

from ..live.active_window import function_identity, launcher_identity
from ..live.light_owners import check
from ..verifier.model import digest


def enroll(owner, patch):
    """Remember only identities already approved by the first write from V0.

    Keep weak references, never a recipe, module, patch, executable or device allocation.
    A name alone is not a capability. A compiled holder can bypass run, so do
    not offer a direct observation for such a path.
    """
    joint = getattr(patch, "joint", None)
    if not joint or not joint.launches or owner.role != "worker" or owner.active or owner.layers:
        return
    registry = dict(getattr(owner, "_base_launchers", {}))
    bypass = {row.symbol for row in joint.executors.sites.values()}
    for symbol in joint.launches:
        module, _, name = symbol.rpartition(".")
        live = joint.live.get(module)
        kernel = vars(live).get(name) if live is not None else None
        registry.pop(symbol, None)
        try:
            if not live or live is not sys.modules.get(module):
                continue
            if kernel is None:
                registry[symbol] = (ref(live), None, None, {})
                continue
            if symbol in bypass:
                registry[symbol] = "UNOBSERVABLE"
                continue
            original = joint.recipe.get("original_parameters", {}).get(symbol, {})
            params = {k: v for k, v in original.items() if type(v) is int}
            registry[symbol] = ref(live), ref(kernel), digest(launcher_identity(kernel)), params
        except (AttributeError, TypeError, ValueError, RuntimeError):
            registry[symbol] = "UNOBSERVABLE"
    owner._base_launchers = dict(list(registry.items())[-512:])


def available(owner):
    registry = getattr(owner, "_base_launchers", {})
    return sorted(name for name, entry in registry.items()
                  if isinstance(entry, tuple) and entry[1] and entry[1]() is not None)


def _locate(owner, symbol):
    entry = getattr(owner, "_base_launchers", {}).get(symbol)
    if not entry or isinstance(entry, str):
        return None, entry or "NOT_MANAGED"
    module, _, name = symbol.rpartition(".")
    parent, previous, identity, params = entry
    live = parent()
    if live is None or sys.modules.get(module) is not live:
        return None, "STALE_TARGET"
    if name not in vars(live):
        return None, "NOT_INSTALLED"
    kernel = vars(live)[name]
    if previous is None or kernel is None or previous() is not kernel:
        return None, "STALE_TARGET"
    try:
        if digest(launcher_identity(kernel)) != identity:
            return None, "STALE_TARGET"
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None, "UNOBSERVABLE"
    return SimpleNamespace(target=SimpleNamespace(invoke=SimpleNamespace(jit=kernel, expected=params))), None


def entries(owner, names, gaps=None):
    # Only explicit, previously enrolled sites. Never resolve caller-supplied
    # attribute chains, import code from the checkout or keep the last patch.
    if owner.active or owner.layers or owner.pending or owner.tx or owner.role != "worker":
        raise RuntimeError("base observation requires an unpatched worker")
    members = [SimpleNamespace(site=key, target=owner.sites[key])
               for key in names if key in owner.sites]
    rows, kernels = [], {}
    if members:
        check(owner.runner, owner.worker, members)
        rows.append((SimpleNamespace(members=members, kind="python"),
                     SimpleNamespace(kind="python", recapture=False)))
    for name in names:
        if name in owner.sites:
            continue
        launcher, reason = _locate(owner, name)
        if launcher:
            kernels[name] = launcher
        elif gaps is not None:
            gaps[name] = reason
    if kernels:
        rows.append((SimpleNamespace(required=sorted(kernels), _launchers=kernels, kind="triton"),
                     SimpleNamespace(kind="triton", recapture=False)))
    return rows


def describe(view):
    if view.kind == "triton":
        live = {k: v.target.invoke for k, v in view._launchers.items()}
        scope = dict(required=view.required, graphs=[], parameters={k: v.expected for k, v in live.items()})
        return dict(scope=scope, site="base", digest="base", kind="triton",
                    identities={k: digest(launcher_identity(v.jit)) for k, v in live.items()},
                    origin="LIVE_BASE", decode_layers=0, replay=False)
    identities = {m.site: digest([id(m.target.owner), function_identity(m.target.method)]) for m in view.members}
    return dict(scope=dict(required=sorted(identities), graphs=[], parameters={}),
                site="base", digest="base", kind="python", identities=identities,
                origin="LIVE_BASE", decode_layers=0, replay=False)

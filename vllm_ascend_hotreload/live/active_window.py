"""Ephemeral observation of live bindings. No install, seal, rollback or graph capture."""
from contextlib import ExitStack
import hashlib
import marshal
from types import CodeType

from .definitions import Definitions
from .entry_window import EntryWindow
from .kernel_window import _terminal
from .restored import Restored, helper_binding, python_helpers, requirements
from ..contracts.identity import digest


def programs(owner):
    # A definition snapshot was proved to cover its predecessors. Independent
    # live slots, in contrast, must all be observed, even if last changed in V1.
    if owner.active is None:
        if owner.layers:
            raise RuntimeError("orphan runtime layers")
        return []
    layers = [(p, plan) for p, plan, *_ in owner.layers]
    if isinstance(owner.active, Definitions):
        if any(not isinstance(p, Definitions) for p, _ in layers):
            raise RuntimeError("ambiguous snapshot ownership")
        layers = []
    return [*layers, (owner.active, owner.active_plan)]


def function_identity(fn):
    body = getattr(fn, "__func__", fn)
    code = getattr(body, "__code__", None)
    # Hash the executable itself as well as the actual receiver. Marshal
    # version 2 avoids reference-count-based interning in newer encodings.
    text = hashlib.sha256(marshal.dumps(code, 2)).hexdigest() if isinstance(code, CodeType) else None
    return [id(getattr(fn, "__self__", None)), id(body), id(code), text]


def launcher_identity(kernel):
    terminal = _terminal(kernel)
    return [id(kernel), id(terminal), function_identity(terminal.run), function_identity(getattr(terminal, "fn", None))]


def describe(patch, plan):
    scope = requirements(patch, plan, reverting=False)
    if not patch.installed or not patch.sealed:
        raise RuntimeError("unsealed publication")
    identities = {}
    if plan.kind == "triton":
        for name in patch.required:
            identities[name] = launcher_identity(patch._launchers[name].target.invoke.jit)
    else:
        for item in getattr(patch, "members", (patch,)):
            target = item.target
            identities[item.site] = [id(target.owner), function_identity(target.method)]
        joint = getattr(patch, "joint", None)
        if joint:
            for name, module, key, _ in python_helpers(joint):
                owner, fn = helper_binding(joint, module, key)
                identities[name] = [id(owner), function_identity(fn)]
            if set(getattr(joint, "helpers", {})) - set(identities):
                raise ValueError("unsupported helper in the active version")
            for name in joint.launches:
                module, _, key = name.rpartition(".")
                identities[name] = launcher_identity(vars(joint.live[module])[key])
    if set(scope["required"]) != set(identities):
        raise RuntimeError("incomplete binding inventory")
    return dict(scope=scope, site=patch.site, digest=patch.digest, kind=plan.kind,
                identities={key: digest(value) for key, value in identities.items()},
                decode_layers=getattr(plan, "decode_layers", 0), replay=bool(plan.recapture))


def slots(owner):
    return [describe(*entry) for entry in programs(owner)]


class _Entries:
    """A single local-event tool per participant, even for many active slots."""

    def __init__(self, stack):
        self.window = EntryWindow()
        stack.callback(self.window.close)
        self.enabled = self.window.claim()
        self.targets = {}

    def watch(self, fn, owners, count):
        previous, callbacks = self.targets.setdefault(id(fn.__code__), (fn, {}))
        if (previous is not fn or callbacks.keys() & owners.keys()
                or (None in owners or None in callbacks) and len(owners) + len(callbacks) != 1):
            raise ValueError("ambiguous live receiver")
        callbacks.update(dict.fromkeys(owners, count))

    @staticmethod
    def dispatch(callbacks):
        def hit(receiver):
            observe = callbacks.get(None if receiver is None else id(receiver))
            if observe is not None:
                observe(receiver)
        return hit

    def arm(self):
        for fn, callbacks in self.targets.values():
            self.window.add(fn, fn.__code__, None not in callbacks, self.dispatch(callbacks))


def _retired(watch, patch, plan, only=None):
    """Check obsolete terminal paths without extending any binding's lifetime."""
    if plan.kind == "triton":
        for _, _, old, new in getattr(patch, "_bindings", ()):
            name = new.target.symbol
            if name in patch.required and (only is None or name in only):
                watch.add(name, old, retired=True)
    joint = getattr(patch, "joint", None)
    if not joint:
        return
    # Aliases and module slots for this predecessor are already owned by
    # the undo record. An anchored (consumed) undo no longer retains them.
    for old, new, name in getattr(joint, "replacements", {}).values():
        if (only is None or name in only) and old is not new and callable(getattr(old, "run", None)):
            watch.add(name, old, retired=True)


class Window:
    def __init__(self, owner, key):
        self.owner, self.key = owner, key
        self.stack = ExitStack()
        self.probes = []

    def start(self):
        owner = self.owner
        entries = programs(owner)
        if owner.role == "worker" and any(plan.recapture for _, plan in entries):
            self.stack.enter_context(owner.graphs.replay_probe())
        shared = _Entries(self.stack) if sum(p.kind != "triton" for _, p in entries) > 1 else None
        for patch, plan in entries:
            observation = Restored(patch, plan, reverting=False)
            self.stack.callback(observation.close)
            _retired(observation.kernels, patch, plan)
            observation.start(patch, entries=shared)
            self.probes.append(observation)
        if shared:
            shared.arm()

    def finish(self):
        self.stack.close()
        return [entry.snapshot() for entry in self.probes], any(p.fallback for p in self.probes)


def observe(owner, phase, data):
    """Called through existing rank-acknowledged management collectives."""
    tx = data["tx"]
    current = getattr(owner, "_active_window", None)
    if (not owner.managed or not tx or owner.stage != "clean" or owner.pending or owner.tx
            or owner.recovery_tx or owner.parent_probe or owner.replay or owner.observer):
        raise RuntimeError("verification outside a stable window")
    if phase == "active-open":
        if current is not None:
            raise RuntimeError("a verification window is already open")
        before = owner.status()
        inventory = slots(owner)
        win = Window(owner, tx)
        try:
            win.start()
        except BaseException:
            win.stack.close()
            raise
        owner._active_window = win
        return {**before, "active_slots": inventory, "observed_tx": tx, "entered": True}
    if phase != "active-close" or current is None or current.key != tx:
        raise RuntimeError("missing or stale verification window")
    evidence, recheck = current.finish()
    del owner._active_window
    return {**owner.status(), "active_slots": slots(owner), "observed_tx": tx, "live_proofs": evidence,
            "recheck": recheck, "synced": True}

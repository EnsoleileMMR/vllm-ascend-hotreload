"""Reversible function-code swaps, with receiver probes only while admission is shut."""
import ast
from contextlib import contextmanager
import inspect
from pathlib import Path
import types
from uuid import uuid4

from ..managed.source import _compile_body, _definition
from ..live_scheduler import _inspecting


class _Member:
    def __init__(self, target, site):
        self.target, self.site = target, site
        self.calls = self.capture_calls = self.errors = 0
        self.installed = False

    def install(self):
        self.installed = True

    def restore(self):
        self.installed = False


class _Probe:
    """Observe entry to the actual body, including cached methods and imported aliases.

    A temporary global is scoped to one function in the already loaded module.
    Its unique name and the instrumented bytecode are both retired before serving.
    """

    def __init__(self, fn, factory, bound, *, device=True, budget=None):
        self.name = "_ascend_hr_hit_" + uuid4().hex
        self.globals = fn.__globals__
        self.members = {}
        self.bound = bound
        self.capture = None
        if device:
            import torch
            self.capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        node = ast.parse(factory.source).body[0]
        if budget is not None:
            node = self.instrument(fn, factory, node, budget)
        receiver = (node.args.posonlyargs + node.args.args)[0].arg if bound else ""
        call = ast.parse(f"{self.name}({receiver})").body[0]
        node.body.insert(int(ast.get_docstring(node) is not None), call)
        self.code = _compile_body(node, factory.identity, factory.code.co_filename)
        if self.code.co_freevars != factory.code.co_freevars or self.name in self.globals:
            raise ValueError("incompatible entry probe")

    def add(self, member):
        key = id(member.target.method.__self__) if self.bound else None
        if key in self.members:
            raise ValueError("cannot attribute a shared static method to individual receivers")
        self.members[key] = member

    def __call__(self, owner=None):
        if _inspecting.get():
            return
        member = self.members.get(id(owner) if self.bound else None)
        if member is None or not member.installed:
            # Let every rank finish its canary, then fail the transaction.
            next(iter(self.members.values())).errors += 1
            return
        member.calls += 1
        # Optional V3 fallback, only on the existing temporary entry probe.
        observer = getattr(self, "argument_observer", None)
        if observer is not None:
            import sys
            try:
                observer(member.site, sys._getframe(1))
            except Exception:
                member.errors += 1
        if self.capture and self.capture():
            if member.target.in_model:
                member.capture_calls += 1
            else:
                member.errors += 1

    def install(self):
        if self.name in self.globals:
            raise RuntimeError("entry probe name collision")
        self.globals[self.name] = self

    def remove(self):
        if self.globals.get(self.name) is not self:
            raise RuntimeError("entry probe ownership lost")
        del self.globals[self.name]


class _DiffProbe(_Probe):
    """One counter vector per definition, shared by all of its receivers."""

    def instrument(self, fn, factory, node, budget):
        from ..managed.planner import digest
        from ..managed.source import _installed_node, _tree_hash
        from .diff_coverage import Instrument, Limit
        old = _installed_node(fn)
        if _tree_hash(old) != factory.identity["before"]:
            raise ValueError("coverage parent changed")
        self.symbol = factory.identity["module"] + "." + factory.identity["qualname"]
        try:
            plan = Instrument(self.name, old, node, budget)
            self.schema, self.counts = plan.schema, plan.counts
        except (Limit, RecursionError):
            # Discard the entire partially rewritten tree.
            node = ast.parse(factory.source).body[0]
            self.schema = dict(before=factory.identity["before"], after=_tree_hash(node), points=[], edit_id=digest([]),
                               omitted=[dict(path="body", reason="LIMIT")])
            self.counts = []
        return node

    def __call__(self, owner=None, slot=None, flag=True):
        if slot is None:
            return super().__call__(owner)
        if not _inspecting.get():
            self.counts[slot] += 1
        return flag


def _compiled_body(function, identity):
    """Reject prior monkeypatches, including ones preserving metadata and source locations."""
    filename = inspect.getsourcefile(function)
    tree = compile(Path(filename).read_bytes(), filename, "exec", dont_inherit=True)
    for component in identity["qualname"].split("."):
        options = [c for c in tree.co_consts if isinstance(c, types.CodeType) and c.co_name == component]
        if len(options) != 1:
            raise ValueError("ambiguous source definition")
        tree = options[0]
    if tree != function.__code__:
        raise ValueError("live bytecode differs from the installed baseline")


def _receiver(target):
    """Require the original class descriptor or direct module binding."""
    if type(target.owner) is types.ModuleType:
        return _definition(vars(target.owner)[target.name])
    if target.name in vars(target.owner):
        raise ValueError("an instance already overrides the selected definition")
    raw = target.base_method() if target.delegates else inspect.getattr_static(type(target.owner), target.name)
    func = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
    method = target.method
    if not inspect.isfunction(func) or getattr(method, "__func__", method) is not func:
        raise ValueError("descriptor or receiver changed")
    return _definition(method)


class Definitions:
    """A shared method is changed once. Every registered receiver must still execute.

    Each patch holds the old code, the new code and the exact Python function.
    Merely restoring an instance attribute would leave stale bound references.
    """

    def __init__(self, plan, sites, factories, bundle=None, *, standby=None, prior=None, roots=(),
                 diff_coverage=False, plain=False):
        if plain and diff_coverage:
            raise ValueError("plain installation cannot include coverage")
        from .packages import _pin
        self.site = plan.site
        self.variant = self.digest = plan.variant
        self.capture_owners = plan.capture_owners
        self.members = []
        self.bodies = []
        self.changes = {}
        self.probes = {}
        self.probe_specs = {}
        self.diff = {}
        if diff_coverage:
            from .diff_coverage import MAX_SLOTS
            budget = MAX_SLOTS
        self.pins = []
        self.sealed = self.installed = False
        owners = {}
        for key in plan.targets:
            target = sites[key]
            factory = factories[key]
            original = _receiver(target)
            if owners.setdefault(factory, original) is not original:
                raise ValueError("one source definition resolved to different functions")
            if original not in self.changes:
                factory(target.method)  # recheck signature, guards, class closure and source
                if not factory.identity.get("parent"):
                    _compiled_body(original, factory.identity)
                code = factory.code
                if code.co_freevars != original.__code__.co_freevars:
                    raise ValueError("incompatible method closure")
                self.pins.append(_pin(code.co_filename, factory.source + "\n"))
                self.changes[original] = (original.__code__, code)
                bound, device = inspect.ismethod(target.method), not key.startswith("engine.")
                if diff_coverage:
                    probe = _DiffProbe(original, factory, bound, device=device, budget=budget)
                    self.diff[probe.symbol] = probe
                    budget -= len(probe.counts)
                    self.probes[original] = probe
                elif not plain:
                    self.probes[original] = _Probe(original, factory, bound, device=device)
                # Only scalar metadata survives sealing. A recovery observer
                # can be reconstructed from the pinned body under admission.
                self.probe_specs[original] = (factory.identity["qualname"], bound, device)
            elif self.changes[original][1] is not factory.code:
                raise ValueError("conflicting edits to one definition")
            self.bodies.append(original)
            member = _Member(target, key)
            if not plain:
                self.probes[original].add(member)
            self.members.append(member)
        self.written = set()
        self.observed = set()
        self.entry_window = None
        self.monitored = False
        self.monitor_errors = self.retired_calls = 0
        self.joint = None
        if bundle:
            from .joint import Joint
            graph_roots = {f.identity["module"] + "." + f.identity["qualname"] for key, f in factories.items()
                           if key in plan.capture_targets}
            self.joint = Joint(bundle, graph_roots, standby=None if plan.recapture else standby,
                               revision=plan.variant, prior=prior, sites=sites, roots=roots, plain=plain)

    @property
    def calls(self):
        return sum(m.calls for m in self.members)

    def covers(self, previous):
        """The previous layer may be hidden only under its exact successor."""
        return (isinstance(previous, Definitions) and (self.joint.prior if self.joint else None) is previous.joint
                and previous.installed and previous.sealed and not previous.observed
                and previous.written == previous.changes.keys()
                and all(fn in self.changes and self.changes[fn][0] is code
                        for fn, (_, code) in previous.changes.items()))

    @property
    def capture_members(self):
        return tuple(m for m in self.members if m.target.in_model)

    @property
    def capture_vector(self):
        return tuple(m.capture_calls for m in self.capture_members)

    @property
    def capture_calls(self):
        return sum(self.capture_vector)

    def _owned(self):
        if self.joint and not self.joint.owned():
            return False
        for member, original in zip(self.members, self.bodies):
            if _receiver(member.target) is not original:
                return False
        for fn, pair in self.changes.items():
            expected = pair[int(fn in self.written)]
            if fn in self.observed:
                probe = self.probes[fn]
                if probe.globals.get(probe.name) is not probe:
                    return False
                if fn in self.written:
                    expected = probe.code
            if fn.__code__ is not expected:
                return False
        return True

    def use_local_events(self):
        from .entry_window import EntryWindow
        self.entry_window = window = EntryWindow()
        self.monitored = window.claim()
        if self.monitored:
            for fn, (_, code) in self.changes.items():
                probe = self.probes[fn]
                window.add(fn, code, probe.bound, probe)
                window.add(fn, self.changes[fn][0], probe.bound, self._retired)

    def _retired(self, owner):
        if not _inspecting.get():
            self.retired_calls += 1

    def _close_window(self):
        if self.entry_window is not None:
            self.entry_window.close()
            self.monitor_errors += self.entry_window.errors
            self.entry_window = None

    def install(self):
        if self.installed or not self._owned():
            raise RuntimeError("definition changed before install")
        if self.joint:
            self.joint.install(not self.sealed)
            if self.sealed and not self.joint.sealed:
                self.joint.seal()
        for fn, (_, updated) in self.changes.items():
            if fn not in self.written:
                if not self.sealed and not self.monitored:
                    self.probes[fn].install()
                    self.observed.add(fn)
                    updated = self.probes[fn].code
                fn.__code__ = updated
                self.written.add(fn)
        if not self.sealed:
            for member in self.members:
                if not member.installed:
                    member.install()
        self.installed = True

    def install_plain(self):
        """Bind the actual implementation directly. No entry window or observer code."""
        if self.installed or self.sealed or self.diff or self.monitored or self.observed or not self._owned():
            raise RuntimeError("not a fresh reversible definition")
        self.probes.clear()
        self._atomic_binding = True
        self.sealed = True
        self.install()
        if not self._owned():
            raise RuntimeError("definition ownership changed during installation")

    def seal(self):
        """Drop all entry probes before the final canary and reopening."""
        if not self.installed or self.sealed or not self._owned():
            raise RuntimeError("definition probe drifted")
        for member in reversed(self.members):
            member.restore()
        self._close_window()
        for fn, (_, updated) in self.changes.items():
            if fn in self.observed:
                fn.__code__ = updated
                self.probes[fn].remove()
                self.observed.remove(fn)
        if self.joint:
            self.joint.seal()
        self.diff.clear()
        self.sealed = True
        self.probes.clear()
        if not self._owned():
            raise RuntimeError("definition owner changed while removing probes")

    def observe_restored(self, stack, active, *, reverting, only=None):
        """Observe restored bodies on interpreters without a free PEP 669 slot.

        An instance wrapper could bypass a saved bound method or shadow the
        scheduler's own schedule binding. Preserve that descriptor identity,
        and register each temporary body with its actual owner until close.
        """
        from ..managed.source import _installed_node

        if active and (not isinstance(active, Definitions) or not active.sealed or active.observed
                       or active.probes or not active._owned()):
            raise RuntimeError("invalid owner for restored body")
        pins = dict(zip(active.changes, active.pins)) if active else {}
        probes = {}
        observations = []
        selected = {fn for fn, member in zip(self.bodies, self.members)
                    if only is None or member.site in only}
        for fn, (prior, installed) in self.changes.items():
            if fn not in selected:
                continue
            code = prior if reverting else installed
            if fn.__code__ is not code:
                raise RuntimeError("restored code identity changed")
            name, bound, device = self.probe_specs[fn]
            identity = {"qualname": name}
            if fn in pins:
                pin = pins[fn]
                if active.changes[fn][1] is not code or pin.entry[3] != code.co_filename:
                    raise RuntimeError("restored pin does not match installed body")
                source = pin.text
            else:
                _compiled_body(fn, identity)
                source = ast.unparse(_installed_node(fn))
            factory = types.SimpleNamespace(identity=identity, source=source, code=code)
            probes[fn] = _Probe(fn, factory, bound, device=device)
        for fn, member in zip(self.bodies, self.members):
            if fn not in selected:
                continue
            if _receiver(member.target) is not fn:
                raise RuntimeError("different restored receiver")
            observed = _Member(member.target, member.site)
            probes[fn].add(observed)
            observations.append(observed)
            observed.install()
            stack.callback(observed.restore)
        for fn, probe in probes.items():
            probe.install()
            stack.callback(self._close_restored, fn, probe, fn.__code__, active if fn in pins else None)
            if fn in pins:
                active.probes[fn] = probe
                active.observed.add(fn)
            fn.__code__ = probe.code
        return observations

    @staticmethod
    def _close_restored(fn, probe, code, active):
        if (fn.__code__ is not probe.code or active and active.probes.get(fn) is not probe):
            raise RuntimeError("lost restored body observer")
        fn.__code__ = code
        probe.remove()
        if active:
            active.observed.remove(fn)
            del active.probes[fn]

    def _prepare_recovery_probes(self):
        from types import SimpleNamespace
        if self.probes or len(self.pins) != len(self.changes):
            raise RuntimeError("unexpected verification state")
        for (fn, (_, current)), pin in zip(self.changes.items(), self.pins):
            name, bound, device = self.probe_specs[fn]
            if pin.entry[3] != current.co_filename:
                raise RuntimeError("recovery source does not belong to the running code")
            factory = SimpleNamespace(identity={"qualname": name}, source=pin.text, code=current)
            self.probes[fn] = _Probe(fn, factory, bound, device=device)
        for fn, member in zip(self.bodies, self.members):
            self.probes[fn].add(member)

    @contextmanager
    def observe_recovery(self):
        """Measure the recovered graph after an interrupted rollback, under drain."""
        if not self.installed or not self.sealed or not self._owned() or self.observed:
            raise RuntimeError("recovery requires an intact sealed publication")
        try:
            self._prepare_recovery_probes()
            if self.joint:
                self.joint.reprobe()
            for member in self.members:
                if member.target.in_model:
                    member.calls = member.capture_calls = member.errors = 0
                member.install()
            for fn, probe in self.probes.items():
                probe.install()
                self.observed.add(fn)
                fn.__code__ = probe.code
            yield
            j = self.joint
            if (any(m.errors for m in self.members) or j and
                    (j.unidentified or j.retired_calls or j.parameter_misses
                     or sum(j.binaries.values()) != sum(j.launches.values()))):
                raise RuntimeError("invalid execution while recovering graph")
        finally:
            for member in self.members:
                member.restore()
            for fn in tuple(self.observed):
                if fn.__code__ is not self.probes[fn].code:
                    raise RuntimeError("recovery probe ownership lost")
                fn.__code__ = self.changes[fn][1]
                self.probes[fn].remove()
                self.observed.remove(fn)
            self.probes.clear()
            if self.joint:
                self.joint.seal()
            if not self._owned():
                raise RuntimeError("definition drift during recovery")

    def restore(self):
        if getattr(self, "anchored", False):
            raise RuntimeError("stable parent cannot be undone")
        self._close_window()
        if not self._owned():
            raise RuntimeError("definition ownership lost")
        # An escaped declaration without a predecessor must leave the sealed
        # version intact. Check the entire undo set before changing any body.
        checked = bool(self.joint and self.joint.sealed and self.joint.installed)
        if checked:
            self.joint.prepare_restore()
        self.installed = False
        for member in reversed(self.members):
            member.restore()
        for fn, (before, _) in reversed(self.changes.items()):
            if fn in self.written:
                fn.__code__ = before
                self.written.remove(fn)
            if fn in self.observed:
                self.probes[fn].remove()
                self.observed.remove(fn)
        if self.joint:
            self.joint.restore(checked=checked)
        if not self._owned():
            raise RuntimeError("failed to restore original code")

    def stats(self):
        return {
            "strategy": "joint_update" if self.joint else "swap_definition",
            **({"joint": self.joint.stats()} if self.joint else {}),
            "definitions": len(self.changes), "sealed": self.sealed,
            "calls": self.calls, "errors": sum(m.errors for m in self.members) + self.monitor_errors,
            "retired_calls": self.retired_calls,
            "monitor": self.monitored, "probes": len(self.observed) + int(self.entry_window is not None),
            "installed": self.installed, "current": self.installed and self._owned(),
            "capture_calls": self.capture_calls,
            "member_calls": [m.calls for m in self.members],
            "member_captures": [m.capture_calls for m in self.members],
        }

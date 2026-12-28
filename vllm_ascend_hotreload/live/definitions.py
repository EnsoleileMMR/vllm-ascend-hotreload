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
                 diff_coverage=False):
        from .packages import _pin
        self.site = plan.site
        self.variant = self.digest = plan.variant
        self.capture_owners = plan.capture_owners
        self.members = []
        self.bodies = []
        self.changes = {}
        self.probes = {}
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
                else:
                    self.probes[original] = _Probe(original, factory, bound, device=device)
            elif self.changes[original][1] is not factory.code:
                raise ValueError("conflicting edits to one definition")
            self.bodies.append(original)
            member = _Member(target, key)
            self.probes[original].add(member)
            self.members.append(member)
        self.written = set()
        self.observed = set()
        self.joint = None
        if bundle:
            from .joint import Joint
            graph_roots = {f.identity["module"] + "." + f.identity["qualname"] for key, f in factories.items()
                           if key in plan.capture_targets}
            self.joint = Joint(bundle, graph_roots, standby=None if plan.recapture else standby,
                               revision=plan.variant, prior=prior, sites=sites, roots=roots)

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
            probe = self.probes[fn]
            if fn in self.observed and probe.globals.get(probe.name) is not probe:
                return False
            expected = probe.code if fn in self.observed and fn in self.written else pair[int(fn in self.written)]
            if fn.__code__ is not expected:
                return False
        return True

    def install(self):
        if self.installed or not self._owned():
            raise RuntimeError("definition changed before install")
        if self.joint:
            self.joint.install(not self.sealed)
        for fn, (_, updated) in self.changes.items():
            if fn not in self.written:
                if not self.sealed:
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

    def seal(self):
        """Drop all entry probes before the final canary and reopening."""
        if not self.installed or self.sealed or not self._owned():
            raise RuntimeError("definition probe drifted")
        for member in reversed(self.members):
            member.restore()
        for fn, (_, updated) in self.changes.items():
            fn.__code__ = updated
            self.probes[fn].remove()
            self.observed.remove(fn)
        if self.joint:
            self.joint.seal()
        self.diff.clear()
        self.sealed = True
        if not self._owned():
            raise RuntimeError("definition owner changed while removing probes")

    @contextmanager
    def observe_recovery(self):
        """Measure the recovered graph after an interrupted rollback, under drain."""
        if not self.installed or not self.sealed or not self._owned() or self.observed:
            raise RuntimeError("recovery requires an intact sealed publication")
        try:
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
            if self.joint:
                self.joint.seal()
            if not self._owned():
                raise RuntimeError("definition drift during recovery")

    def restore(self):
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
            "calls": self.calls, "errors": sum(m.errors for m in self.members),
            "installed": self.installed, "current": self.installed and self._owned(),
            "capture_calls": self.capture_calls,
            "member_calls": [m.calls for m in self.members],
            "member_captures": [m.capture_calls for m in self.members],
        }

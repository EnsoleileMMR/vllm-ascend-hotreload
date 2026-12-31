"""Reversible function-code swaps, with receiver probes only while admission is shut."""
import ast
import inspect
import types
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .discovery import ClassBody
from ..live_scheduler import _inspecting
from ..managed.source import _compile_body, _definition


class _Member:
    def __init__(self, target, site):
        self.target, self.site = target, site
        self.python_calls = self.python_captures = self.errors = 0
        self.direct = None
        self.observe_args = None
        self.installed = False

    @property
    def calls(self):
        return self.python_calls + (sum(self.direct[0].values()) if self.direct else 0)

    @property
    def capture_calls(self):
        return self.python_captures + (sum(self.direct[1].values()) if self.direct else 0)

    def install(self):
        self.installed = True

    def restore(self):
        self.installed = False


class _Probe:
    """Observe entry to the actual body, including cached methods and imported aliases.

    A temporary global is scoped to one function in the already loaded module.
    Its unique name and the instrumented bytecode are both retired before serving.
    """

    def __init__(self, fn, bound, identity, node, code, *, device=True, branches=None, scratch=None, direct=None):
        from .branch_calls import observe_selection, observe_workspace
        self.name = "_ascend_hr_hit_" + uuid4().hex
        self.globals = fn.__globals__
        self.members = {}
        self.bound = bound
        self.direct = direct
        self.function = fn
        self.receiver_type = None
        self.capture = None
        if device:
            import torch
            self.capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        self.branch_reads = observe_selection(node, identity, self.name, branches) if branches else {}
        self.workspace_reads = Counter()
        if scratch:
            observe_workspace(node, identity, self.name, scratch)
        receiver = (node.args.posonlyargs + node.args.args)[0].arg if bound or direct else ""
        call = ast.increment_lineno(ast.parse(f"{self.name}({receiver})"), node.lineno - 1).body[0]
        node.body.insert(int(ast.get_docstring(node) is not None), call)
        self.code = _compile_body(node, identity, code.co_filename)
        if self.code.co_freevars != code.co_freevars or self.name in self.globals:
            raise ValueError("incompatible entry probe")

    def select(self, symbol, kernel):
        self.branch_reads[symbol] += 1
        return kernel

    def workspace(self, symbol, owner, value):
        member = self.members.get(id(owner))
        if not _inspecting.get() and member and member.installed:
            self.workspace_reads[symbol, member.site.rpartition(".")[0]] += 1
        return value

    def add(self, member):
        key = id(member.target.method.__self__) if self.bound else None
        if key in self.members:
            raise ValueError("cannot attribute a shared static method to individual receivers")
        self.members[key] = member

    def __call__(self, owner=None):
        if _inspecting.get():
            return
        member = self.members.get(id(owner) if self.bound else None)
        if (member is None or not member.installed
                or self.direct and not self.direct.accepts(owner, self.function)):
            # Let every rank finish its canary, then fail the transaction.
            next(iter(self.members.values())).errors += 1
            return
        if self.direct and self.receiver_type is None:
            # A sample, not a census. Never keep the receiver or its tensors.
            cls = type(owner)
            self.receiver_type = (cls.__module__ + "." + cls.__qualname__)[:256]
        member.python_calls += 1
        if self.capture and self.capture():
            if member.target.in_model:
                member.python_captures += 1
                if member.observe_args is not None:
                    # Read the real call's metadata before the body rebinds
                    # arguments. The observer never keeps a frame or tensor.
                    import sys
                    member.observe_args(sys._getframe(1).f_locals)
            else:
                member.errors += 1

    def install(self):
        if self.name in self.globals:
            raise RuntimeError("entry probe name collision")
        self.receiver_type = None
        self.globals[self.name] = self

    def remove(self):
        if self.globals.get(self.name) is not self:
            raise RuntimeError("entry probe ownership lost")
        del self.globals[self.name]


def _compiled_body(function, identity, compiled_files=None):
    """Reject prior monkeypatches, including ones preserving metadata and source locations."""
    filename = inspect.getsourcefile(function)
    tree = compiled_files.get(filename) if compiled_files is not None else None
    if tree is None:
        tree = compile(Path(filename).read_bytes(), filename, "exec", dont_inherit=True)
        if compiled_files is not None:
            compiled_files[filename] = tree
    for component in identity["qualname"].split("."):
        options = [c for c in tree.co_consts if isinstance(c, types.CodeType) and c.co_name == component]
        if len(options) != 1:
            raise ValueError("ambiguous source definition")
        tree = options[0]
    if tree != function.__code__:
        raise ValueError("live bytecode differs from the installed baseline")


def _receiver(target):
    """Require the original class descriptor or direct module binding."""
    if type(target.owner) is types.ModuleType or isinstance(target, ClassBody):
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
    """A shared method is changed once. Track every registered receiver separately.

    Each patch holds the old code, the new code and the exact Python function.
    Merely restoring an instance attribute would leave stale bound references.
    """

    aot = None
    jit_observers = None

    def __init__(self, plan, sites, factories, bundle=None, *, standby=None, prior=None, roots=()):
        from .branch_calls import direct_branches, peer_kernels
        from .packages import RevisionSources
        if bundle:
            from .jit_scope import observers
            self.jit_observers = observers(bundle, ((k, factories[k].identity) for k in plan.targets))
        branches = (direct_branches(bundle, eager=bool(self.jit_observers) and not plan.recapture)
                    if bundle and "recompile_aot" not in plan.actions else {})
        self.branch_peers = peer_kernels(bundle) if branches else {}
        self.site = plan.site
        self.variant = self.digest = plan.variant
        self.capture_owners = plan.capture_owners
        self.members = []
        self.bodies = []
        self.changes = {}
        self.device_checks = {}
        self.probes = {}
        self.sources = RevisionSources(factories, bundle)
        self.sealed = self.installed = False
        owners, applied, compiled_files, file_hashes = {}, {}, {}, {}
        for key in plan.targets:
            target = sites[key]
            factory = factories[key]
            if bundle and isinstance(target, ClassBody):
                raise ValueError("joint updates require concrete receivers")
            original = _receiver(target)
            if owners.setdefault(factory, original) is not original:
                raise ValueError("one source definition resolved to different functions")
            if original not in self.changes:
                factory(target.method, file_hashes=file_hashes)  # recheck signature, guards, closure and source
                if not factory.identity.get("parent"):
                    _compiled_body(original, factory.identity, compiled_files)
                identity = factory.identity
                node = self.sources.parse(identity["module"], identity["qualname"], factory.source).body[0]
                code = _compile_body(node, identity, self.sources.filename)
                if code.co_freevars != original.__code__.co_freevars:
                    raise ValueError("incompatible method closure")
                applied[original] = factory
                self.changes[original] = (original.__code__, code)
                self.probes[original] = _Probe(original, inspect.ismethod(target.method), identity, node, code,
                                               device=not key.startswith("engine."), branches=branches,
                                               scratch=(bundle or {}).get("owned_state"),
                                               direct=target if isinstance(target, ClassBody) else None)
            elif applied[original] is not factory:
                raise ValueError("conflicting edits to one definition")
            self.bodies.append(original)
            member = _Member(target, key)
            self.probes[original].add(member)
            self.members.append(member)
        self.written = set()
        self.observed = set()
        from .graph_runtime import CAPTURE_DRIVER
        self.capture_driver = next((m for m in self.members if m.site == CAPTURE_DRIVER and m.target.in_model), None)
        self.driver_calls = 0
        self.joint = None
        if bundle:
            from .joint import Joint
            graph_roots = {f.identity["module"] + "." + f.identity["qualname"] for key, f in factories.items()
                           if key in plan.capture_targets}
            drivers = {f.identity["module"] + "." + f.identity["qualname"] for key, f in factories.items()
                       if key == CAPTURE_DRIVER and self.capture_driver}
            self.joint = Joint(bundle, graph_roots, sources=self.sources, standby=None if plan.recapture else standby,
                               revision=plan.variant, prior=prior, sites=sites, roots=roots, drivers=drivers,
                               compiled="recompile_aot" in plan.actions)

            # A stored program may permanently bypass the unchanged setup
            # method. Count an observed dispatch at its unique owner site.
            for member in self.members:
                member.direct = self.joint.saved.counters.get(member.site)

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
        return tuple(m for m in self.members if m.target.in_model and m is not self.capture_driver)

    @property
    def capture_vector(self):
        return tuple(m.capture_calls for m in self.capture_members)

    @property
    def capture_calls(self):
        return sum(self.capture_vector)

    def inactive_receivers(self):
        """A fused path can bypass mix() on all but the first or final layer."""
        inactive = {}
        for probe in getattr(self, "probes", {}).values():
            if not probe.bound or len(probe.members) < 2:
                continue
            live = {}
            for m in probe.members.values():
                if m.capture_calls:
                    live.setdefault(type(m.target.owner), m.site)
            for m in probe.members.values():
                peer = live.get(type(m.target.owner))
                if peer and not m.capture_calls and m.target.in_model and m is not self.capture_driver:
                    inactive[m.site] = peer
        return inactive

    def _owned(self):
        if self.aot and not self.aot.current():
            return False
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
            self.joint.install(not self.sealed and not self.aot)
        for fn, (_, updated) in self.changes.items():
            if fn not in self.written:
                if not self.sealed and not self.aot:
                    self.probes[fn].install()
                    self.observed.add(fn)
                    updated = self.probes[fn].code
                fn.__code__ = updated
                self.written.add(fn)
        if not self.sealed:
            for member in self.members:
                if not member.installed:
                    member.install()
        elif self.aot:
            self.aot.rebind()
        self.installed = True

    def seal(self):
        """Drop all entry probes before the final canary and reopening."""
        if not self.installed or self.sealed or not self._owned():
            raise RuntimeError("definition probe drifted")
        if self.aot and not self.aot.attached:
            raise RuntimeError("AOT artifact is not bound")
        if self.aot:
            self.aot.seal()
        for member in reversed(self.members):
            member.restore()
        for fn, (_, updated) in self.changes.items():
            if self.aot:
                continue
            fn.__code__ = updated
            self.probes[fn].remove()
            self.observed.remove(fn)
        if self.joint:
            self.joint.seal()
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
                    member.python_calls = member.python_captures = member.errors = 0
                    if member.direct:
                        for counts in member.direct:
                            counts.clear()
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
        if self.aot:
            self.aot.restore()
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
        joint = self.joint.stats() if self.joint else None
        samples = {p.members[None].site: p.receiver_type for p in getattr(self, "probes", {}).values()
                   if p.direct and p.receiver_type and p.members[None].python_calls}
        if joint:
            reads = {key: n for probe in self.probes.values() for key, n in probe.branch_reads.items()}
            # A missing peer is never evidence of a successful update. Leave
            # the original launch obligation in force when no peer ran.
            for key, group in getattr(self, "branch_peers", {}).items():
                if reads.get(key) == 0 and not any(joint["launches"].get(k) for k in group if k != key):
                    del reads[key]
            if reads:
                joint["branch_reads"] = reads
            if joint.get("workspaces"):
                uses = Counter()
                for probe in self.probes.values():
                    uses.update(probe.workspace_reads)
                joint["workspaces"] = [
                    dict(row, reads=uses[row["symbol"], row["owner"]]) if row["operation"] == "add" else row
                    for row in joint["workspaces"]]
        return {
            "strategy": "joint_update" if self.joint else "swap_definition",
            **({"receiver_type_sample": samples} if samples else {}),
            **({"aot": self.aot.report()} if self.aot else {}),
            **({"device_checks": {k: dict(v) for k, v in self.device_checks.items()}} if self.device_checks else {}),
            **({"joint": joint} if joint else {}),
            **({"jit_observers": self.jit_observers} if self.jit_observers else {}),
            "definitions": len(self.changes), "sealed": self.sealed,
            "calls": self.calls, "errors": sum(m.errors for m in self.members),
            "installed": self.installed, "current": self.installed and self._owned(),
            "capture_calls": self.capture_calls,
            **({"member_recordings": self.member_recordings} if getattr(self, "member_recordings", None) else {}),
            **({"driver_calls": self.driver_calls} if self.capture_driver else {}),
            "member_calls": [m.calls for m in self.members],
            **({"python_member_calls": [m.python_calls for m in self.members],
                "python_member_captures": [m.python_captures for m in self.members]}
               if joint and joint.get("saved_dispatches") else {}),
            "member_captures": [m.capture_calls for m in self.members],
        }

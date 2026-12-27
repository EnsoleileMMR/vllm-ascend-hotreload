"""Reversible function-code swaps, with receiver probes only while admission is shut."""
import inspect
from pathlib import Path
import types

from .sites import Binding
from ..managed.source import _definition


def missing_receivers(runner, expected, paths):
    """A class swap also reaches aliases omitted from normal single-instance discovery."""
    expected = {key for key in expected if key[1].endswith(".forward")}
    if not expected:
        return []
    covered = set(paths)
    omitted = []
    owners = {}
    for name, layer in runner.get_model().named_modules(remove_duplicate=False):
        cls = type(layer)
        if cls not in owners:
            descriptor = inspect.getattr_static(cls, "forward", None)
            if isinstance(descriptor, staticmethod):
                descriptor = descriptor.__func__
            owners[cls] = (inspect.isfunction(descriptor)
                           and (descriptor.__module__, descriptor.__qualname__) in expected)
        if owners[cls]:
            key = "model." + (name + "." if name else "") + "forward"
            if key not in covered:
                omitted.append({"site": key[:512], "reason": "UNVERIFIED_RECEIVER"})
                if len(omitted) >= 4:
                    break
    return omitted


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
    """Only mutate a method still owned by its original class descriptor."""
    if target.name in vars(target.owner):
        raise ValueError("an instance already overrides the selected definition")
    raw = inspect.getattr_static(type(target.owner), target.name)
    func = raw.__func__ if isinstance(raw, staticmethod) else raw
    method = target.method
    if not inspect.isfunction(func) or getattr(method, "__func__", method) is not func:
        raise ValueError("descriptor or receiver changed")
    return _definition(method)


class Definitions:
    """A shared method is changed once. Every registered receiver must still execute.

    Each patch holds the old code, the new code and the exact Python function.
    Merely restoring an instance attribute would leave stale bound references.
    """

    def __init__(self, plan, sites, factories):
        from .packages import _pin
        self.site = plan.site
        self.variant = self.digest = plan.variant
        self.members = []
        self.bodies = []
        self.changes = {}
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
                _compiled_body(original, factory.identity)
                code = factory.code
                if code.co_freevars != original.__code__.co_freevars:
                    raise ValueError("incompatible method closure")
                self.pins.append(_pin(code.co_filename, factory.source + "\n"))
                self.changes[original] = (original.__code__, code)
            elif self.changes[original][1] is not factory.code:
                raise ValueError("conflicting edits to one definition")
            self.bodies.append(original)
            self.members.append(Binding(target, key, plan.variant, digest=plan.variant))
        self.written = set()

    @property
    def calls(self):
        return sum(m.calls for m in self.members)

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
        for member, original in zip(self.members, self.bodies):
            if member.installed:
                if not member.stats()["current"]:
                    return False
            elif _receiver(member.target) is not original:
                return False
        return all(fn.__code__ is pair[int(fn in self.written)] for fn, pair in self.changes.items())

    def install(self):
        if self.installed or not self._owned():
            raise RuntimeError("definition changed before install")
        for fn, (_, updated) in self.changes.items():
            if fn not in self.written:
                fn.__code__ = updated
                self.written.add(fn)
        if not self.sealed:
            for member in self.members:
                if not member.installed:
                    member.install()
        self.installed = True

    def seal(self):
        """Drop all instance wrappers before the final canary and reopening."""
        if not self.installed or self.sealed or not self._owned():
            raise RuntimeError("definition probe drifted")
        for member in reversed(self.members):
            member.restore()
        self.sealed = True
        if not self._owned():
            raise RuntimeError("definition owner changed while removing probes")

    def restore(self):
        if not self._owned():
            raise RuntimeError("definition ownership lost")
        self.installed = False
        for member in reversed(self.members):
            member.restore()
        for fn, (before, _) in reversed(self.changes.items()):
            if fn in self.written:
                fn.__code__ = before
                self.written.remove(fn)
        if not self._owned():
            raise RuntimeError("failed to restore original code")

    def stats(self):
        return {
            "strategy": "swap_definition", "definitions": len(self.changes), "sealed": self.sealed,
            "calls": self.calls, "errors": sum(m.errors for m in self.members),
            "installed": self.installed, "current": self.installed and self._owned(),
            "capture_calls": self.capture_calls,
            "member_calls": [m.calls for m in self.members],
            "member_captures": [m.capture_calls for m in self.members],
        }

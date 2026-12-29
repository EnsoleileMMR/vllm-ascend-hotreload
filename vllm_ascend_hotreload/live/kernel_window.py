"""Temporary, rank-local observation of terminal JIT dispatch. No tensor reads."""
import threading

from .bindings import Slots
from ..verifier.adapters.triton import Launches


def _terminal(obj):
    for _ in range(12):
        fn = getattr(obj, "fn", None)
        if not callable(getattr(fn, "run", None)):
            if not callable(getattr(obj, "run", None)):
                raise ValueError("missing terminal JIT launcher")
            return obj
        obj = fn
    raise ValueError("unsupported Triton decorator chain")


class KernelWindow:
    def __init__(self, capture):
        self.capture = capture
        self.local = threading.local()
        self.on_launch = None
        self.events = Launches()
        self.hooks = Slots()
        self.terminals = {}
        self.expected = {}
        self.retired = self.mismatches = self.errors = 0
        self.counts = {}
        self.captures = {}

    def add(self, name, kernel, params=None, *, retired=False):
        terminal = _terminal(kernel)
        if not retired:
            self.expected[name] = dict(params or {})
            self.counts[name] = self.captures[name] = 0
        item = self.terminals.setdefault(id(terminal), (terminal, retired, set()))
        if retired != item[1]:
            raise ValueError("candidate and retired kernel share a JIT launcher")
        item[2].add(name)

    def _hook(self, kernel, retired, names):
        launch = kernel.run

        def observed(*args, **kwargs):
            binary = launch(*args, **kwargs)
            if kwargs.get("warmup"):
                return binary
            if retired:
                self.retired += 1
                return binary
            try:
                name = next(iter(names)) if len(names) == 1 else self.local.symbol
                if name not in names or not getattr(binary, "hash", None):
                    self.errors += 1
                    return binary
                capturing = bool(self.capture and self.capture())
                self.counts[name] += 1
                self.captures[name] += int(capturing)
                if self.expected[name]:
                    actual = dict(zip(kernel.arg_names, args))
                    actual.update(kwargs)
                    if any(type(actual.get(k)) is not int or actual[k] != v for k, v in self.expected[name].items()):
                        self.mismatches += 1
                self.events.record(name, kernel, args, kwargs, binary, capturing)
                if self.on_launch is not None:
                    self.on_launch(name, args[0] if args else None, binary)
            except Exception:
                self.errors += 1
            return binary

        return observed

    def start(self):
        for obj, retired, names in self.terminals.values():
            self.hooks.add(obj, "run", self._hook(obj, retired, names))
        self.hooks.write(True)

    def close(self):
        self.hooks.write(False)
        if self.hooks.written or not self.hooks.owned():
            raise RuntimeError("failed to release JIT listeners")
        self.on_launch = None
        self.hooks.entries.clear()
        self.terminals.clear()

    def export(self):
        return dict(expected_parameters=self.expected, observations=self.events.export(),
                    retired_calls=self.retired, parameter_misses=self.mismatches,
                    unidentified=self.errors + int(self.events.overflow), probes=len(self.hooks.written))

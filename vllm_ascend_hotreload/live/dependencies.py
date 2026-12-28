"""Bounded, process-local dependency hints. Discovery runs only on management calls.

Retain edges between names, never live modules, functions, instances or JIT
objects. Re-resolve mutable bindings at every fence, including after rollback.
"""
from collections import OrderedDict
from threading import RLock
from types import CodeType, FunctionType, ModuleType
from weakref import ref

from ..managed.jit_chain import _inner


class DependencyIndex:
    def __init__(self, capacity=4096, max_edges=65536):
        self._rows = OrderedDict()
        self._lock = RLock()
        self.capacity, self.max_edges = capacity, max_edges
        self.edges = self.hits = 0

    def names(self, code, kind, analyze):
        """Code objects are immutable. A swap of __code__ selects a new row."""
        key = id(code), kind
        with self._lock:
            row = self._rows.get(key)
            if row and row[0]() is code:
                self.hits += 1
                self._rows.move_to_end(key)
                return row[1]
        names = frozenset(analyze(code))
        if len(names) > self.max_edges or not self.capacity:
            return names
        with self._lock:
            old = self._rows.pop(key, None)
            if old:
                self.edges -= len(old[1])
            while len(self._rows) >= self.capacity or self.edges + len(names) > self.max_edges:
                self.edges -= len(self._rows.popitem(last=False)[1][1])
            self._rows[key] = ref(code), names
            self.edges += len(names)
        return names

    def readers(self, mod, items):
        """Invert global dependencies once per queried module, including nested launch closures."""
        reverse = {}
        for key, value in items:
            if type(key) is not str:
                continue
            inner = _inner(value)
            fn = inner[1] if inner else value
            if type(fn) is FunctionType and fn.__module__ == mod.__name__ and hasattr(fn, "__wrapped__"):
                from ..managed.source import _definition
                try:
                    fn = _definition(fn)
                except (AttributeError, OSError, SyntaxError, TypeError, ValueError):
                    continue
            if type(fn) is not FunctionType:
                continue
            # A linked JIT uses a revision-local globals table. Follow its
            # inline dependencies again when the next revision is prepared.
            private = (inner and fn.__module__ == mod.__name__
                       and fn.__code__.co_filename.startswith("<ascend-hr-"))
            if fn.__globals__ is not vars(mod) and not private:
                continue
            if vars(mod).get(fn.__name__) is value:
                key = fn.__name__
            for symbol in self.names(fn.__code__, "globals", _globals):
                reverse.setdefault(symbol, set()).add((key, bool(inner)))
        return reverse

    def consumers(self, symbols):
        """Walk through JIT inlining and imports to the observable Python launchers.

        A cached miss is never proof that a newly imported module has no dependency.
        The temporary reverse index is discarded after resolving the affected set.
        """
        frontier, result, visited = set(symbols), set(), set()
        if not frontier:
            return []
        import sys
        from .discovery import _descriptor, _mapping
        modules = [(name, mod) for name, mod in tuple(sys.modules.items())
                   if type(name) is str and name.startswith(("vllm.", "vllm_ascend."))
                   and isinstance(mod, ModuleType)]
        indexed = {}
        while frontier:
            if len(visited) + len(frontier) > 4096:
                raise ValueError("JIT dependency set exceeds discovery budget")
            identities, parents = set(), {}
            for symbol in frontier:
                namespace, _, key = symbol.rpartition(".")
                owner = sys.modules.get(namespace)
                if isinstance(owner, ModuleType) and key in vars(owner):
                    identities.add(id(vars(owner)[key]))
                    parents.setdefault(id(owner), set()).add(key)
            if not identities:
                break
            visited.update(frontier)
            frontier = set()
            for name, mod in modules:
                items = tuple(vars(mod).items())
                aliases = {k for k, obj in items if id(obj) in identities}
                qualified = {k: parents[id(obj)] for k, obj in items if id(obj) in parents}
                if not aliases and not qualified:
                    continue
                if aliases:
                    # A module can store an imported kernel in a warmup object
                    # and launch via obj(...). The consumer no longer mentions
                    # the original symbol in its code. Include the import site
                    # so the source resolver can check the constructor and calls.
                    stored = set()
                    for _, obj in items:
                        cls = type(obj)
                        package = type.__getattribute__(cls, "__module__")
                        if type(package) is not str or not package.startswith(("vllm.", "vllm_ascend.")):
                            continue
                        fields = _mapping(obj)
                        kernel = fields["kernel"] if "kernel" in fields else _descriptor(cls, "kernel")
                        if kernel is not None and id(kernel) in identities:
                            stored.add(id(kernel))
                    for alias in aliases:
                        if type(alias) is not str:
                            continue
                        site = name + "." + alias
                        if id(vars(mod).get(alias)) in stored and site not in visited:
                            result.add(site)
                if name not in indexed:
                    indexed[name] = self.readers(mod, items)
                refs = indexed[name]
                readers = set()
                for alias in aliases:
                    readers.update(refs.get(alias, ()))
                for alias, fields in qualified.items():
                    for field in fields:
                        readers.update(refs.get(alias, set()) & refs.get(field, set()))
                for key, jit in readers:
                    site = name + "." + key
                    if id(vars(mod).get(key)) in identities or site in visited:
                        continue
                    result.add(site)
                    if jit:
                        frontier.add(site)
        return sorted(result)


def _globals(code):
    yield from code.co_names
    for item in code.co_consts:
        if type(item) is CodeType:
            yield from _globals(item)


index = DependencyIndex()

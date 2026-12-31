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

    def readers(self, mod, items, *, method_names=(), direct=False):
        """Invert global dependencies once per queried module, including nested launch closures."""
        reverse = {}
        for key, value in items:
            if type(key) is not str:
                continue
            if method_names and isinstance(value, type) and type.__getattribute__(value, "__module__") == mod.__name__:
                # Read descriptors directly. The caller can be a method on an
                # upstream runner whose module global was patched at startup.
                for attr, raw in tuple(vars(value).items()):
                    if type(raw) in (staticmethod, classmethod):
                        raw = raw.__func__
                    if type(raw) is FunctionType and raw.__globals__ is vars(mod):
                        if method_names.isdisjoint(_globals(raw.__code__)):
                            continue
                        path = type.__getattribute__(value, "__name__") + "." + attr
                        for symbol in self.names(raw.__code__, "direct", _direct_globals):
                            reverse.setdefault(symbol, set()).add((path, False))
                continue
            if type(value) in (str, int, float, bool, bytes, type(None), dict, tuple, list, ModuleType):
                continue
            inner = None if type(value) is FunctionType else _inner(value)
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
            names = (self.names(fn.__code__, "direct", _direct_globals) if direct
                     else self.names(fn.__code__, "globals", _globals))
            for symbol in names:
                reverse.setdefault(symbol, set()).add((key, bool(inner)))
        return reverse

    def table_consumers(self, symbols):
        """Second pass for a kernel selected from a live Python dispatch table.

        Only inspect exact dictionaries and direct global loads. No getters,
        imports or evaluation of selection expressions. Return names, not
        objects. The worker repeats this lookup at the installation fence.
        """
        import sys
        providers = {}
        for symbol in sorted(set(symbols)):
            module, _, key = symbol.rpartition(".")
            owner = sys.modules.get(module)
            if not isinstance(owner, ModuleType):
                continue
            obj = vars(owner).get(key)
            inner = _inner(obj)
            if inner and (inner[1].__module__, inner[1].__name__) == (module, key):
                providers[id(obj)] = symbol
        if not providers:
            return []
        result = set()
        for name, mod in tuple(sys.modules.items()):
            if (type(name) is not str or not name.startswith(("vllm.", "vllm_ascend."))
                    or type(mod) is not ModuleType or vars(mod).get("__name__") != name):
                continue
            items = tuple(vars(mod).items())
            tables = {}
            for field, table in items:
                if (type(field) is not str or field.startswith("__") or not field.isidentifier()
                        or type(table) is not dict or not 0 < len(table) <= self.capacity):
                    continue
                rows = [(key, providers[id(obj)]) for key, obj in tuple(table.items())
                        if id(obj) in providers and type(key) is str and 0 < len(key) <= 256]
                if rows:
                    tables[field] = rows
            if not tables:
                continue
            readers = self.readers(mod, items, method_names=tables.keys(), direct=True)
            for field, bindings in tables.items():
                for caller, compiled in readers.get(field, ()):
                    if compiled:
                        raise ValueError("compiled function reads a mutable kernel table")
                    for key, provider in bindings:
                        result.add((name + "." + caller, name + "." + field, key, provider))
                        if len(result) > 256:
                            raise ValueError("kernel table discovery exceeds the control message budget")
        return [list(row) for row in sorted(result)]

    def consumers(self, symbols, *, aliases_out=None):
        """Walk through JIT inlining and imports to the observable Python launchers.

        A cached miss is never proof that a newly imported module has no dependency.
        The temporary reverse index is discarded after resolving the affected set.
        """
        frontier, result, visited = set(symbols), set(), set()
        if not frontier:
            return []
        import sys
        from .discovery import _descriptor, stored_fields
        modules = [(name, mod) for name, mod in tuple(sys.modules.items())
                   if type(name) is str and name.startswith(("vllm.", "vllm_ascend."))
                   and isinstance(mod, ModuleType)]
        indexed = {}
        while frontier:
            if len(visited) + len(frontier) > 4096:
                raise ValueError("JIT dependency set exceeds discovery budget")
            identities, parents = {}, {}
            for symbol in sorted(frontier):
                namespace, _, key = symbol.rpartition(".")
                owner = sys.modules.get(namespace)
                if isinstance(owner, ModuleType) and key in vars(owner):
                    obj = vars(owner)[key]
                    if obj is None:
                        continue
                    identities[id(obj)] = symbol
                    parents.setdefault(id(owner), set()).add(key)
            if not identities:
                break
            visited.update(frontier)
            frontier = set()
            # An override may sit on an upstream module while a different
            # module reads it as backend.kernel[grid](...). Discover owners
            # first so the order of sys.modules cannot change the result.
            if aliases_out is not None:
                for _, mod in modules:
                    for key, value in tuple(vars(mod).items()):
                        if type(key) is str and key.isidentifier() and id(value) in identities:
                            parents.setdefault(id(mod), set()).add(key)

            def remember(owner, alias, identities=identities):
                if aliases_out is None or not alias.isidentifier():
                    return
                target = vars(owner)["__name__"] + "." + alias
                origin = identities.get(id(vars(owner).get(alias)))
                if not origin:
                    raise ValueError("JIT alias changed during discovery")
                if target != origin:
                    aliases_out[target] = origin
                    if len(aliases_out) > 128:
                        raise ValueError("too many live JIT aliases")

            # A function-local from-import never populates the module globals.
            # Only inspect loaded functions naming a live provider in bytecode.
            local = {}
            for provider in identities.values():
                origin, _, key = provider.rpartition(".")
                local.setdefault(origin, set()).add(key)
            for name, mod in modules:
                items = tuple(vars(mod).items())
                for field, fn in items:
                    if (type(field) is not str or type(fn) is not FunctionType or fn.__globals__ is not vars(mod)
                            or field != fn.__qualname__ or not fn.__code__.co_names
                            or local.keys().isdisjoint(fn.__code__.co_names)):
                        continue
                    from .reachability import _local_launch
                    if any(_local_launch(fn, parent, key, grid=True) for parent in fn.__code__.co_names
                           for key in local.get(parent, ())):
                        result.add(name + "." + field)
                aliases = {k for k, obj in items if type(k) is str and id(obj) in identities}
                qualified = {k: (obj, parents[id(obj)]) for k, obj in items
                             if type(k) is str and id(obj) in parents}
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
                        fields = stored_fields(obj)
                        kernel = fields["kernel"] if "kernel" in fields else _descriptor(cls, "kernel")
                        if kernel is not None and id(kernel) in identities:
                            stored.add(id(kernel))
                    for alias in aliases:
                        if type(alias) is not str:
                            continue
                        site = name + "." + alias
                        if id(vars(mod).get(alias)) in stored and site not in visited:
                            result.add(site)
                names = frozenset(aliases | qualified.keys()) if aliases_out is not None else frozenset()
                if (name, names) not in indexed:
                    indexed[name, names] = self.readers(mod, items, method_names=names)
                refs = indexed[name, names]
                readers = set()
                for alias in aliases:
                    readers.update(refs.get(alias, ()))
                    if refs.get(alias):
                        remember(mod, alias)
                for alias, (owner, fields) in qualified.items():
                    for field in fields:
                        matches = refs.get(alias, set()) & refs.get(field, set())
                        matches = matches | refs.get((alias, field), set())
                        if matches:
                            remember(owner, field)
                            readers.update(matches)
                for key, jit in readers:
                    site = name + "." + key
                    if id(vars(mod).get(key)) in identities or site in visited:
                        continue
                    result.add(site)
                    if jit:
                        frontier.add(site)
        return sorted(result)


def _direct_globals(code):
    import dis
    parent = None
    for op in dis.get_instructions(code):
        if parent is not None and op.opname in ("LOAD_ATTR", "LOAD_METHOD"):
            yield parent, op.argval
        parent = None
        if op.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            parent = op.argval
            yield op.argval
    for item in code.co_consts:
        if type(item) is CodeType:
            yield from _direct_globals(item)


def _globals(code):
    yield from code.co_names
    for item in code.co_consts:
        if type(item) is CodeType:
            yield from _globals(item)


index = DependencyIndex()

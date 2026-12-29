"""Proof for a worker-owned compiled[grid](...) launch that bypasses JIT.run."""
from types import FunctionType

from .bindings import _MISSING, _arguments, read, references
from .discovery import _descriptor, _mapping


class _Launch:
    def __init__(self, program, record):
        self.program, self.record = program, record

    def __getitem__(self, grid):
        launch = self.program[grid]

        def observed(*args, **kwargs):
            result = launch(*args, **kwargs)
            self.record(self.program)
            return result

        return observed


class _ObservedHolder:
    """A single plan's temporary view. Other shallow copies share the real holder."""
    __slots__ = ("_record", "_route")

    def __init__(self, route, record):
        self._route, self._record = route, record

    def __getattr__(self, name):
        return getattr(self._route.holder, name)

    def executor(self, key):
        row = self._route
        program, constants = row.program(key, row.run(key))
        return _Launch(program, self._record), constants


def _method(holder, name):
    fn = _descriptor(type(holder), name)
    if type(fn) is not FunctionType or name in _mapping(holder):
        raise ValueError("executor method is shadowed: " + name)
    return fn.__get__(holder)


def _valid_pair(pair):
    return (type(pair) is tuple and len(pair) == 2 and type(pair[1]) is tuple
            and _descriptor(type(pair[0]), "__getitem__") is not None
            and all(type(v) in (bool, int, float, str, type(None)) for v in pair[1]))


class Executor:
    def __init__(self, target, route, slots, replacements):
        self.owner, self.slot = target.owner, route["slot"]
        self.holder = h = read(self.owner, self.slot)
        if type(h).__module__ + "." + type(h).__qualname__ != route["holder"]:
            raise ValueError("compiled executor owner changed")
        kernel = read(h, "kernel")
        replacement = replacements.get(id(kernel))
        if not replacement or replacement[2] != route["kernel"]:
            raise ValueError("compiled executor kernel changed")
        _, self.fresh, self.symbol = replacement
        if (_arguments(kernel) is None or _arguments(kernel) != _arguments(self.fresh)
                or any(_mapping(k).get("pre_run_hooks") for k in (kernel, self.fresh))):
            raise ValueError("compiled executor ABI or hooks changed")
        row = (slots.entries.get((id(h), "_compiled_cache"))
               or slots.entries.get((id(_mapping(h)), "_compiled_cache")))
        if not row or row[2] is not read(h, "_compiled_cache") or row[3]:
            raise ValueError("missing isolated compiled cache")
        self.previous, self.cache = row[2:]
        self.run = _method(h, "executor")
        self.compile = _method(h, "compile")

    def check(self):
        if (read(self.holder, "kernel") is not self.fresh
                or read(self.holder, "_compiled_cache") is not self.cache):
            raise RuntimeError("compiled executor binding drift")

    def current(self):
        """Detect a stale program written back into the same live dictionary."""
        if not all(map(_valid_pair, self.previous.values())):
            return False
        retired = {id(pair[0]) for pair in self.previous.values()}
        return (self.previous.keys() <= self.cache.keys()
                and all(_valid_pair(pair) and id(pair[0]) not in retired for pair in self.cache.values()))

    def program(self, key, pair):
        self.check()
        if (not _valid_pair(pair) or pair is not self.cache.get(key)
                or any(pair[0] is old[0] for old in self.previous.values())):
            raise RuntimeError("stale or unowned compiled executor")
        return pair

    def rebuild(self):
        self.check()
        for key in self.previous:
            if key not in self.cache:
                self.compile(key)
        self.check()
        if not self.current():
            raise RuntimeError("stale or unowned compiled executor")

    def probe(self, probes, record):
        if read(self.owner, self.slot) is not self.holder:
            raise ValueError("executor owner drift")
        probes.add(self.owner, self.slot, _ObservedHolder(self, record))


def _programs(rows, *, reverse=False):
    """Transient executable links, including aliases saved outside the table."""
    links = {}
    for row in rows:
        if not row.current():
            raise ValueError("compiled executor cache changed")
        for key, new in row.cache.items():
            previous = row.previous.get(key, _MISSING)
            if previous is _MISSING and not reverse:
                continue
            if previous is not _MISSING:
                a, b = previous[1], new[1]
                if len(a) != len(b) or any(type(x) is not type(y) or x != y for x, y in zip(a, b)):
                    raise ValueError("compiled executor constants changed")
            for old, fresh in ((previous, new),
                               (previous[0] if previous is not _MISSING else _MISSING, new[0])):
                src, dst = (fresh, old) if reverse else (old, fresh)
                if links.setdefault(id(src), (src, dst, row.symbol))[1] is not dst:
                    raise ValueError("ambiguous compiled program alias")
    return links


class CompiledLaunches:
    """Observe each layer separately, but manage each shared cache exactly once."""

    def __init__(self, recipe, sites, slots, replacements):
        self.sites = {}
        owners = {}
        for name, route in recipe.get("executors", {}).items():
            if not route.get("receivers"):
                raise ValueError("no live owner for direct compiled launch")
            for path in route["receivers"]:
                target = sites[path]
                fn = target.method
                if fn.__module__ + "." + fn.__qualname__ != name:
                    raise ValueError("direct compiled launcher changed")
                row = Executor(target, route, slots, replacements)
                owner = owners.setdefault(id(row.cache), row)
                if owner is row:
                    if not all(map(_valid_pair, row.previous.values())):
                        raise ValueError("unsupported compiled executor cache entry")
                elif owner.fresh is not row.fresh or owner.compile.__func__ is not row.compile.__func__:
                    raise ValueError("shared compiled cache has different kernel owners")
                self.sites[path + "@executor"] = row
        self.tables = tuple(owners.values())

    def __bool__(self):
        return bool(self.tables)

    def current(self):
        return all(row.current() for row in self.tables)

    def bind(self, roots, slots):
        links = _programs(self.tables)
        if not links:
            return 0
        # A tuple may contain both the previously rewritten kernel and
        # its executable. Revisit the tuple, never the tables themselves.
        exclude = {id(cache) for row in self.tables for cache in (row.previous, row.cache)}
        delta = references(links, roots, excluded=exclude)
        added = len(delta.entries.keys() - slots.entries.keys())
        slots.refine(delta)
        return added

    def undo_links(self):
        return _programs(self.tables, reverse=True)

    def unwatch(self, probes, roots):
        # Plans copied by a canary must retain the real holder.
        escaped = {}
        for row in self.sites.values():
            proxy = probes.entries[id(row.owner), row.slot][3]
            escaped[id(proxy)] = proxy, row.holder, row.symbol
        references(escaped, roots).write(True)

    def guard(self, guards):
        for row in self.sites.values():
            guards[id(row.owner), row.slot] = row.owner, row.slot, row.holder
        # Allow lazy additions, but never let two previously verified
        # programs silently exchange keys.
        for row in self.tables:
            for key, pair in row.cache.items():
                guards[id(row.cache), key] = row.cache, key, pair

    def stats(self):
        if not self.tables:
            return {}
        return {"executor_specializations": {k: len(r.cache) for k, r in self.sites.items()},
                "compiled_programs": len({id(pair[0]) for r in self.tables
                                          for pair in r.cache.values() if type(pair) is tuple and pair})}

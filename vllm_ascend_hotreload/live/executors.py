"""Proof for a worker-owned compiled[grid](...) launch that bypasses JIT.run."""
import ast
import sys
from functools import cached_property
from types import FunctionType, MemberDescriptorType

from .bindings import _MISSING, _arguments, read, references
from .discovery import _descriptor, _mapping, stored_fields


class _Launch:
    def __init__(self, program, record, arity, constants):
        self.program, self.record, self.arity = program, record, arity
        self.constants = constants

    def __getitem__(self, grid):
        launch = self.program[grid]

        def observed(*args, **kwargs):
            if (self.arity is not None and len(args) + len(kwargs) != self.arity
                    or self.constants and (kwargs or not _same_constants(self.constants, args[-len(self.constants):]))):
                raise RuntimeError("compiled executor launch ABI mismatch")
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
        pair = row.program(key, row.run(key))
        arity, checked = row.launch_abi(key, pair)
        return _Launch(pair[0], self._record, arity, checked), pair[1]


def _method(holder, name):
    fn = _descriptor(type(holder), name)
    if type(fn) is not FunctionType or name in _mapping(holder):
        raise ValueError("executor method is shadowed: " + name)
    return fn.__get__(holder)


def _valid_pair(pair):
    return (type(pair) is tuple and len(pair) == 2 and type(pair[1]) is tuple
            and _descriptor(type(pair[0]), "__getitem__") is not None
            and all(type(v) in (bool, int, float, str, type(None)) for v in pair[1]))


def _same_constants(first, second):
    return (len(first) == len(second)
            and all(type(x) is type(y) and x == y for x, y in zip(first, second)))


def _compiled_constants(kernel, interface, program, constants):
    """Verify the explicit *constants tail of a direct Triton launch.

    ASTSource also contains implicit specializations (e.g. stride == 1).
    Only the signed declaration identifies which ones the caller must append.
    """
    if not interface:
        return False
    names, explicit = interface["names"], interface["constants"]
    start = len(names) - len(explicit)
    src = _mapping(_mapping(program).get("src"))
    signature, values = src.get("signature"), src.get("constants")
    return (src.get("fn") is kernel and type(signature) is dict and list(signature) == names
            and type(values) is dict and names[start:] == explicit
            and all(signature[k] == "constexpr" for k in explicit)
            and _same_constants(constants, tuple(values.get((i,), _MISSING) for i in range(start, len(names)))))


def _factory(route, previous, slots):
    """Validate the loaded holder and patch future owner construction without running it."""
    from .joint import _check_function, _compile_body, _module, _owner

    info = route.get("factory")
    if not info:
        return None
    module, _, name = route["holder"].rpartition(".")
    namespace = _module(module)
    kind = read(namespace, name)
    if type(kind) is not type or kind.__module__ != module or kind.__qualname__ != name:
        raise ValueError("compiled executor factory changed")
    compiled = {}

    def verify(key, digest):
        owner, field = _owner(namespace, key)
        _check_function(read(owner, field), {"operation": "observe", "kind": "python", "before": digest},
                        module + "." + key, compiled)

    for key, digest in info["methods"].items():
        verify(key, digest)
    key = info["initializer"]
    owner, field = _owner(namespace, key)
    fn = read(owner, field)
    if not previous.get("factory"):
        verify(key, info["before"])
    if (id(fn), "__code__") not in slots.entries:
        node = ast.parse(info["source"]).body[0]
        code = _compile_body(node, {"module": module, "qualname": key}, fn.__code__.co_filename)
        if code.co_freevars != fn.__code__.co_freevars:
            raise ValueError("compiled executor factory closure changed")
        slots.add(fn, "__code__", code)
    return kind


def _native_base(kind):
    """Use the Worker-loaded vLLM class, never load or identify an operator by name."""
    module = sys.modules.get("vllm.model_executor.warmup.jit_warmup")
    base = vars(module).get("VllmJitKernel") if module else None
    if base and any(parent is base for parent in type.__getattribute__(kind, "__mro__")):
        return base


def _init_warmup(base, fresh, fields):
    """Rebuild vLLM's private dispatch trace. Never run the layer or register keys."""
    kind = type(fresh)
    if (type(_descriptor(kind, "dispatch")) is not FunctionType or "dispatch" in fields
            or any(_descriptor(kind, name) is not None for name in ("_dispatch_trace", "_compiled_cache"))
            or "_dispatch_trace" not in fields):
        raise ValueError("unsupported native warmup storage")
    base.__init__(fresh)
    state = stored_fields(fresh)
    if (state.keys() != {"_dispatch_trace", "_compiled_cache"}
            or type(state["_compiled_cache"]) is not dict or state["_compiled_cache"]
            or state["_compiled_cache"] is fields["_compiled_cache"]):
        raise ValueError("unexpected native warmup initialization")
    old, new = fields["_dispatch_trace"], state["_dispatch_trace"]
    if old is new is None:
        return
    # vLLM traces the dispatch source. A modified dispatch must not silently
    # reinterpret keys retained from the parent when constructing a candidate.
    def expressions(trace):
        return tuple(tuple((k, ast.dump(expr)) for k, expr in pairs)
                     for pairs in (trace.local_exprs, trace.field_exprs))

    trace_type = vars(sys.modules[base.__module__]).get("_CompileKeyDispatchTrace")
    if (type(old) is not trace_type or type(new) is not trace_type or old is new
            or old.globals is not new.globals or old.input_names != new.input_names
            or old.named_parameters != new.named_parameters or old.defaults.keys() != new.defaults.keys()
            or any(value is not new.defaults[k] for k, value in old.defaults.items())
            or expressions(old) != expressions(new)):
        raise ValueError("native warmup dispatch changed")


def _candidate(holder, kernel, cache, factory):
    """Recreate only the cache owner. Never replay model initialization or registration."""
    kind = factory or type(holder)
    if (_descriptor(kind, "__new__") is not object.__new__
            or _descriptor(kind, "__del__") is not None
            or _descriptor(kind, "__setattr__") is not object.__setattr__
            or _descriptor(kind, "__getattribute__") is not object.__getattribute__):
        raise ValueError("unsupported compiled executor storage")
    if factory is not None:
        # The resolver verified the constructor is exactly two plain stores.
        for key in ("kernel", "_compiled_cache"):
            slot = _descriptor(kind, key)
            if slot is not None and type(slot) is not MemberDescriptorType:
                raise ValueError("unsupported compiled executor factory storage")
        fresh = factory(kernel)
        if type(read(fresh, "_compiled_cache")) is not dict or read(fresh, "_compiled_cache"):
            raise ValueError("compiled executor factory produced an unexpected cache")
        fresh._compiled_cache = cache
        return fresh
    fields = stored_fields(holder)
    fresh = object.__new__(kind)
    base = _native_base(kind)
    if base:
        _init_warmup(base, fresh, fields)
    for key, value in fields.items():
        if base and key == "_dispatch_trace":
            continue
        if key == "kernel":
            value = kernel
        elif key == "_compiled_cache":
            value = cache
        elif key == "_kernel_arg_names":
            value = _arguments(kernel)
        elif not (type(value) in (int, bool, str, float, type(None))
                  or type(value) is tuple and all(type(v) in (int, bool, str, float, type(None)) for v in value)):
            raise ValueError("unsupported compiled executor state: " + str(key))
        slot = _descriptor(kind, key)
        if type(slot) is MemberDescriptorType:
            slot.__set__(fresh, value)
        else:
            if slot is not None and _descriptor(type(slot), "__set__") is not None:
                raise ValueError("unsupported compiled executor descriptor: " + key)
            _mapping(fresh)[key] = value
    if type(_descriptor(kind, "_kernel_arg_names")) is cached_property:
        _mapping(fresh)["_kernel_arg_names"] = _arguments(kernel)
    return fresh


def _successor(kernel, route, previous, replacements, slots):
    old = previous.get("kernel", route.get("factory", {}).get("previous_kernel", route["kernel"]))
    if old == route["kernel"]:
        replacement = replacements.get(id(kernel))
        if not replacement or replacement[2] != route["kernel"]:
            raise ValueError("compiled executor kernel changed")
        return replacement[1]
    # The previous implementation can still serve a different layer. Only
    # this verified executor moves to the new declaration, never all users.
    from .joint import _module
    module, _, key = old.rpartition(".")
    if read(_module(module), key) is not kernel:
        raise ValueError("compiled executor predecessor changed")
    module, _, key = route["kernel"].rpartition(".")
    pending = slots.entries.get((id(sys.modules), module))
    if pending and pending[2] is _MISSING:
        fresh = read(pending[3], key)
        if fresh is not _MISSING:
            return fresh
    row = slots.entries.get((id(_module(module)), key))
    if not row or row[3] is _MISSING:
        raise ValueError("missing compiled executor successor")
    return row[3]


class Executor:
    def __init__(self, target, route, replacements, caches, previous_route, factory, slots):
        self.owner, self.slot = target.owner, route["slot"]
        slotted = type(_descriptor(type(self.owner), self.slot)) is MemberDescriptorType
        self.binding = self.owner if slotted else _mapping(self.owner)
        self.original = h = read(self.binding, self.slot)
        expected = previous_route.get("holder", route.get("factory", {}).get("previous", route["holder"]))
        if type(h).__module__ + "." + type(h).__qualname__ != expected:
            raise ValueError("compiled executor owner changed")
        self.kernel = kernel = read(h, "kernel")
        self.symbol = route["kernel"]
        self.fresh = _successor(kernel, route, previous_route, replacements, slots)
        old_args, new_args = _arguments(kernel), _arguments(self.fresh)
        self.interface = interface = route.get("rebuild_abi")
        self.rebuilt = interface is not None or "rebuild_abi" in previous_route
        if (old_args is None or new_args is None
                or not self.rebuilt and old_args != new_args
                or interface is not None and tuple(interface["names"]) != new_args
                or "rebuild_abi" in previous_route and tuple(previous_route["rebuild_abi"]["names"]) != old_args
                or any(_mapping(k).get("pre_run_hooks") for k in (kernel, self.fresh))):
            raise ValueError("compiled executor ABI or hooks changed")
        self.previous = read(h, "_compiled_cache")
        if type(self.previous) is not dict or not all(map(_valid_pair, self.previous.values())):
            raise ValueError("unsupported compiled executor cache entry")
        self.holder = h
        if self.rebuilt:
            # Preserve sharing between shallow copies of a prepared plan.
            # A saved raw program lacks the new launch contract and must
            # never silently receive an ABI-incompatible replacement.
            self.cache = caches.setdefault(id(self.previous), {})
            if id(h) not in replacements:
                _method(h, "compile")
                _method(h, "executor")
                replacements[id(h)] = h, _candidate(h, self.fresh, self.cache, factory), self.symbol
            self.holder = replacements[id(h)][1]
            if type(self.holder).__module__ + "." + type(self.holder).__qualname__ != route["holder"]:
                raise ValueError("shared compiled executor requires different factories")
            label = "ABI-dependent executable of " + self.symbol
            replacements[id(self.previous)] = self.previous, _MISSING, label
            for pair in self.previous.values():
                for raw in (pair, pair[0]):
                    replacements[id(raw)] = raw, _MISSING, label
            self.check()
        self.run = _method(self.holder, "executor")
        self.compile = _method(self.holder, "compile")

    def launch_abi(self, key, pair):
        program, constants = pair
        old = self.previous.get(key)
        # Check both a changed tuple and a changed compiler that might
        # accidentally keep publishing the *old* tuple for a fresh binary.
        checked = (old is not None and not _same_constants(old[1], constants)
                   or bool(self.interface and constants and (old is None or self.interface["constants"])))
        if checked and not _compiled_constants(self.fresh, self.interface, program, constants):
            raise ValueError("compiled executor constants changed without matching Triton metadata")
        src = _mapping(program).get("src")
        if (src is not None and _mapping(src).get("fn") is not self.fresh
                or src is None and _native_base(type(self.holder))):
            raise ValueError("compiled executor program belongs to another kernel")
        if self.interface is None:
            return None, ()
        names = self.interface["constants"]
        if names and constants and len(names) != len(constants):
            raise RuntimeError("compiled executor constant ABI mismatch")
        arity = len(self.interface["names"]) - (len(names) if not constants else 0)
        return arity, constants if checked else ()

    def attach(self, slots):
        if self.rebuilt:
            row = slots.entries.get((id(self.binding), self.slot))
            if not row or row[2] is not self.original or row[3] is not self.holder:
                raise ValueError("missing isolated compiled executor")
            return
        h = self.holder
        row = (slots.entries.get((id(h), "_compiled_cache"))
               or slots.entries.get((id(_mapping(h)), "_compiled_cache")))
        if not row or row[2] is not self.previous or row[3]:
            raise ValueError("missing isolated compiled cache")
        self.cache = row[3]

    def check(self):
        if (self.binding is not self.owner and _mapping(self.owner) is not self.binding
                or read(self.holder, "kernel") is not self.fresh
                or read(self.holder, "_compiled_cache") is not self.cache
                or self.rebuilt and (read(self.original, "kernel") is not self.kernel
                                     or read(self.original, "_compiled_cache") is not self.previous)):
            raise RuntimeError("compiled executor binding drift")

    def current(self):
        """Detect a stale program written back into the same live dictionary."""
        if not all(map(_valid_pair, self.previous.values())):
            return False
        retired = {id(pair[0]) for pair in self.previous.values()}
        return (self.previous.keys() <= self.cache.keys()
                and all(_valid_pair(pair) and id(pair[0]) not in retired and id(pair[0]) not in self.retired
                        for pair in self.cache.values()))

    def program(self, key, pair):
        self.check()
        if (not _valid_pair(pair) or pair is not self.cache.get(key) or id(pair[0]) in self.retired
                or any(pair[0] is old[0] for old in self.previous.values())):
            raise RuntimeError("stale or unowned compiled executor")
        return pair

    def rebuild(self, slots=None):
        self.check()
        compile_key = self.compile
        if slots is not None:
            # Run a changed compiler privately before publishing its class
            # method. A failure on a later key leaves every old key live.
            fn = compile_key.__func__
            change = slots.entries.get((id(fn), "__code__"))
            if change:
                candidate = FunctionType(change[3], fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
                candidate.__kwdefaults__ = fn.__kwdefaults__
                compile_key = candidate.__get__(self.holder)
        pending = tuple(key for key in self.previous if key not in self.cache)
        # Only the linked base scheduler may batch pre-existing keys. A
        # private modified compiler must not dispatch through the old class.
        base = _native_base(type(self.holder))
        if pending and base and compile_key is self.compile:
            base.compile_many(self.holder, pending)
        else:
            for key in pending:
                compile_key(key)
        self.check()
        if not self.current():
            raise RuntimeError("stale or unowned compiled executor")
        for key, pair in self.cache.items():
            self.launch_abi(key, pair)

    def probe(self, probes, record):
        current = read(self.binding, self.slot)
        key = (id(self.binding), self.slot)
        if (current is not self.original and current is not self.holder) or key in probes.entries:
            raise ValueError("executor owner drift")
        # The launch probe follows the candidate swap. Its undo restores
        # the candidate, while the transaction's undo restores the parent.
        probes.entries[key] = self.binding, self.slot, self.holder, _ObservedHolder(self, record)


def _programs(rows, *, reverse=False):
    """Transient executable links, including aliases saved outside the table."""
    links = {}
    for row in rows:
        if not row.current():
            raise ValueError("compiled executor cache changed")
        for key, new in row.cache.items():
            # An ABI-changing rebuild has no safe raw-program aliases in
            # either direction. Holder references still have an exact undo.
            previous = _MISSING if row.rebuilt else row.previous.get(key, _MISSING)
            if previous is _MISSING and not reverse:
                continue
            if previous is not _MISSING and not _same_constants(previous[1], new[1]):
                raise ValueError("compiled executor constants changed")
            for old, fresh in ((previous, new),
                               (previous[0] if previous is not _MISSING else _MISSING, new[0])):
                src, dst = (fresh, old) if reverse else (old, fresh)
                if links.setdefault(id(src), (src, dst, row.symbol))[1] is not dst:
                    raise ValueError("ambiguous compiled program alias")
    return links


class CompiledLaunches:
    """Observe each layer separately, but manage each shared cache exactly once."""

    def __init__(self, recipe, sites, slots, replacements, prior, roots):
        self.sites = {}
        self.edited = set()
        self.holders = {}
        owners, caches = {}, {}
        before = prior.recipe.get("executors", {}) if prior else {}
        for name, route in recipe.get("executors", {}).items():
            if not route.get("receivers"):
                raise ValueError("no live owner for direct compiled launch")
            previous = before.get(name, {})
            factory = _factory(route, previous, slots)
            for path in route["receivers"]:
                target = sites[path]
                fn = target.method
                if fn.__module__ + "." + fn.__qualname__ != name:
                    raise ValueError("direct compiled launcher changed")
                row = Executor(target, route, replacements, caches, previous, factory, slots)
                if route.get("methods"):
                    self.edited.update(route["methods"])
                    self.holders.setdefault(id(type(row.original)), set()).update((id(row.original), id(row.holder)))
                owner = owners.setdefault(id(row.previous), row)
                if (owner.fresh is not row.fresh or owner.compile.__func__ is not row.compile.__func__
                        or owner.rebuilt != row.rebuilt):
                    raise ValueError("shared compiled cache has different kernel owners")
                self.sites[path + "@executor"] = row
        self.tables = tuple(owners.values())
        # A compiler cache can return layer B's previous executable to A.
        # Per-table comparisons alone would accept that crossed pair.
        retired = frozenset(id(pair[0]) for row in self.tables for pair in row.previous.values())
        for row in self.sites.values():
            row.retired = retired
        if caches and any(id(root) in replacements for root in roots):
            raise ValueError("compiled executor is itself an independent live root")

    def check_owner(self, obj):
        # Editing a shared class method is safe only if every reachable
        # instance using it is covered by the signed launcher set.
        for kind in type.__getattribute__(type(obj), "__mro__"):
            approved = self.holders.get(id(kind))
            if approved is not None and id(obj) not in approved:
                raise ValueError("unverified shared executor receiver")

    def attach(self, slots):
        for row in self.sites.values():
            row.attach(slots)

    def __bool__(self):
        return bool(self.tables)

    def current(self):
        try:
            for row in self.sites.values():
                row.check()
            for row in self.tables:
                if not row.current():
                    return False
                # Native holders may add keys after seal. A fresh Python
                # wrapper alone cannot establish which JIT owns its program.
                # Reuse the original ABI check at transaction boundaries.
                for key, pair in row.cache.items():
                    row.launch_abi(key, pair)
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError):
            return False
        return True

    def bind(self, roots, slots):
        # ABI-changing launches reject raw aliases during reference discovery.
        links = _programs(row for row in self.tables if not row.rebuilt)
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
        links = _programs(self.tables, reverse=True)
        for row in self.sites.values():
            if row.rebuilt:
                links[id(row.holder)] = row.holder, row.original, row.symbol
                links[id(row.cache)] = row.cache, _MISSING, row.symbol
        return links

    def unwatch(self, probes, roots):
        # Plans copied by a canary must retain the real holder.
        escaped = {}
        for row in self.sites.values():
            proxy = probes.entries[id(row.binding), row.slot][3]
            escaped[id(proxy)] = proxy, row.holder, row.symbol
        references(escaped, roots).write(True)

    def guard(self, guards):
        for row in self.sites.values():
            guards[id(row.binding), row.slot] = row.binding, row.slot, row.holder
        # Allow lazy additions, but never let two previously verified
        # programs silently exchange keys.
        for row in self.tables:
            for key, pair in row.cache.items():
                guards[id(row.cache), key] = row.cache, key, pair

    def stats(self):
        if not self.tables:
            return {}
        return {"executor_specializations": {k: len(r.cache) for k, r in self.sites.items()},
                **({"executor_methods": sorted(self.edited)} if self.edited else {}),
                "rebuilt_executors": len({id(r.holder) for r in self.sites.values() if r.rebuilt}),
                "compiled_programs": len({id(pair[0]) for r in self.tables
                                          for pair in r.cache.values() if type(pair) is tuple and pair})}

"""Identity-checked reversible writes to live bindings. Only the undo log owns values."""
from collections import deque
from functools import cached_property, partial
from types import CellType, FunctionType, MemberDescriptorType, MethodType, ModuleType, SimpleNamespace
import sys

from .discovery import _descriptor, _mapping, _MAX_DEPTH, _MAX_ENTRIES, _MAX_OBJECTS

_MISSING = object()


def declaration_owner(module, name):
    parent, _, key = name.rpartition(".")
    owner = vars(module).get(parent) if parent else module
    if parent and not isinstance(owner, type):
        raise ValueError("missing class " + parent)
    return owner, key


def read(owner, name):
    if type(owner) is list:
        return owner[name] if 0 <= name < len(owner) else _MISSING
    if type(owner) is dict:
        return owner.get(name, _MISSING)
    if type(owner) in (FunctionType, CellType):
        return getattr(owner, name)
    if not isinstance(owner, (type, ModuleType)):
        slot = _descriptor(type(owner), name)
        if type(slot) is MemberDescriptorType:
            try:
                return slot.__get__(owner)
            except AttributeError:
                return _MISSING
    return vars(owner).get(name, _MISSING)


class Slots:
    """Compare exact identities before writing, including on a partial abort."""

    def __init__(self):
        self.entries = {}
        self.written = set()

    def add(self, owner, name, value):
        key = (id(owner), name)
        old = read(owner, name)
        if key in self.entries:
            if self.entries[key][3] is not value:
                raise ValueError("conflicting changes to " + str(name))
            return
        if old is not value:
            self.entries[key] = owner, name, old, value

    def owned(self, covered=()):
        return all(key in covered or read(owner, name) is (new if key in self.written else old)
                   for key, (owner, name, old, new) in self.entries.items())

    def write(self, active):
        # Preflight the entire set before the first write. Re-check each
        # location again immediately before changing it.
        if not self.owned():
            raise RuntimeError("lost ownership of one or more live bindings")
        for key in self.entries if active else reversed(self.entries):
            if (key in self.written) == active:
                continue
            owner, name, old, new = self.entries[key]
            if read(owner, name) is not (old if active else new):
                raise RuntimeError("lost ownership of " + str(name))
            value = new if active else old
            if type(owner) is list:
                if value is _MISSING:
                    raise ValueError("cannot resize a live registry")
                owner[name] = value
            elif type(owner) is dict:
                if value is _MISSING:
                    del owner[name]
                else:
                    owner[name] = value
            elif (not isinstance(owner, (type, ModuleType, FunctionType, CellType))
                  and type(slot := _descriptor(type(owner), name)) is MemberDescriptorType):
                if value is _MISSING:
                    slot.__delete__(owner)
                else:
                    slot.__set__(owner, value)
            elif value is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, value)
            if active:
                self.written.add(key)
            else:
                self.written.remove(key)

    def refine(self, delta):
        """Fold a second substitution into the same undo record, even on partial failure."""
        for slot in self.entries.keys() & delta.entries.keys():
            if slot not in self.written or self.entries[slot][3] is not delta.entries[slot][2]:
                raise RuntimeError("binding changed between substitutions")
        try:
            delta.write(True)
        finally:
            for slot, (owner, key, before, after) in delta.entries.items():
                if slot in delta.written:
                    if slot in self.entries:
                        before = self.entries[slot][2]
                    self.entries[slot] = owner, key, before, after
                    self.written.add(slot)

    def adopt_undo(self, late):
        """A late importer already holds the candidate. Save the inverse atomically."""
        if self.entries.keys() & late.entries.keys() or not late.owned():
            raise RuntimeError("late binding changed during lookup")
        for slot, (owner, key, current, previous) in late.entries.items():
            self.entries[slot] = owner, key, previous, current
            self.written.add(slot)


_PACKAGES = ("vllm", "vllm_ascend")
_SKIP = {"_parameters", "_buffers", "_live_participant", "_rsi_participant"}
_LEAVES = (str, int, bytes, float, bool, type(None))


def _framework(name):
    return type(name) is str and name.partition(".")[0] in _PACKAGES


def _arguments(kernel):
    names = _mapping(kernel).get("arg_names")
    if names is None:
        from ..managed.jit_chain import _inner
        inner = _inner(kernel)
        fn = inner[1] if inner else kernel
        if type(fn) is FunctionType:
            code = fn.__code__
            names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
    if type(names) in (list, tuple) and all(type(n) is str for n in names):
        return tuple(names)


def _warmup(result, instance, fields, kernel, skip, caches):
    def storage(key):
        # Inherited member slots are not part of the instance dictionary.
        return instance if type(_descriptor(type(instance), key)) is MemberDescriptorType else fields

    # Worker-owned executors cache a compiled program and its ABI constants.
    # Give the candidate its own empty table. Never clear the parent's cache,
    # which is the exact rollback image and may still own live handles.
    cache_owner = storage("_compiled_cache")
    cache = read(cache_owner, "_compiled_cache")
    if cache is not _MISSING and (id(cache_owner), "_compiled_cache") not in skip:
        if type(cache) is not dict:
            raise ValueError("unknown compiled executor cache")
        _, fresh, _ = caches.setdefault(id(cache), (cache, {}, "_compiled_cache"))
        result.add(cache_owner, "_compiled_cache", fresh)
    # vLLM caches the kernel argument order on the instance even when
    # the kernel itself lives in a shared class attribute.
    arg_owner = storage("_kernel_arg_names")
    if ((id(arg_owner), "_kernel_arg_names") in skip or
            read(arg_owner, "_kernel_arg_names") is _MISSING and
            type(_descriptor(type(instance), "_kernel_arg_names")) is not cached_property):
        return
    names = _arguments(kernel)
    if names is None:
        raise ValueError("cannot refresh cached warmup argument names")
    result.add(arg_owner, "_kernel_arg_names", names)


def _registry_key(key):
    # Dispatch by immutable, built-in configuration tuples only. Never run
    # arbitrary user code via __hash__ or __eq__ while preparing a patch.
    return type(key) in (str, int) or (
        type(key) is tuple and len(key) <= 32
        and all(type(k) in (str, int, bool, type(None)) for k in key))


def references(replacements, roots=(), *, skip=(), excluded=(), rollback=False, check_owner=None):
    """Resolve old -> new by identity, without invoking properties or walking the Python heap.

    Roots are the loaded framework namespaces and live receivers. Mutable containers
    own their slots. Immutable tuples are replaced at *each* parent, preserving sharing.
    The walk is temporary. Only bindings that really need a write survive it.
    """
    if not replacements:
        return Slots()
    # A cache can be shared by several launchers or saved before its owner
    # is visited. Only a newly discovered cache requires a second bounded
    # walk. Rebuild composite aliases together with their kernel references.
    roots = tuple(roots)
    caches = {}
    if isinstance(skip, dict):
        for _, key, old, new in skip.values():
            if key == "_compiled_cache" and type(old) is dict and type(new) is dict:
                source, target = (new, old) if rollback else (old, new)
                caches[id(source)] = source, target, key
    for _ in range(2):
        known = len(caches)
        plan = _walk({**replacements, **caches}, roots, skip, excluded, rollback, caches, check_owner)
        if len(caches) == known:
            return plan
    raise ValueError("compiled cache owners changed during discovery")


class _Substitution:
    """One bounded walk. Avoid recursive closures retaining whole revisions until GC."""

    def __init__(self, replacements, enqueue, rollback, check_owner):
        self.replacements = replacements
        self.enqueue = enqueue
        self.rollback = rollback
        self.check_owner = check_owner
        self.rebuilt = {}
        self.size = 0

    def keyed_by_implementation(self, key, depth):
        # A (kernel, specialization) key can own data derived from the old
        # executable. Replacing the key alone would reuse that data.
        self.size += len(key)
        if self.size > _MAX_ENTRIES or depth > _MAX_DEPTH:
            raise ValueError("registry key exceeds the discovery budget")
        return any(id(k) in self.replacements or type(k) is tuple and
                   self.keyed_by_implementation(k, depth + 1) for k in key)

    def replace(self, value, depth):
        self.size += 1
        if self.size > _MAX_ENTRIES:
            raise ValueError("binding discovery entry budget exceeded")
        ident = id(value)
        match = self.replacements.get(ident)
        if match and match[0] is value:
            if match[1] is _MISSING:
                if self.rollback:
                    raise RuntimeError("new external binding has no previous implementation: " + match[2])
                raise ValueError("removed definition " + match[2] + " still bound in a registry")
            return match[1]
        if type(value) in (tuple, partial, MethodType, staticmethod, classmethod):
            if depth > _MAX_DEPTH:
                raise ValueError("nested registry exceeds the discovery budget")
            if ident not in self.rebuilt:
                self.rebuilt[ident] = self.composite(value, depth + 1)
            return self.rebuilt[ident]
        self.enqueue(value, depth, ident)
        return value

    def composite(self, value, depth):
        if type(value) is tuple:
            updated = tuple(self.replace(item, depth) for item in value)
            return value if all(a is b for a, b in zip(value, updated)) else updated
        if type(value) in (staticmethod, classmethod):
            fn = value.__func__
            updated = self.replace(fn, depth)
            if updated is not fn:
                return type(value)(updated)
            return value
        if type(value) is MethodType:
            fn, receiver = value.__func__, value.__self__
            if self.check_owner:
                self.check_owner(receiver)
            updated = self.replace(fn, depth)
            if id(receiver) in self.replacements:
                target = self.replace(receiver, depth)
                if _descriptor(type(target), fn.__name__) is not updated:
                    raise ValueError("cannot transfer a bound launcher to a different implementation")
                return MethodType(updated, target)
            if updated is not fn:
                return MethodType(updated, receiver)
        if type(value) is partial:
            updated = self.replace(value.func, depth)
            args = self.replace(value.args, depth)
            keywords = {k: self.replace(v, depth) for k, v in value.keywords.items()}
            if (updated is not value.func or args is not value.args
                    or any(v is not value.keywords[k] for k, v in keywords.items())):
                fresh = partial(updated, *args, **keywords)
                fresh.__dict__.update(value.__dict__)
                return fresh
        return value

def _walk(replacements, roots, skip, excluded, rollback, caches, check_owner):
    result = Slots()
    queue, seen = deque(), set()
    # A dispatch closure can retain its module's globals. Attribute and
    # dictionary writes then address exactly the same storage. All module
    # roots are known before draining the queue, including explicit roots.
    namespaces = set()
    dispatcher = sys.modules.get("vllm.triton_utils.dispatcher")
    override = vars(dispatcher).get("KernelOverride") if type(dispatcher) is ModuleType else None

    # id() raises a CPython audit event. On A5 this dwarfs traversal cost.
    # Reuse an identity only within this bounded walk. Scalar metadata cannot
    # hide a binding, but keep the exact slow path for scalar replacements.
    atomic = (str, int, bytes, float, bool, type(None))
    scalar_targets = any(type(obj) in atomic for obj, _, _ in replacements.values())
    layouts = {}

    def enqueue(value, depth, ident=None, *, root=False):
        if ident is None:
            ident = id(value)
        if root and type(value) is ModuleType:
            namespaces.add(id(vars(value)))
        if ident in seen or ident in excluded:
            return
        if check_owner:
            check_owner(value)
        kind = type(value)
        if kind is tuple or kind in _LEAVES:
            return
        if kind is FunctionType:
            if not _framework(value.__module__) or not (
                    value.__defaults__ or value.__kwdefaults__ or value.__closure__):
                return
        elif kind is ModuleType:
            if not root:
                return
        elif issubclass(kind, type):
            if not _framework(type.__getattribute__(value, "__module__")):
                return
        elif kind not in (dict, list, SimpleNamespace) and not root:
            if not _framework(type.__getattribute__(kind, "__module__")):
                return
        if depth > _MAX_DEPTH or len(seen) >= _MAX_OBJECTS:
            raise ValueError("binding discovery budget exceeded")
        seen.add(ident)
        queue.append((value, depth, ident))

    walk = _Substitution(replacements, enqueue, rollback, check_owner)
    replace = walk.replace

    for name, module in tuple(sys.modules.items()):
        if _framework(name) and type(module) is ModuleType:
            enqueue(module, 0, root=True)
    for obj in roots:
        enqueue(obj, 0, root=True)

    while queue:
        obj, depth, obj_id = queue.popleft()
        if type(obj) is dict and obj_id in namespaces:
            continue
        if type(obj) is FunctionType:
            # Defaults and captured cells may hold the old implementation even
            # when no global LOAD_GLOBAL remains in the caller's bytecode.
            if obj.__defaults__ and (obj_id, "__defaults__") not in skip:
                result.add(obj, "__defaults__", replace(obj.__defaults__, depth + 1))
            if obj.__kwdefaults__ and (obj_id, "__kwdefaults__") not in skip:
                enqueue(obj.__kwdefaults__, depth + 1)
            for cell in obj.__closure__ or ():
                if (id(cell), "cell_contents") in skip:
                    continue
                try:
                    contents = cell.cell_contents
                except ValueError:
                    continue
                result.add(cell, "cell_contents", replace(contents, depth + 1))
            continue
        if type(obj) is list:
            owner, fields = obj, enumerate(obj)
        elif type(obj) is dict:
            owner, fields = obj, obj.items()
        elif type(obj) is ModuleType or issubclass(type(obj), type):
            owner, fields = obj, vars(obj).items()
        else:
            owner = _mapping(obj)
            fields = owner.items()
            cls = type(obj)
            cls_id = id(cls)
            if cls_id not in layouts:
                names = tuple(name for base in type.__getattribute__(cls, "__mro__")
                              if "__slots__" in vars(base)
                              for name, slot in vars(base).items()
                              if type(slot) is MemberDescriptorType and name not in _SKIP
                              and _descriptor(cls, name) is slot)
                layouts[cls_id] = (cls, names, _descriptor(cls, "kernel"))
            _, names, original = layouts[cls_id]
            for name in names:
                if (obj_id, name) in skip or (obj_id, name) in result.entries:
                    continue
                value = read(obj, name)
                if value is not _MISSING:
                    updated = replace(value, depth + 1)
                    if updated is value:
                        continue
                    result.add(obj, name, updated)
                    if name == "kernel":
                        _warmup(result, obj, owner, updated, skip, caches)
            if "kernel" not in owner:
                if id(original) in replacements:
                    enqueue(type(obj), depth + 1)
                    updated = replace(original, depth + 1)
                    _warmup(result, obj, owner, updated, skip, caches)
        owner_id = obj_id if owner is obj else id(owner)
        backing = id(vars(owner)) if type(owner) is ModuleType else None
        for key, value in fields:
            if type(key) is str and (key.startswith("__") or key in _SKIP):
                continue
            if ((scalar_targets or type(key) not in (str, int)) and id(key) in replacements
                    or type(key) is tuple and walk.keyed_by_implementation(key, depth)):
                raise ValueError("implementation used as a registry key requires a rebuild")
            if type(value) in _LEAVES and (not scalar_targets or id(value) not in replacements):
                walk.size += 1
                if walk.size > _MAX_ENTRIES:
                    raise ValueError("binding discovery entry budget exceeded")
                continue
            if skip and _registry_key(key) and (
                    (owner_id, key) in skip or backing is not None and (backing, key) in skip):
                continue
            if type(key) is str and key == "_compiled_cache" and (owner_id, key) in result.entries:
                continue
            updated = replace(value, depth + 1)
            if (type(key) is str and key == "kernel" and type(value) is override
                    and id(_mapping(value).get("_impl")) in replacements and type(owner) is dict):
                _warmup(result, obj, owner, value, skip, caches)
            if updated is value:
                continue
            if not _registry_key(key):
                raise ValueError("unsupported registry key type")
            result.add(owner, key, updated)
            if key == "kernel" and type(owner) is dict:
                _warmup(result, obj, owner, updated, skip, caches)
            elif key == "_impl" and type(obj) is override:
                if owner.get("func") is not value or type(owner.get("arg_names")) not in (tuple, list):
                    raise ValueError("platform kernel dispatch changed")
                if (id(owner), "_forward_by_name") not in skip:
                    result.add(owner, "_forward_by_name", _arguments(updated) == tuple(owner["arg_names"]))
    return result

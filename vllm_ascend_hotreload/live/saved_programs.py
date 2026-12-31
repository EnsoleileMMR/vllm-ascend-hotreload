"""Rebuild a stored Triton CompiledKernel from the live specialization, without rerunning setup."""
import ast
import sys
from collections import Counter
from threading import local
from types import FunctionType

from .discovery import stored_fields, _MAX_DEPTH, _MAX_ENTRIES


def _direct_programs(owner, kernel):
    """Inspect plain dispatch tables only. Executor-owned caches have their own rebuild."""
    from .bindings import _SKIP
    seen = set()
    remaining = _MAX_ENTRIES

    def visit(value, depth):
        nonlocal remaining
        if id(value) in seen:
            return
        if type(value) is kernel:
            seen.add(id(value))
            yield value
            return
        if type(value) not in (dict, list, tuple):
            return
        remaining -= len(value)
        if depth > _MAX_DEPTH or remaining < 0:
            raise ValueError("saved program dispatch table exceeds binding budget")
        seen.add(id(value))
        for item in (value.values() if type(value) is dict else value):
            yield from visit(item, depth + 1)

    for field, value in stored_fields(owner).items():
        if type(field) is str and field not in _SKIP and field != "_compiled_cache":
            yield from visit(value, 0)


def _specializations(cache, keys):
    """Invert a drained JIT cache once. Multiple source keys remain ambiguous."""
    result = {}
    for entry, key in keys.items():
        if type(entry) is tuple and len(entry) == 2 and type(key) is str:
            program = cache.get(key)
            if program is not None:
                identity = id(program)
                result[identity] = None if identity in result else (entry, key)
    return result


def _metadata(value):
    # Triton ASTSource retains signature and attrs by reference. Isolate
    # container storage without invoking deepcopy hooks on constexpr values.
    if type(value) is dict:
        return {k: _metadata(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_metadata(v) for v in value)
    return value


def _rebuild(program, old, new, indices=None):
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction, compute_cache_key
    if (type(old) is not JITFunction or type(new) is not JITFunction or new is old
            or old.signature != new.signature or old.constexprs != new.constexprs
            or old.pre_run_hooks or new.pre_run_hooks):
        raise ValueError("saved program launch ABI changed")
    device = driver.active.get_current_device()
    row = old.device_caches.get(device)
    if not row or len(row) != 5:
        raise ValueError("unknown saved program device")
    cache, keys, target, _, _ = row
    if indices is None:
        indices = {}
    owner = id(old), device, id(cache), id(keys)
    if owner not in indices:
        indices[owner] = len(cache), len(keys), _specializations(cache, keys)
    size, key_count, rows = indices[owner]
    match = rows.get(id(program))
    if match is None:
        raise ValueError("ambiguous saved program specialization")
    (spec, raw), key = match
    if (len(cache) != size or len(keys) != key_count or cache.get(key) is not program
            or keys.get((spec, raw)) != key):
        raise ValueError("saved program specialization changed during preparation")
    if type(raw) is not str or len(raw) > 4096:
        raise ValueError("unavailable saved program options")
    options = ast.literal_eval(raw)
    if type(options) is not dict or str(options) != raw:
        raise ValueError("unrecognized saved program options")
    dst, index, current, backend, _ = new.device_caches[device]
    src = program.src
    if (src.fn is not old or dst is cache or index is keys or current != target
            or compute_cache_key(index, list(spec), options) != key or key in dst):
        raise ValueError("incompatible saved program specialization")
    # Keep the actual source signature including nested tuples. Metadata
    # contains backend-derived flags and cannot reconstruct launch options.
    fresh = new._do_compile(key, _metadata(src.signature), device, _metadata(src.constants),
                            backend.parse_options(options), _metadata(src.attrs), warmup=True)
    if (type(fresh) is not type(program) or fresh is not dst.get(key) or fresh.src.fn is not new
            or fresh.src.signature != src.signature or fresh.src.constants != src.constants
            or fresh.src.attrs != src.attrs):
        raise ValueError("unverified compiled successor")
    fresh._init_handles()
    return fresh


def _launch_owner(owners):
    """Attribute a shared launch only to its immediate Python receiver.

    Skip the Triton launcher frames, never search further up the model stack
    for an incidental owner. This runs only under the temporary launch probe.
    """
    frame = sys._getframe(2)
    try:
        while frame and frame.f_globals.get("__name__", "").startswith("triton."):
            frame = frame.f_back
        if frame and frame.f_code.co_argcount:
            receiver = frame.f_locals.get(frame.f_code.co_varnames[0])
            label = owners.get(id(receiver))
            if label is not None:
                for cls in type.__getattribute__(type(receiver), "__mro__"):
                    method = vars(cls).get(frame.f_code.co_name)
                    if type(method) is FunctionType and method.__code__ is frame.f_code:
                        return label
    finally:
        del frame


class SavedPrograms:
    def __init__(self, recipe, sites, replacements):
        self.reverse = {}
        self.counters = {}
        self.locations = {}
        mod = sys.modules.get("triton.compiler.compiler")
        kernel = vars(mod).get("CompiledKernel") if mod else None
        if not kernel or not recipe.get("launches"):
            return
        observers = {c["symbol"] for c in recipe["changes"]
                     if c["kind"] == "python" and c["operation"] == "observe"}
        from ..managed.changes import _closure
        self.local = local()
        pending = {}
        indices = {}
        changed = {entry[2] for entry in replacements.values()}
        for label, site in sites.items():
            name = site.method.__module__ + "." + site.method.__qualname__
            deps = _closure(recipe["dependencies"], {name})
            if not deps.intersection(changed):
                continue
            for program in _direct_programs(site.owner, kernel):
                match = replacements.get(id(getattr(program.src, "fn", None)))
                if not match:
                    continue
                old, new, symbol = match
                if symbol not in deps:
                    continue
                if name not in observers:
                    raise ValueError("saved program setup changed")
                if symbol not in recipe["launches"]:
                    raise ValueError("ambiguous compiled program owner")
                if id(program) in replacements:
                    continue
                # Distinct receivers can share a JIT specialization. One
                # receiver with two labels cannot prove independent coverage.
                owners = pending.setdefault(id(program), (program, match, {}))[2]
                if owners.setdefault(id(site.owner), label) != label:
                    raise ValueError("ambiguous compiled program owner")
                self.counters.setdefault(label, (Counter(), Counter()))[0][symbol] = 0
        for program, (old, new, symbol), owners in pending.values():
            fresh = _rebuild(program, old, new, indices)
            replacements[id(program)] = program, fresh, symbol
            self.reverse[id(fresh)] = fresh, program, symbol
            self.locations[id(fresh)] = owners

    def probe(self, joint, fresh, old, symbol):
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        owners = self.locations[id(fresh)]
        single = next(iter(owners.values())) if len(owners) == 1 else None

        def watch(program):
            launch = program._run
            if not callable(launch):
                raise ValueError("uninitialized saved launch")

            def observed(*args, **kwargs):
                if getattr(self.local, "jit", False):
                    return launch(*args, **kwargs)
                frame = None
                if joint.trace is not None and symbol in joint.trace.symbols:
                    with joint.trace.launch() as frame:
                        result = launch(*args, **kwargs)
                else:
                    result = launch(*args, **kwargs)
                if program is old:
                    joint.retired_calls += 1
                elif len(args) < 5 or args[4] != fresh.function:
                    joint.unidentified += 1
                else:
                    label = single if single is not None else _launch_owner(owners)
                    if label is None:
                        joint.unidentified += 1
                        return result
                    active = capture and capture()
                    joint._record_program(symbol, fresh, active, frame, fresh.src.fn)
                    calls, captures = self.counters[label]
                    calls[symbol] += 1
                    if active:
                        captures[symbol] += 1
                return result

            joint.probes.add(program, "_run", observed)

        watch(fresh)
        watch(old)

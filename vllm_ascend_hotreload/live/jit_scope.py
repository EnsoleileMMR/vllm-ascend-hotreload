"""Attest a pure JIT edit at the loaded Python -> Triton boundary.

A launcher's unchanged function object remains the entry, including through
runtime aliases. The JIT object it reads is the replaceable resource. This
check runs under discovery and is repeated at preparation. No eager imports,
background tracing or reads that create device-cache entries.
"""
from collections import defaultdict
from inspect import Signature
import sys
from types import FunctionType, ModuleType

from .dependencies import _direct_globals, index as dependencies


def _loaded(module, name):
    owner = sys.modules.get(module)
    return vars(owner).get(name) if type(owner) is ModuleType else None


def runtime_types():
    """Only follow implementations exported by this process's loaded Triton."""
    return tuple(t for t in (
        _loaded("triton.runtime.jit", "JITFunction"),
        _loaded("triton.runtime.autotuner", "Autotuner"),
        _loaded("triton.runtime.autotuner", "Heuristics"),
        _loaded("triton.backends.ascend.runtime.autotuner", "AutoTilingTuner"),
    ) if isinstance(t, type))


def warmup_base():
    from .discovery import _mapping
    helper = sys.modules.get("vllm.model_executor.warmup.jit_warmup_triton_helper")
    return _mapping(helper).get("VllmTritonJitKernel")


def idle_warmup(obj, base):
    """A prepared executor can bypass JIT.run. It needs its own rebuild route."""
    from .discovery import stored_fields
    if base is not None and any(t is base for t in type.__getattribute__(type(obj), "__mro__")):
        state = stored_fields(obj)
        if (state.get("_warming", False) is False and state.get("_warming_compile_key") is None
                and type(state.get("_compiled_cache")) is dict and not state["_compiled_cache"]):
            return state


def _launch_body(call):
    """Authenticate vLLM's declarative kernel_launcher without invoking it."""
    from ..managed.source import _context_code
    if type(call) is not FunctionType or not call.__closure__:
        return call
    decorator = _loaded("vllm.model_executor.warmup.jit_warmup", "kernel_launcher")
    if (type(decorator) is not FunctionType or call.__globals__ is not decorator.__globals__
            or not _context_code(decorator, call.__code__)):
        return
    cells = dict(zip(call.__code__.co_freevars, call.__closure__))
    if cells.keys() != {"call_fn", "signature"}:
        return
    inner, signature = cells["call_fn"].cell_contents, cells["signature"].cell_contents
    if (type(inner) is FunctionType and vars(call).get("__wrapped__") is inner
            and type(signature) is Signature and not inner.__closure__
            and (inner.__module__, inner.__qualname__) == (call.__module__, call.__qualname__)):
        return inner


def _owners(fn, slots, files):
    """Prove live links from an installed launcher to its terminal objects.

    Names select the loaded globals. Identity establishes the edge, including
    vLLM's class/instance-held kernel. Do not consult descriptors or call a
    warmup routine. Freeze the holder as well as the callable it would use.
    """
    from .definitions import _compiled_body
    from .discovery import _descriptor
    ns = fn.__globals__
    by_id = {id(ns[key]): key for key in slots if key in ns}
    if len(by_id) != len(slots):
        return
    links, found = [], set()
    base = warmup_base()
    for label in sorted(x for x in dependencies.names(fn.__code__, "direct", _direct_globals)
                        if type(x) is str and x in ns):
        obj = ns[label]
        if id(obj) in by_id:
            found.add(by_id[id(obj)])
            links.append((label, id(obj)))
            continue
        cls = type(obj)
        if base is None or type.__getattribute__(cls, "__module__") != fn.__module__:
            continue
        state = idle_warmup(obj, base)
        if state is None:
            continue
        kernel = state.get("kernel", _descriptor(cls, "kernel"))
        if id(kernel) not in by_id:
            continue
        outer = _descriptor(cls, "__call__")
        call = _launch_body(outer)
        if (type(call) is not FunctionType or call.__globals__ is not ns
                or call.__qualname__ != type.__getattribute__(cls, "__qualname__") + ".__call__"):
            return
        _compiled_body(call, {"qualname": call.__qualname__}, files)
        found.add(by_id[id(kernel)])
        links.append((label, id(obj), id(cls), id(outer), id(outer.__code__), id(call), id(call.__code__),
                      "kernel" in state, id(kernel), id(state["_compiled_cache"])))
    if found == slots.keys():
        return links


def _chain(obj, jit, known):
    """Inspect the actual decorators, including the selected backend tuner."""
    from .discovery import _mapping
    for _ in range(5):
        if not any(type(obj) is t for t in known):
            raise ValueError("unknown launcher wrapper")
        fields = _mapping(obj)
        if "run" in fields:
            raise ValueError("overridden launch method")
        yield obj, fields
        if type(obj) is jit:
            return
        obj = fields.get("fn")
    raise ValueError("unresolved JIT terminal")


def _specializations(cache):
    """Read only initialized Triton per-device dictionaries; never call the default factory."""
    if type(cache) not in (dict, defaultdict):
        return None
    total = 0
    for row in tuple(cache.values()):
        if type(row) is not tuple or not row or type(row[0]) not in (dict, defaultdict):
            return None
        total += len(row[0])
    return total


def bindings(module, identity, compiled_files=None):
    """Check real per-process JIT globals and baseline bodies against the frozen edit."""
    from .joint import _check_function
    from .definitions import _compiled_body
    from ..managed.source import _definition
    name, slots = identity["qualname"], identity.get("jit_slots")
    if not slots or not identity.get("jit_entry") or type(module) is not ModuleType:
        return
    ns = vars(module)
    outer = ns.get(name)
    if type(outer) is not FunctionType:
        return
    try:
        # Reuse the existing verification of torch.no_grad/inference_mode
        # and their captured function rather than trusting __wrapped__.
        fn = _definition(outer)
    except (AttributeError, OSError, IndexError, SyntaxError, TypeError, ValueError):
        return
    if (ns.get("__name__") != identity["module"] or type(fn) is not FunctionType or fn.__globals__ is not ns
            or (fn.__module__, fn.__qualname__) != (identity["module"], name) or fn.__closure__):
        return
    cls, known = _loaded("triton.runtime.jit", "JITFunction"), runtime_types()
    if cls is None:
        return
    guard, counts, files = [], {}, {} if compiled_files is None else compiled_files
    try:
        _compiled_body(fn, identity, files)
        public = {k: stamp for k, stamp in slots.items() if "." not in k}
        links = _owners(fn, public, files) if public else []
        if public and not links:
            return
        if outer is not fn:
            links.append((name, id(outer), id(outer.__code__), id(fn), id(fn.__code__)))
        for key, stamp in sorted(slots.items()):
            provider = identity.get("jit_origins", {}).get(key)
            if "." in key and key != provider:
                return
            owner, field, namespace = identity["module"], key, ns
            if provider:
                owner, _, field = provider.rpartition(".")
                target = sys.modules.get(owner)
                if type(target) is not ModuleType or vars(target).get("__name__") != owner:
                    return
                namespace = vars(target)
                if key == provider:
                    from .reachability import _local_launch
                    if not _local_launch(fn, owner, field, grid=True):
                        return
                    links.append((field, id(namespace.get(field))))
                elif ns.get(key) is not namespace.get(field):
                    return
            value = namespace.get(field)
            chain = list(_chain(value, cls, known))
            _, fields = chain[-1]
            body = fields.get("fn")
            if (type(body) is not FunctionType or body.__globals__ is not namespace
                    or (body.__module__, body.__qualname__) != (owner, field)
                    or body.__closure__):
                return
            _check_function(value, {"before": stamp, "operation": "modify", "kind": "triton"}, key, files)
            size = _specializations(fields.get("device_caches"))
            if size is None:
                return
            counts[key] = size
            # A concurrent warmup can add a program between inventories. Only
            # the owners, not mutable cache populations, identify a binding.
            owners = [(id(obj), id(mapping.get("cache"))) for obj, mapping in chain]
            guard.append((key, owners, id(body), id(body.__code__), id(fields["device_caches"])))
    except (AttributeError, OSError, IndexError, SyntaxError, TypeError, ValueError):
        return
    return counts, (guard, links)


def references(guard):
    chains, links = guard
    return ({obj for _, chain, *_ in chains for obj, _ in chain}
            | {link[1] for link in links})


def transfer(module, scope, moves, replacements, missing):
    """Pair only a verified removed binding with a new JIT on the same owner.

    The normal reference walk then switches the class, cache and any aliases
    in one reversible write set. Never mutate a registered object here.
    """
    ns, base = vars(module), warmup_base()
    for name, (before, after) in moves.items():
        cls = ns.get(name)
        source, target = ns.get(before, missing), scope.get(after, missing)
        if (source is missing or target is missing or before in scope or after in ns
                or not isinstance(cls, type) or cls.__module__ != module.__name__
                or cls.__qualname__ != name or vars(cls).get("kernel") is not source):
            raise ValueError("changed JIT holder: " + name)
        instances = [v for v in ns.values() if type(v) is cls]
        if not instances:
            raise ValueError("no live JIT holder: " + name)
        for obj in instances:
            state = idle_warmup(obj, base)
            if state is None or "kernel" in state:
                raise ValueError("JIT holder requires executor rebuild: " + name)
        old, successor, symbol = replacements[id(source)]
        if old is not source or (successor is not missing and successor is not target):
            raise ValueError("ambiguous JIT holder successor: " + name)
        replacements[id(source)] = old, target, symbol


def aliases(index, module, name, slots=(), guard=None):
    """Follow the in-memory function, not the spelling of its import."""
    from .discovery import _function
    from .reachability import _module_callers
    callers, _ = _module_callers((module, name), index)
    aliases = []
    for fn in callers:
        for namespace, field in index.call_imports.get(fn, ()):
            owner = namespace.get("__name__")
            if type(owner) is not str or type(field) is not str:
                continue
            aliases.append((owner, field, id(fn), id(fn.__code__)))
    kernels = {id(vars(sys.modules[module])[key]) for key in slots if "." not in key}
    if guard:
        kernels.update(references(guard))
    targets = kernels | {id(fn) for fn in callers}

    def uses(fn):
        if fn is None or id(fn) in targets:
            return fn is not None
        # Host callbacks may retain the module, not the function. Check
        # the actual global and field identities without executing getattr.
        names = fn.__code__.co_names
        fields = set(names)
        if "getattr" in fields:
            fields.update(c for c in fn.__code__.co_consts if type(c) is str)
        for label in names:
            value = fn.__globals__.get(label)
            if id(value) in targets:
                return True
            if type(value) is ModuleType and any(id(vars(value).get(key)) in targets for key in fields):
                return True
        return False

    saved = bool(kernels & index.jit_refs) or any(uses(_function(ref)) for _, ref in index.aliases)
    return sorted(aliases), saved


def shared_terminals(recipe):
    """All unchanged launchers must feed kernels using the same changed JIT helper.

    A scalar tile edit may accompany the helper, but parameter checks continue
    to require a real launch of its consumer. No indirect or retired entry.
    """
    kernels = set(recipe.get("launches", ()))
    if (len(kernels) < 2 or recipe.get("inferred_launches") or recipe.get("executors")
            or recipe.get("executor_sites")):
        return set()
    helpers = set()
    for row in recipe["changes"]:
        name, kind, op = row["symbol"], row["kind"], row["operation"]
        if row.get("previous_kind"):
            return set()
        if kind == "triton" and name not in kernels and op in ("modify", "rebuild", "add"):
            helpers.add(name)
        elif not ((kind == "python" and op == "observe") or (kind == "constant" and op == "modify")
                  or (kind == "triton" and op in ("modify", "rebuild"))):
            return set()
    if not helpers:
        return set()
    from ..managed.changes import _closure
    for kernel in kernels:
        helpers.intersection_update(_closure(recipe.get("dependencies", {}), [kernel]))
    return kernels if helpers else set()


def observers(recipe, entries):
    """Return the observed, unmodified entry points of a pure JIT revision.

    The execution obligation is each changed terminal, not each way of
    reaching it. A changed Python body or an unproven indirect caller keeps
    the normal receiver-level obligations for the entire revision.
    """
    if not recipe or not recipe.get("launches") or recipe.get("executors"):
        return {}
    terminals = set(recipe["launches"])
    changes = {c["symbol"]: (c["kind"], c["operation"]) for c in recipe["changes"]}
    shared = shared_terminals(recipe)
    if not shared and any(kind != "triton" or op not in ("modify", "rebuild")
           for kind, op in changes.values() if (kind, op) != ("python", "observe")):
        return {}
    result = {}
    for key, identity in entries:
        name = identity["module"] + "." + identity["qualname"]
        slots = {identity["module"] + "." + x for x in identity.get("jit_slots", {})}
        # Discovery authenticates registered dispatchers against the installed
        # schema instead of a jit_slots list. Keep the dispatch check intact.
        if (not slots and identity.get("jit_entry")
                and identity.get("dependencies", {}).get("dispatcher_required")):
            slots = (shared or terminals).intersection(recipe["dependencies"].get(name, ()))
        if (not slots or changes.get(name) != ("python", "observe")
                or slots != terminals.intersection(recipe["dependencies"].get(name, ()))
                or key != "runner.function." + name):
            return {}
        result[key] = sorted(slots)
    return result if result and set().union(*result.values()) == terminals else {}


def verified_observers(stats, targets):
    """Check a Worker receipt before accepting an unused observation point."""
    rows = stats.get("jit_observers")
    joint = stats.get("joint")
    if (not rows or type(rows) is not dict or rows.keys() != set(targets)
            or not joint or joint.get("helpers") or not joint.get("launches")
            or any(type(v) is not list or not v or any(type(s) is not str for s in v)
                   or v != sorted(set(v)) for v in rows.values())):
        return False
    return set().union(*rows.values()) == joint["launches"].keys()


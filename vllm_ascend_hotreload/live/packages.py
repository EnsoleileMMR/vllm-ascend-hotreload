"""Worker-side adapter for reviewed candidates. Signed code has full Worker privileges."""

import ast
import gc
from hashlib import sha256
import linecache
import re
import threading
from time import perf_counter
from types import ModuleType
import weakref

from . import approved
from .sites import Binding


def signed(variant):
    return isinstance(variant, str) and re.fullmatch("[0-9a-f]{64}", variant) is not None


# Triton's @jit and inspect.getsource may read the file on a later specialization.
# A function retains its globals even after its temporary module disappears.
# Tie text to those globals, sharing only immutable text across authorizations.
_sources = weakref.WeakValueDictionary()
_source_lock = threading.RLock()
_MAX_SOURCES = 32


def _unpin(filename, entry):
    with _source_lock:
        if linecache.cache.get(filename) is entry:
            del linecache.cache[filename]


class _Source:
    def __init__(self, filename, source):
        self.text = source
        self.entry = (len(source), None, source.splitlines(True), filename)
        weakref.finalize(self, _unpin, filename, self.entry)


def _pin(filename, source):
    # Reclaim unreachable module/function cycles only under pressure in prepare.
    # Do not run finalizers under the lock or in the request path.
    with _source_lock:
        full = filename not in _sources and len(_sources) >= _MAX_SOURCES
    if full:
        gc.collect()
    with _source_lock:
        pin = _sources.get(filename)
        if pin is None:
            if len(_sources) >= _MAX_SOURCES:
                raise ValueError("source residency budget reached, recycle Worker")
            pin = _sources[filename] = _Source(filename, source)
        elif pin.text != source:
            raise ValueError("source text differs for a resident digest")
        linecache.cache[filename] = pin.entry
        return pin


class RevisionSources:
    """Pin one source document for a complete set of live definitions.

    Compile each declaration separately in its own lexical scope. The shared
    document only supplies source locations for inspect and lazy JIT reads.
    Keeping a single reference per revision also makes the residency budget
    independent of how many kernels a layer fuses or splits.
    """

    def __init__(self, factories, bundle):
        sources = {(f.identity["module"], f.identity["qualname"]): f.source for f in factories.values()}
        for module, group in (bundle or {}).get("modules", {}).items():
            for key, item in group["definitions"].items():
                if item["source"]:
                    if (module, key) in sources:
                        raise ValueError("duplicate definition in revision")
                    sources[module, key] = item["source"]
        self.offsets = {}
        parts, offset = [], 0
        for name, source in sorted(sources.items()):
            self.offsets[name] = offset
            part = source + "\n\n"
            parts.append(part)
            offset += part.count("\n")
        text = "".join(parts)
        self.filename = "<ascend-hr-" + sha256(text.encode()).hexdigest() + ".py>"
        self.pin = _pin(self.filename, text)

    def node(self, module, key):
        """Read just this declaration at its installed line offset in the pinned revision."""
        start = self.offsets[module, key]
        stop = min((n for n in self.offsets.values() if n > start), default=None)
        text = "".join(self.pin.entry[2][start:stop])
        return self.parse(module, key, text).body[0]

    def parse(self, module, key, text):
        tree = ast.parse(text)
        if len(tree.body) != 1:
            raise ValueError("expected exactly one live declaration")
        return ast.increment_lineno(tree, self.offsets[module, key])


def _module(candidate):
    filename = "<rsi_" + candidate.digest + ".py>"
    source = candidate.payload.decode("utf-8")
    mod = ModuleType("rsi_" + candidate.digest)
    mod.__file__ = filename
    mod.__rsi_source_pin__ = _pin(filename, source)
    exec(compile(source, filename, "exec", dont_inherit=True), vars(mod))
    return mod


def build_family(plan, sites, *, standby=None, prior=None, roots=(), diff_coverage=False, plain=False):
    from dataclasses import replace
    from ..managed.source import find_targets
    from .family import FamilyBinding, local_targets, validate_family
    validate_family(plan.spec())
    grant = approved.resolve(plan.kind, plan.site, plan.variant)
    mod = _module(grant)
    methods = getattr(mod, "__rsi_methods__", None)
    definitions = plan.site.startswith("definitions.")
    if definitions:
        # Signed definition modules provide factories, never an installed
        # module-level replace(). Release its globals cycle and source pin.
        vars(mod).pop("replace", None)
    if definitions and (methods is None or getattr(mod, "__rsi_snapshot__", None) != plan.site.split(".")[1]):
        raise ValueError("missing or incorrect signed snapshot")
    if methods is None:
        methods = ((plan.targets, getattr(mod, "__rsi_method__", None)),)
    elif (type(methods) is not tuple or hasattr(mod, "__rsi_method__")
          or not (1 if definitions else 2) <= len(methods) <= (len(plan.targets) if definitions else 8)):
        raise ValueError("invalid forward group")
    engine = definitions and bool(sites) and all(key.startswith("engine.scheduler.") for key in sites)
    local = local_targets(plan.targets, engine)
    if not local or tuple(sorted(key for paths, _ in methods for key in paths)) != plan.targets:
        raise ValueError("signed receiver set does not match the plan")
    factories, file_hashes = {}, {}
    # Start from the actual runtime methods. An outside alias of the same
    # symbol must still invalidate the signed receiver set.
    by_symbol = {}
    if definitions and len(methods) > 1:
        for path, target in sites.items():
            method = target.method
            symbol = getattr(method, "__module__", None), getattr(method, "__qualname__", None)
            by_symbol.setdefault(symbol, {})[path] = target
    for paths, prepare in methods:
        if not callable(prepare) or not hasattr(prepare, "identity"):
            raise ValueError("expected a frozen method edit")
        if paths and not local_targets(paths, engine):
            continue
        candidates = sites
        if by_symbol:
            candidates = by_symbol.get((prepare.identity["module"], prepare.identity["qualname"]), {})
        if not paths or tuple(find_targets(candidates, prepare.identity, None, file_hashes=file_hashes)) != paths:
            raise ValueError("matching model receivers changed since planning")
        if factories.keys() & set(paths):
            raise ValueError("overlapping model receiver sets")
        factories.update(dict.fromkeys(paths, prepare))
    if tuple(sorted(factories)) != local:
        raise ValueError("signed receiver set does not match the plan")
    if definitions:
        from .definitions import Definitions
        recipe = None if engine else getattr(mod, "__rsi_bundle__", None)
        return Definitions(replace(plan, targets=local), sites, factories, recipe, standby=standby,
                           prior=prior, roots=roots, diff_coverage=diff_coverage, plain=plain)
    members = [Binding(sites[key], key, plan.variant, digest=grant.digest,
                       replace=factories[key](sites[key].method))
               for key in plan.targets]
    return FamilyBinding(plan, members)


def build(kind, site, variant, target=None):
    """Authenticate immediately before preparing a new candidate on each rank."""
    grant = approved.resolve(kind, site, variant)
    if kind == "native":
        from . import hc_native
        if site == hc_native.SITE:
            return hc_native.prepare(site, variant, payload=grant.payload, abi=grant.abi)
        from .native import native_binding
        return native_binding(target, site, variant, approved=grant)
    start = perf_counter()
    mod = _module(grant)
    if kind == "python":
        if not callable(getattr(mod, "replace", None)):
            raise ValueError("expected a Python replacement")
        prepare = getattr(mod, "__rsi_method__", None)
        replace = prepare(target.method) if prepare is not None else mod.replace
        return Binding(target, site, variant, digest=grant.digest, replace=replace)
    from vllm_ascend_hotreload.triton_live import prepare_signed
    proposal = mod.build()
    if not signed(getattr(proposal, "digest", None)):
        raise ValueError("expected a validated kernel digest")
    patch = prepare_signed(site, grant.digest, proposal)
    patch.prepare_ms = round((perf_counter() - start) * 1000, 3)
    return patch

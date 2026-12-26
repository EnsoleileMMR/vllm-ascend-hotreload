"""Worker-side adapter for reviewed candidates. Signed code has full Worker privileges."""

import linecache
import re
from time import perf_counter
from types import ModuleType

from . import approved
from .sites import Binding


def signed(variant):
    return isinstance(variant, str) and re.fullmatch("[0-9a-f]{64}", variant) is not None


# Triton's @jit and inspect.getsource may read the file on a later specialization.
# Keep only source text here. Never cache an authorization decision or mutable globals.
_sources = set()


def _module(candidate):
    filename = "<rsi_" + candidate.digest + ".py>"
    if filename not in _sources and len(_sources) >= 32:
        raise ValueError("source residency budget reached, recycle Worker")
    source = candidate.payload.decode("utf-8")
    _sources.add(filename)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    mod = ModuleType("rsi_" + candidate.digest)
    mod.__file__ = filename
    exec(compile(source, filename, "exec", dont_inherit=True), vars(mod))
    return mod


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
        return Binding(target, site, variant, digest=grant.digest, replace=mod.replace)
    from vllm_ascend_hotreload.triton_live import prepare_signed
    proposal = mod.build()
    if not signed(getattr(proposal, "digest", None)):
        raise ValueError("expected a validated kernel digest")
    patch = prepare_signed(site, grant.digest, proposal)
    patch.prepare_ms = round((perf_counter() - start) * 1000, 3)
    return patch

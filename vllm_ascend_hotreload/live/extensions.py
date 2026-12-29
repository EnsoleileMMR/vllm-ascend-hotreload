"""Private, bounded residency of immutable operator images on each Worker."""
from hashlib import sha256
from importlib.machinery import PathFinder
from pathlib import Path
import re
import sys
import tempfile
import threading


class ImagePool(dict):
    """The loader can retain addresses after a failed import. Never evict a slot."""

    def __init__(self):
        super().__init__()
        self.sizes = {}
        self.names = {}

    def check(self, name, digest):
        if digest in self:
            if self[digest] is None:
                raise ValueError("native image failed or is still loading, recycle Worker")
            if self.names.get(digest) != name:
                raise ValueError("resident image has a different module name")


_RESIDENT = ImagePool()
_TENSORS = ImagePool()
_LIMIT = 8
_LOADING = threading.RLock()


def _claims(patch):
    if patch is None:
        return set()
    claimed = {getattr(patch, "digest", None)}
    joint = getattr(patch, "joint", None)
    if joint:
        claimed.update(row["sha256"] for row in joint.recipe.get("artifacts", {}).values())
    return claimed


def residency(active=None, *, rollback=(), staged=None):
    """Classify the existing bounded pools on demand without retaining any patch."""
    current = _claims(active)
    pending = _claims(staged) - current
    retained = set().union(*map(_claims, rollback)) - current - pending
    claimed = current | pending | retained
    # Input sizes are exact. They do not claim to measure mapped pages or HBM.
    with _LOADING:
        pools = (_RESIDENT, _TENSORS)
        live = [digest for pool in pools for digest, image in pool.items() if image is not None]
        total = sum(map(len, pools))
        return {"resident_extensions": total,
                "resident_image_bytes": sum(getattr(p, "sizes", {}).get(key, 0) for p in pools for key in p),
                "failed_extensions": total - len(live),
                "active_extensions": sum(key in current for key in live),
                "staged_extensions": sum(key in pending for key in live),
                "rollback_extensions": sum(key in retained for key in live),
                "unclaimed_extensions": sum(key not in claimed for key in live),
                "extension_slots_free": max(0, _LIMIT - len(_RESIDENT))}


def _load_checked(name, digest, payload, cache, limit, *, validate=None, probe=None):
    """Share slot accounting and failure handling across all native entry routes.

    Callers already authenticated bytes and constrained the module name. Only
    successful initial validation and any device probe publish a usable image.
    """
    with _LOADING:
        if isinstance(cache, ImagePool):
            cache.check(name, digest)
        if digest in cache:
            module = cache[digest]
            if module is None:
                raise ValueError("native image failed or is still loading, recycle Worker")
            if validate:
                validate(module)
            return module
        if len(cache) >= limit:
            raise ValueError("native residency budget reached, recycle Worker")
        from ..artifacts import load
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / (name + ".so")
            path.write_bytes(payload)
            cache[digest] = None
            if isinstance(cache, ImagePool):
                cache.sizes[digest] = len(payload)
                cache.names[digest] = name
            module = load("live_" + digest + "." + name, path)
        if validate:
            validate(module)
        if probe:
            probe(module)
        cache[digest] = module
        return module


def load_image(name, digest, payload, *, cache=None, limit=_LIMIT, validate=None):
    if (not isinstance(name, str) or not re.fullmatch("rsi_[A-Za-z0-9_]{1,92}", name)
            or not isinstance(payload, bytes) or len(payload) > 64 * 1024**2
            or not payload.startswith(b"\x7fELF") or sha256(payload).hexdigest() != digest):
        raise ValueError("native image format or digest mismatch")
    cache = _RESIDENT if cache is None else cache
    return _load_checked(name, digest, payload, cache, limit, validate=validate)


def authenticate(symbol, row):
    from . import approved
    grant = approved.resolve("native", "extensions." + symbol, row["sha256"])
    if grant.abi != "extension-v1":
        raise ValueError("invalid native import approval")
    name = row["module"]
    if name in sys.modules or PathFinder.find_spec(name) is not None:
        raise ValueError("ambiguous native import: " + name)
    return grant


def preflight(artifacts):
    """Check the complete batch without importing images or spending residency slots."""
    names, checked = {}, []
    # Disk/signature checks need no loader lock. Keep digests only, and
    # authenticate the selected binding again at the point of materialization.
    for symbol, row in artifacts.items():
        digest = authenticate(symbol, row).digest
        name = row["module"]
        if names.setdefault(digest, name) != name:
            raise ValueError("one native image declares conflicting module names")
        if "entries" in row and row["entry"] not in row["entries"]:
            raise ValueError("native entry not declared")
        checked.append((symbol, row, digest))
    with _LOADING:
        for digest, name in names.items():
            if isinstance(_RESIDENT, ImagePool):
                _RESIDENT.check(name, digest)
        for symbol, row, digest in checked:
            if digest in _RESIDENT:
                entry_point(_RESIDENT[digest], row, symbol)
        if len(names.keys() | _RESIDENT.keys()) > _LIMIT:
            raise ValueError("native residency budget reached, recycle Worker")


def entry_point(module, row, symbol):
    from types import BuiltinFunctionType, ModuleType
    fields = vars(module) if type(module) is ModuleType else {}
    entry = fields.get(row["entry"])
    if (any(type(fields.get(k)) is not type(row[k]) or fields[k] != row[k]
            for k in ("abi", "kind", "tile") if k in row)
            or fields.get("__name__") not in (row["module"], "live_" + row["sha256"] + "." + row["module"])
            or type(entry) is not BuiltinFunctionType or entry.__module__ != module.__name__
            or entry.__name__ != row["entry"]):
        raise ValueError("unexpected extension ABI: " + symbol)
    return entry


def prepare(symbol, row):
    grant = authenticate(symbol, row)
    module = load_image(row["module"], grant.digest, grant.payload,
                        validate=lambda image: entry_point(image, row, symbol))
    return entry_point(module, row, symbol)

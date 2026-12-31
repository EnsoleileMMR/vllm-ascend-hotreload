"""Private, bounded residency of immutable operator images on each Worker."""
import re
import sys
import tempfile
import threading
import time
from hashlib import sha256
from importlib.machinery import BuiltinImporter, FrozenImporter, PathFinder
from pathlib import Path


class ImagePool(dict):
    """The loader can retain addresses after a failed import. Never evict a slot."""

    def __init__(self):
        super().__init__()
        self.sizes = {}
        self.names = {}
        self.loads = {}

    def check(self, name, digest):
        if digest in self:
            if self[digest] is None:
                raise ValueError("native image failed or is still loading, recycle Worker")
            if self.names.get(digest) != name:
                raise ValueError("resident image has a different module name")


_RESIDENT = ImagePool()
_TENSORS = ImagePool()
# Preserve the original eight 64 MiB images' byte ceiling. A larger number
# of small extensions needs live headroom and is still bounded independently.
_BASE_SLOTS = 8
_IMAGE_BYTES = 64 * 1024**2
_LIMIT = 64
_LOADING = threading.RLock()


def _admit(sizes, *, device_bytes=0):
    """Check the entire missing Host set before the first irrevocable import."""
    fresh = sizes.keys() - _RESIDENT.keys()
    if not fresh and not device_bytes:
        return {}
    count = len(_RESIDENT) + len(fresh)
    if count > _LIMIT:
        raise ValueError("native residency budget: image count exceeded")
    from .programs import preparing
    # A dry-run can execute outside a Worker, before there is a device
    # context. The actual Worker preparation checks even the first image.
    worker = preparing() is not None
    if not worker and count <= _BASE_SLOTS:
        return {}
    charged = getattr(_RESIDENT, "sizes", {})
    if not _RESIDENT.keys() <= charged.keys():
        raise ValueError("native residency budget: missing Host accounting")
    if not all(0 < sizes[k] <= _IMAGE_BYTES for k in fresh):
        raise ValueError("native residency budget: invalid Host image size")
    incoming = sum(sizes[k] for k in fresh)
    if incoming + sum(charged[k] for k in _RESIDENT) > _BASE_SLOTS * _IMAGE_BYTES:
        raise ValueError("native residency budget: aggregate Host image bytes exceeded")
    from .resource_budget import native_headroom
    return native_headroom(incoming + device_bytes)


def host_digest(row):
    return row["program"]["host_sha256"] if "program" in row else row["sha256"]


def _claims(patch):
    if patch is None:
        return set()
    claimed = {getattr(patch, "digest", None)}
    joint = getattr(patch, "joint", None)
    if joint:
        claimed.update(host_digest(row) for row in joint.recipe.get("artifacts", {}).values())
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
        budget = _admit({digest: len(payload)}) if cache is _RESIDENT else {}
        from ..artifacts import load
        started = time.perf_counter()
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
        if isinstance(cache, ImagePool):
            cache.loads[digest] = {"first_load_s": round(time.perf_counter() - started, 6),
                                   "image_bytes": len(payload), **budget}
        return module


def load_image(name, digest, payload, *, cache=None, limit=_LIMIT, validate=None, pybind=False):
    pattern = "[A-Za-z][A-Za-z0-9_]{0,95}" if pybind else "rsi_[A-Za-z0-9_]{1,92}"
    # Split Hosts can be authenticated in place, including on every cache hit.
    # A read-only view of a bytearray would still have a mutable backing store.
    view = (type(payload) is memoryview and type(payload.obj) is bytes
            and payload.ndim == 1 and payload.c_contiguous and payload.format == "B")
    if (not isinstance(name, str) or not re.fullmatch(pattern, name)
            or not (isinstance(payload, bytes) or view) or len(payload) > _IMAGE_BYTES
            or payload[:4] != b"\x7fELF" or sha256(payload).hexdigest() != digest):
        raise ValueError("native image format or digest mismatch")
    cache = _RESIDENT if cache is None else cache
    return _load_checked(name, digest, payload, cache, limit, validate=validate)


def authenticate(symbol, row):
    from . import approved, bundle
    grant = approved.resolve("native", "extensions." + symbol, row["sha256"])
    if grant.abi != bundle.image_abi(row):
        raise ValueError("invalid native import approval")
    name = row["module"]
    if (name in sys.modules or BuiltinImporter.find_spec(name) is not None
            or FrozenImporter.find_spec(name) is not None or PathFinder.find_spec(name) is not None):
        raise ValueError("ambiguous native import: " + name)
    return grant


def preflight(artifacts):
    """Check the complete batch without importing images or spending residency slots."""
    names, checked, sizes, programs = {}, [], {}, {}
    # Disk/signature checks need no loader lock. Keep digests only, and
    # authenticate the selected binding again at the point of materialization.
    for symbol, row in artifacts.items():
        grant = authenticate(symbol, row)
        if "program" in row:
            from .bundle import unpack
            host, binary = unpack(memoryview(grant.payload), row)
            # Revision.bind owns one load per authenticated package. Two
            # packages can embed identical code but bind different entries.
            programs[row["sha256"]] = len(binary)
        digest = host_digest(row) if "program" in row else grant.digest
        name = row["module"]
        if names.setdefault(digest, name) != name:
            raise ValueError("one native image declares conflicting module names")
        sizes[digest] = len(host) if "program" in row else len(getattr(grant, "payload", b""))
        if "program" in row:
            del host, binary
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
        return _admit(sizes, device_bytes=sum(programs.values()))


def entry_point(module, row, symbol):
    from types import BuiltinFunctionType, ModuleType
    fields = vars(module) if type(module) is ModuleType else {}
    entry = fields.get(row["entry"])
    packaged = "program" in row
    metadata = ("abi", "kind") if packaged else ("abi", "kind", "tile")
    if row.get("binding") == "pybind11":
        # This separate signed ABI describes an ordinary pybind11 module. It
        # must not reinterpret a versioned entry or take a device function.
        if (packaged or row.get("kind") != "pybind11" or row.get("abi") != 1
                or row["entry"] not in row.get("entries", ()) or any(k in fields for k in metadata)):
            raise ValueError("unexpected pybind11 ABI: " + symbol)
        metadata = ()
    if (any(type(fields.get(k)) is not type(row[k]) or fields[k] != row[k]
            for k in metadata if k in row)
            or packaged and (type(fields.get("program_abi")) is not int or fields["program_abi"] != 1)
            or not packaged and "program_abi" in fields
            or fields.get("__name__") not in (row["module"], "live_" + host_digest(row) + "." + row["module"])
            or type(entry) is not BuiltinFunctionType or entry.__module__ != module.__name__
            or entry.__name__ != row["entry"]):
        raise ValueError("unexpected extension ABI: " + symbol)
    return entry


def bind(symbol, row, observations):
    """Pin an authenticated Host entry once, without wrapping the steady path."""
    from .programs import Entry
    digest = host_digest(row)
    with _LOADING:
        reused = digest in _RESIDENT
        started = time.perf_counter()
        value = prepare(symbol, row)
        host = value.host if isinstance(value, Entry) else value
        info = getattr(_RESIDENT, "loads", {}).get(digest)
        if info:
            if entry_point(_RESIDENT[digest], row, symbol) is not host:
                raise ValueError("native entry changed during preparation: " + symbol)
            observations[symbol] = {**info, "host_sha256": digest, "module": row["module"],
                                    "entry": row["entry"], "reused": reused,
                                    "bind_s": round(time.perf_counter() - started, 6)}
    return value


def binding_evidence(workers):
    """Read only the revision's temporary counters. Host calls are not Device tasks."""
    rows = []
    for worker in workers:
        stats = (worker.get("active") or {}).get("stats", {})
        joint = stats.get("joint") or {}
        for name, image in joint.get("host_images", {}).items():
            calls = joint.get("helpers", {}).get(name, 0)
            captured = joint.get("captures", {}).get(name, 0)
            rows.append({"rank": worker["rank"], "symbol": name, "host_sha256": image["host_sha256"],
                         "entry": image["entry"], "reused": image["reused"], "bind_s": image["bind_s"],
                         "host_calls": calls, "capture_calls": captured})
    return rows


def prepare(symbol, row):
    grant = authenticate(symbol, row)
    if "program" in row:
        from .bundle import unpack
        from .programs import preparing
        revision = preparing()
        if revision is None:
            raise ValueError("device programs require a Worker preparation transaction")
        host, device = unpack(memoryview(grant.payload), row)
        module = load_image(row["module"], host_digest(row), host,
                            pybind=row.get("binding") == "ascend-split",
                            validate=lambda image: entry_point(image, row, symbol))
        return revision.bind(entry_point(module, row, symbol), row, bytes(device))
    module = load_image(row["module"], grant.digest, grant.payload, pybind=row.get("binding") == "pybind11",
                        validate=lambda image: entry_point(image, row, symbol))
    return entry_point(module, row, symbol)

"""Private, bounded residency of immutable operator images on each Worker."""
from hashlib import sha256
from importlib.machinery import PathFinder
from pathlib import Path
import re
import sys
import tempfile
import threading

_RESIDENT = {}
_LIMIT = 8
_LOADING = threading.Lock()


def load_image(name, digest, payload, *, cache=None, limit=_LIMIT):
    if (not isinstance(name, str) or not re.fullmatch("rsi_[A-Za-z0-9_]{1,92}", name)
            or not isinstance(payload, bytes) or len(payload) > 64 * 1024**2
            or not payload.startswith(b"\x7fELF") or sha256(payload).hexdigest() != digest):
        raise ValueError("native image format or digest mismatch")
    cache = _RESIDENT if cache is None else cache
    with _LOADING:
        if digest not in cache:
            if len(cache) >= limit:
                raise ValueError("native residency budget reached, recycle Worker")
            from ..artifacts import load
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / (name + ".so")
                path.write_bytes(payload)
                # CPython may keep an image mapped even after a failed import.
                cache[digest] = None
                cache[digest] = load("live_" + digest + "." + name, path)
        return cache[digest]


def authenticate(symbol, row):
    from . import approved
    grant = approved.resolve("native", "extensions." + symbol, row["sha256"])
    if grant.abi != "extension-v1":
        raise ValueError("invalid native import approval")
    name = row["module"]
    if name in sys.modules or PathFinder.find_spec(name) is not None:
        raise ValueError("ambiguous native import: " + name)
    if grant.digest not in _RESIDENT and len(_RESIDENT) >= _LIMIT:
        raise ValueError("native residency budget reached, recycle Worker")
    return grant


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
    module = load_image(row["module"], grant.digest, grant.payload)
    return entry_point(module, row, symbol)

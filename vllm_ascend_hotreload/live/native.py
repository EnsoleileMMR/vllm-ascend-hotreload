"""Pinned Ascend C modules. The caller can choose a name, never a path or code string."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import tempfile
import threading

from .sites import Binding

KINDS = {"copy": (1, 1024), "copy_small": (1, 256), "add": (2, 512)}


@lru_cache(maxsize=1)
def catalog():
    entries = {}
    for field in filter(None, os.getenv("RSI_NATIVE_CATALOG", "").split(",")):
        name, key = field.split("=")
        if name not in KINDS or name in entries or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("bad launch-time native allowlist")
        entries[name] = key
    return entries


def validate_size(shape, tile):
    from math import prod
    if tile not in (256, 512, 1024) or not 1 <= len(shape) <= 3 or any(d <= 0 for d in shape):
        raise ValueError("invalid shape or tiling")
    count = prod(shape)
    if count > 2**26 or count % tile:
        raise ValueError("native buffer exceeds limit or includes a partial tile")


@lru_cache(maxsize=len(KINDS))
def resolve(name):
    key = catalog().get(name)
    if not key:
        raise ValueError("not approved at launch")
    src = Path(os.environ["RSI_NATIVE_DIR"]) / (key + ".so")
    if src.is_symlink() or not src.is_file():
        raise ValueError("native image not available")
    with src.open("rb") as f:
        data = f.read(64 * 1024**2 + 1)
    return materialize(name, key, data)


# dlclose is unsafe while device programs may hold addresses. Bound process
# lifetime residency by rejecting new images instead of evicting live modules.
_MAX_IMAGES = 16
_resident = {}
_loading = threading.RLock()


def _check_abi(mod, name):
    fields = tuple(getattr(mod, field, None) for field in ("abi", "kind", "tile"))
    if fields != (2, *KINDS[name]) or not callable(getattr(mod, "apply_into", None)):
        raise ValueError("unexpected native ABI")


def materialize(name, key, data):
    if name not in KINDS:
        raise ValueError("unknown native ABI")
    if not isinstance(data, bytes) or len(data) > 64 * 1024**2 or hashlib.sha256(data).hexdigest() != key:
        raise ValueError("native package digest mismatch")
    with _loading:
        if key in _resident:
            mod = _resident[key]
            if mod is None:
                raise ValueError("native image failed or is still loading, recycle Worker")
            _check_abi(mod, name)
            return mod
        if len(_resident) >= _MAX_IMAGES:
            raise ValueError("native residency budget reached, recycle Worker")
        from vllm_ascend_hotreload.artifacts import load

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rsi_tensor.so"
            path.write_bytes(data)
            # Import, ABI and probe failures can all leave process-resident code.
            # Reserve once per image before dlopen and never retry a failed one.
            _resident[key] = None
            mod = load("live_" + key + ".rsi_tensor", path)
        _check_abi(mod, name)
        _probe(mod)
        _resident[key] = mod
        return mod


def _probe(mod):
    import torch

    # Probe independent operands and a nonzero residual. Do not infer safety from an identity.
    for n, width in ((1, 1024), (3, 2048), (5, 4096), (9, 3072)):
        a = torch.arange(n*width + 128, dtype=torch.float32, device="npu")
        b = a * 0.5 + 2
        c = torch.full_like(a, -31)
        left, right, out = [t[64:-64].view(n, width) for t in (a, b, c)]
        old = a.clone(), b.clone()
        mod.apply_into(left, right, out)
        torch.npu.synchronize()
        ref = left if mod.kind == 1 else left + right
        if not (out.equal(ref) and a.equal(old[0]) and b.equal(old[1])
                and c[:64].eq(-31).all().item() and c[-64:].eq(-31).all().item()):
            raise ValueError("native probe failed")


def native_binding(target, site, variant, *, approved=None):
    import torch
    if not target.in_model:
        raise ValueError("native output transforms require a model module")
    if approved is None:
        mod, digest = resolve(variant), catalog()[variant]
    else:
        digest = approved.digest
        mod = materialize(approved.abi, digest, approved.payload)

    def transform(out):
        if not torch.is_tensor(out) or out.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError("expected a floating tensor")
        validate_size(out.shape, mod.tile)
        left = out.float().contiguous()
        dst = torch.empty_like(left)
        # An add with zero residual keeps the installed model's semantics.
        mod.apply_into(left, left if mod.kind == 1 else torch.zeros_like(left), dst)
        return dst.to(out.dtype)

    return Binding(target, site, variant, transform, digest)

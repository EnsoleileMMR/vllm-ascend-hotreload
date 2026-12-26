"""Replace the two HC combine dispatchers with a pinned Ascend C implementation.

Workers must be idle for preparation, installation and restoration. An existing
captured graph needs recapture on both transitions. The command line probe is
only for an isolated device, and does not measure model latency.
"""

from dataclasses import replace
from functools import lru_cache, partial
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re
import tempfile
import threading
from time import perf_counter
from types import MappingProxyType

from ..triton_live import KernelPatch, NumericalMismatch, private_caller
from ..triton_variants import layout

SITE = "qwen4.hc_combine_final"
KINDS = {"hc256": 256, "hc512": 512}
_MAX_BYTES = 64 * 1024**2
_MAX_ELEMENTS = 1 << 26
_MAX_IMAGES = 8
_resident = {}
_loading = threading.Lock()


@lru_cache(maxsize=1)
def catalog():
    entries = {}
    value = os.getenv("RSI_HC_NATIVE_CATALOG", "")
    for field in value.split(",") if value else ():
        abi, _, key = field.partition("=")
        if abi not in KINDS or abi in entries or key in entries.values() or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("invalid HC native catalog")
        entries[abi] = key
    return MappingProxyType(entries)


def _materialize(abi, digest, payload):
    """Verify even resident images. Never unload code referenced by a graph."""
    if abi not in KINDS or not isinstance(payload, bytes) or len(payload) > _MAX_BYTES:
        raise ValueError("invalid HC native package")
    if not payload.startswith(b"\x7fELF") or sha256(payload).hexdigest() != digest:
        raise ValueError("HC image format or digest mismatch")
    with _loading:
        if digest not in _resident:
            if len(_resident) >= _MAX_IMAGES:
                raise ValueError("HC native residency budget reached, recycle Worker")
            from ..artifacts import load

            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "rsi_hc.so"
                path.write_bytes(payload)
                # CPython may retain an extension even after an import failure.
                _resident[digest] = None
                _resident[digest] = load("live_" + digest + ".rsi_hc", path)
        module = _resident[digest]
        if (getattr(module, "abi", None) != 1 or getattr(module, "kind", None) != "hc_combine_final"
                or getattr(module, "tile", None) != KINDS[abi] or not callable(getattr(module, "apply_into", None))):
            raise ValueError("unexpected HC native ABI")
        return module


def _resolve(site, variant, payload, abi):
    if site != SITE or not isinstance(variant, str):
        raise ValueError("unapproved HC site or variant")
    if payload is None and abi is None:
        abi = variant
        digest = catalog().get(abi)
        directory = os.getenv("RSI_NATIVE_DIR")
        if not digest or not directory:
            raise ValueError("HC native package not pinned at launch")
        path = Path(directory) / (digest + ".so")
        if path.is_symlink() or not path.is_file():
            raise ValueError("HC native image not available")
        with path.open("rb") as file:
            payload = file.read(_MAX_BYTES + 1)
    else:
        # Only the Worker-side signed package adapter supplies these arguments.
        digest = variant
    return _materialize(abi, digest, payload), abi, digest


def _pack(tensor, shape):
    """Zero the missing rows and right-hand DMA padding on the current stream."""
    import torch

    if tensor.shape == shape:
        packed = tensor.float().contiguous()
        # A contiguous FP32 view may start at a non-aligned storage offset.
        return packed if packed.data_ptr() % 32 == 0 else packed.clone()
    packed = tensor.new_zeros(shape, dtype=torch.float32)
    if tensor.numel():
        packed[:tensor.shape[0], ..., :tensor.shape[-1]].copy_(tensor)
    return packed


def _launch(module, grid, x, block, weights, out, *metadata, **options):
    """Accept the original launch ABI. Only the FP32 combine runs in Ascend C."""
    import torch

    width, channels, weighted = options["GROUP_DIM"], options["HC_COUNT"], options["HAS_INJECTION"]
    if "FULL_BLOCK" in options:
        rows, xs, bs, ws, ys = metadata
        valid = rows
    else:
        xs, bs, ws, ys, valid = metadata
        rows = x.shape[0]
    padded = (width + 7) // 8 * 8
    if (min(rows, channels, width) < 1 or not 0 <= valid <= rows or rows * channels * padded > _MAX_ELEMENTS):
        raise ValueError("invalid or oversized HC native geometry")
    operands = [x, block, weights] if weighted else [x, block]
    if out.dtype != x.dtype or any(t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in operands):
        raise ValueError("unsupported HC native dtype")
    inputs = [layout.matrix(x, rows, channels * width, xs), layout.matrix(block, valid, width, bs)]
    if weighted:
        inputs.append(layout.matrix(weights, rows, channels, ws))
    layout.separate([layout.matrix(out, rows, channels * width, ys)], inputs)
    residual = _pack(x.view(rows, channels, width), (rows, channels, padded))
    values = _pack(block, (rows, padded))
    scales = _pack(weights, (rows, channels)) if weighted else x.new_ones((rows, channels), dtype=torch.float32)
    result = torch.empty_like(residual)
    module.apply_into(residual, values, scales, result)
    # Match the original store's single conversion to the residual dtype.
    out.view(rows, channels, width).copy_(result[..., :width])


def _native_probe(module, device="npu"):
    """Exercise the native output buffer itself, including partial DMA tiles."""
    import torch

    for rows, channels, width in ((1, 3, 8), (2, 5, module.tile + 8), (17, 4, 2048)):
        def operand(*shape):
            n = prod(shape)
            backing = torch.arange(n + 512, dtype=torch.float32, device=device)
            backing = (backing % 127 - 63) / 32
            return backing, backing[256:-256].view(shape)

        raw_x, x = operand(rows, channels, width)
        raw_b, b = operand(rows, width)
        raw_w, w = operand(rows, channels)
        # A BF16-rounded intermediate product would cancel the residual to zero.
        x[0, 0, 0] = -1.015625
        b[0, 0] = w[0, 0] = 1.0078125
        inputs = (raw_x, raw_b, raw_w)
        before = [t.clone() for t in inputs]
        expected = x + b[:, None, :] * w[:, :, None]
        guard = torch.full_like(raw_x, -73)
        out = guard[256:-256].view_as(x)
        module.apply_into(x, b, w, out)
        if device == "npu":
            torch.npu.synchronize()
        if not (guard[:256].eq(-73).all().item() and guard[-256:].eq(-73).all().item()):
            raise ValueError("HC native output sentinel damaged")
        if not all(a.equal(b) for a, b in zip(inputs, before)):
            raise ValueError("HC native probe mutated an input")
        if not out.equal(expected):
            raise NumericalMismatch("HC native arithmetic mismatch")


class NativePatch(KernelPatch):
    def stats(self):
        data = super().stats()
        for field in ("jit", "probe_jit", "unidentified_jit_launches"):
            data.pop(field)
        return dict(data, backend="ascendc", abi=self.abi, tile=KINDS[self.abi], native_digest=self.digest)


def prepare(site, variant, *, payload=None, abi=None):
    """Accept a pinned name, or authenticated bytes and their SHA from the Worker."""
    start = perf_counter()
    module, abi, digest = _resolve(site, variant, payload, abi)
    from ..triton_variants import qwen4

    # Borrow the checked upstream signatures and probes only. The replacement
    # does not invoke the retiled Triton implementation or the original kernel.
    targets, probe, capture, _ = qwen4.combine("tile" + str(KINDS[abi]))
    targets = [replace(t, invoke=partial(_launch, module)) for t in targets]
    patch = NativePatch(site, variant, targets, digest, capture)
    patch.abi = abi

    def verify(launchers):
        _native_probe(module)
        probe(launchers)
        candidate = private_caller(qwen4.hc, launchers, "_hc_combine_final", "_hc_combine_final_rowpair")
        for rows, channels, width in ((3, 5, 513), (17, 3, 259)):
            x = qwen4._input(rows, channels * width, 0.0625)
            block = qwen4._input(rows, width, 0.03125)
            weights = qwen4._input(rows, channels, 0.015625)
            qwen4._verify(qwen4.hc._hc_combine_final, candidate, x, block, weights, channels)

    patch.validate(verify)
    patch.prepare_ms = round((perf_counter() - start) * 1000, 3)
    return patch


def _rejections(module, device="npu"):
    """Offline only. Check native metadata errors against fully backed views."""
    import torch

    buffers = [torch.arange(256, device=device, dtype=torch.float32) + i for i in range(4)]
    before = [b.clone() for b in buffers]
    shapes = ((2, 3, 8), (2, 8), (2, 3), (2, 3, 8))

    def view(index, offset=64, stride=1, shape=None):
        shape = shape or shapes[index]
        return buffers[index][offset:offset + stride * prod(shape):stride].view(shape)

    x, block, weights, out = args = tuple(view(i) for i in range(4))
    rejected = []

    def reject(label, reason, *values):
        try:
            module.apply_into(*values)
        except RuntimeError as error:
            if reason not in str(error):
                raise RuntimeError(f"{label} rejected for unexpected reason: {error}") from error
        else:
            raise RuntimeError(f"accepted invalid HC native ABI input: {label}")
        if device == "npu":
            torch.npu.synchronize()
        if not all(a.equal(b) for a, b in zip(buffers, before)):
            raise RuntimeError(f"{label} changed a guarded operand")
        rejected.append(label)

    size = "within the HC limit"
    shape = "Invalid HC block"
    metadata = "aligned contiguous FP32"
    overlap = "HC output overlaps input"
    reject("empty", size, x[:0], block[:0], weights[:0], out[:0])
    reject("rank", size, x.flatten(1), block, weights, out.flatten(1))
    reject("partial_dma", size, x[..., :7], block[:, :7], weights, out[..., :7])
    reject("block_rows", shape, x, block[:1], weights, out)
    reject("weights", shape, x, block, weights.t(), out)
    reject("output", shape, x, block, weights, out.flatten(1))
    reject("out_is_x", overlap, x, block, weights, x)
    reject("overlap", overlap, x, block, weights, view(0, offset=72))
    reject("out_is_block", overlap, x, block, weights, view(1, shape=out.shape))
    reject("out_is_weights", overlap, x, block, weights, view(2, shape=out.shape))
    for i, label in enumerate(("x", "block", "weights", "out")):
        for fault, bad in (("unaligned", view(i, offset=65)), ("stride", view(i, stride=2)),
                           ("dtype", args[i].to(torch.bfloat16))):
            values = list(args)
            values[i] = bad
            reject(f"{fault}_{label}", metadata, *values)
    if device == "npu":
        reject("host", "Expected the current NPU", x.cpu(), block, weights, out)
        reject("mixed", metadata, x, block.cpu(), weights, out)
    return rejected


def _microcheck():
    import argparse
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=KINDS)
    parser.add_argument("--negative", action="store_true", help="check arithmetic errors and malformed ABI inputs")
    args = parser.parse_args()
    selected = [args.variant] if args.variant else list(catalog())
    if not selected:
        parser.error("set RSI_HC_NATIVE_CATALOG and RSI_NATIVE_DIR")
    from ..triton_variants import qwen4

    for variant in selected:
        patch = prepare(SITE, variant)
        baseline = qwen4.exercise(SITE)
        patch.install()
        try:
            for _ in range(2):
                previous = patch.calls
                output = qwen4.exercise(SITE)
                if patch.calls <= previous or not patch.stats()["current"] or not output.equal(baseline):
                    raise RuntimeError("HC native dispatch failed")
        finally:
            patch.restore()
        previous = patch.calls
        if not qwen4.exercise(SITE).equal(baseline) or patch.calls != previous or not patch.stats()["intact"]:
            raise RuntimeError("HC native rollback failed")
        report = dict(scope="synthetic_dispatch", **patch.stats())
        if args.negative:
            report["rejected_abi"] = _rejections(_resident[patch.digest])
            broken = SimpleNamespace(tile=KINDS[variant], apply_into=lambda x, b, w, out: out.copy_(x))
            try:
                _native_probe(broken)
            except NumericalMismatch as error:
                report["negative"] = {"rejected": True, "reason": str(error)}
            else:
                raise RuntimeError("incorrect HC candidate passed preflight")
        print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    _microcheck()

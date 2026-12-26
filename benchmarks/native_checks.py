"""Single-NPU checks for the approved live Ascend C catalog. No model or server required.

    python -m benchmarks.native_checks --output native.json --rounds 100

Supply RSI_NATIVE_DIR and RSI_NATIVE_CATALOG as for the worker. Guard regions can reveal
nearby writes. They cannot prove the absence of out-of-bounds reads or lifetime bugs.
"""

import argparse
import json
from math import prod
import os
from pathlib import Path
import statistics
import time

import torch

from vllm_ascend_hotreload.live import native
from vllm_ascend_hotreload.live.sites import Target


SEQUENCE = ("copy", "copy_small", "add", "copy_small", "copy")
GUARD = 64


def _check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _buffers(size, device, pad):
    """Keep independent CPU references, including the guard on each side."""
    index = torch.arange(size + 2 * pad, dtype=torch.float32, device="cpu")
    expected = ((index % 257 - 128) / 4, (index % 13 + 1) / 4, torch.full_like(index, -127))
    buffers = tuple(t.to(device, copy=True) for t in expected)
    return expected, buffers


def _operands(mod, shape, device, sync, pad=GUARD, shared_inputs=False):
    native.validate_size(shape, mod.tile)
    expected, buffers = _buffers(prod(shape), device, pad)
    x, rhs, dst = [t[pad:-pad].view(shape) for t in buffers]
    if shared_inputs:
        rhs = x
    mod.apply_into(x, rhs, dst)
    sync()
    a, b, c = expected
    reference = a if mod.kind == 1 else a + (a if shared_inputs else b)
    _check(torch.equal(dst.cpu(), reference[pad:-pad].view(shape)), f"incorrect result {shape}")
    for before, tensor in zip((a, b), buffers[:2]):
        _check(torch.equal(before, tensor.cpu()), "modified operand or input guard")
    after = buffers[2].cpu()
    _check(torch.equal(after[:pad], c[:pad]) and torch.equal(after[-pad:], c[-pad:]), "output guard changed")


def _rejections(mod, device, sync):
    tile = mod.tile
    # Every view has full backing storage. The C++ wrapper must reject bad metadata
    # before submitting any work, including for the otherwise-unused rhs of copy.
    expected, buffers = _buffers(2 * tile, device, GUARD)
    x, rhs, dst = (t[GUARD:GUARD + tile] for t in buffers)
    rejected = []

    def reject(label, reason, *args):
        before = [t.cpu().clone() for t in args]
        try:
            mod.apply_into(*args)
        except RuntimeError as exc:
            _check(reason in str(exc), f"{label} failed for an unexpected reason: {exc}")
        else:
            raise RuntimeError(f"accepted invalid ABI input {label}")
        sync()
        _check(all(torch.equal(t.cpu(), b) for t, b in zip(args, before)), f"{label} wrote to an argument")
        rejected.append(label)

    for label, shape in (("zero", (0,)), ("rank4", (1, 1, 1, tile)), ("tail", (tile - 1,))):
        reject(label, "Unsupported size", *(t[:prod(shape)].view(shape) for t in (x, rhs, dst)))
    reject("scalar", "Unsupported size", x[0], rhs[0], dst[0])
    reject("out_is_x", "Output overlaps input", x, rhs, x)
    reject("out_is_rhs", "Output overlaps input", x, rhs, rhs)
    offset = GUARD + 8
    reject("overlap", "Output overlaps input", x, rhs, buffers[0][offset:offset + tile])
    metadata = "Expected aligned contiguous FP32"
    reject("wrong_shape", metadata, x, rhs.view(2, -1), dst)
    reject("noncontiguous", metadata, x, rhs, buffers[2][GUARD:-GUARD:2])
    for index, label in enumerate(("x", "rhs", "out")):
        args = [x, rhs, dst]
        args[index] = buffers[index][GUARD + 1:GUARD + 1 + tile]
        _check(args[index].data_ptr() % 32 != 0, "test view is unexpectedly aligned")
        reject(f"unaligned_{label}", metadata, *args)
    for dtype in (torch.float16, torch.bfloat16, torch.int32):
        reject(str(dtype), metadata, *(t.to(dtype)[GUARD:GUARD + tile] for t in buffers))
    if x.device.type == "npu":
        reject("host_tensor", "Expected current NPU", x.cpu(), rhs, dst)
        reject("mixed_device", metadata, x, rhs.cpu(), dst)
    for initial, t in zip(expected, buffers):
        _check(torch.equal(t.cpu(), initial), "rejected call modified guarded storage")
    # Do not allocate the oversized case or send it to a device.
    native.validate_size((2**26,), tile)
    try:
        native.validate_size((2**26 + tile,), tile)
    except ValueError:
        return rejected
    raise RuntimeError("size validator accepted more than 2**26 elements")


class _Identity:
    def forward(self, x):
        return x


def _binding(name, device, sync, dtype):
    """The model adapter casts FP16 and BF16 to the FP32 ABI and uses zero residual."""
    layer = _Identity()
    target = Target(layer, "forward", True)
    binding = native.native_binding(target, "test.forward", name)
    original = target.method
    expected = torch.arange(3 * 2048, dtype=torch.float32, device="cpu").remainder(251).view(3, -1).to(dtype)
    value = expected.to(device, copy=True)
    binding.install()
    try:
        result = layer.forward(value)
        sync()
        stats = binding.stats()
        _check(stats["calls"] == 1 and stats["current"] and stats["installed"] and not stats["errors"],
               "inactive binding")
        _check(result.data_ptr() != value.data_ptr(), "output aliased input")
        _check(result.dtype == dtype and result.device == value.device, "output metadata changed")
        _check(torch.equal(result.cpu(), expected) and torch.equal(value.cpu(), expected), "binding changed values")
    finally:
        binding.restore()
    _check(target.method == original and layer.forward(value) is value, "failed to restore original method")


def _variant(mod, name, device, sync):
    _check((mod.abi, mod.kind, mod.tile) == (2, *native.KINDS[name]), "mismatched native metadata")
    tile = mod.tile
    # Include more than 32 tiles to exercise the device's strided block loop.
    shapes = ((tile,), (3, tile), (2, 5, tile), (33, tile), (2, 17, 2048))
    for shape in shapes:
        _operands(mod, shape, device, sync)
    _operands(mod, (3, tile), device, sync, pad=8, shared_inputs=True)
    rejected = _rejections(mod, device, sync)
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    for dtype in dtypes:
        _binding(name, device, sync, dtype)
    return {
        "abi": mod.abi, "kind": mod.kind, "tile": tile, "fp32_shapes": shapes,
        "shared_readonly_inputs": True, "nonzero_add": mod.kind == 2,
        "binding_dtypes": list(map(str, dtypes)), "rejected": rejected,
        "oversize_rejected_by_validator": True,
    }


def _memory():
    rss = next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmRSS:"))
    return {
        "allocated_bytes": torch.npu.memory_allocated(),
        "reserved_bytes": torch.npu.memory_reserved(),
        "peak_allocated_bytes": torch.npu.max_memory_allocated(),
        "rss_kib": int(rss.split()[1]),
        "open_fds": len(os.listdir("/proc/self/fd")),
    }


def _repeat(modules, device, sync, rounds, memory, reset_peak):
    def cycle():
        for name in SEQUENCE:
            mod = native.resolve(name)
            _check(mod is modules[name], "resident native module changed")
            _operands(mod, (3, 2048), device, sync)
            _binding(name, device, sync, torch.bfloat16)

    cycle()
    sync()
    reset_peak()
    initial = memory()
    samples, durations = [], []
    for i in range(rounds):
        start = time.perf_counter()
        cycle()
        sync()
        durations.append((time.perf_counter() - start) * 1000)
        samples.append(dict(round=i + 1, **memory()))
    return {
        "sequence": SEQUENCE, "rounds": rounds,
        "check_cycle_median_ms": statistics.median(durations),
        "initial": initial, "samples": samples,
        "drift": {key: samples[-1][key] - initial[key] for key in initial},
        "stable_allocated": all(s["allocated_bytes"] == initial["allocated_bytes"] for s in samples),
    }


def run(rounds=100):
    report = {"ok": False, "stage": "catalog", "variants": {}}
    try:
        _check(type(rounds) is int and rounds > 0, "rounds must be positive")
        catalog = native.catalog()
        _check(set(catalog) == set(SEQUENCE) and len(set(catalog.values())) == 3,
               "require distinct approved copy, copy_small, add modules")
        report["digests"] = catalog
        report["stage"] = "device"
        import torch_npu  # noqa: F401 -- register the NPU backend in standalone processes

        device = torch.device("npu", torch.npu.current_device())
        report["device"] = str(device)
        sync = torch.npu.synchronize
        with torch.inference_mode():
            modules = {}
            for name in dict.fromkeys(SEQUENCE):
                report["stage"] = name
                modules[name] = native.resolve(name)
                report["variants"][name] = _variant(modules[name], name, device, sync)
            report["stage"] = "repeat"
            report["repeat"] = _repeat(modules, device, sync, rounds, _memory, torch.npu.reset_peak_memory_stats)
            _check(report["repeat"]["stable_allocated"], "live allocated bytes drifted after warmup")
        report.update(ok=True, stage="complete")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        report = run(args.rounds)
        json.dump(report, output, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "repeat"}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

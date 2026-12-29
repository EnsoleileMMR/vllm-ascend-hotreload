"""Retile the real HyperConnection kernels behind registered vLLM operators.

Only model-specific launch ABIs live here. Both the small and the large-row
launchers call the same replacement implementation with explicit row strides.
Do not patch the Python wrapper: torch.ops may already hold the old wrapper.
"""
import sys
from types import SimpleNamespace

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.qwen4_exp import hc

from ..triton_live import Launch, NumericalMismatch, private_caller
from . import layout


@triton.jit
def _tile_offset(TILE: tl.constexpr):
    return tl.program_id(1) * TILE + tl.arange(0, TILE)


@triton.jit
def _combine_tiled(
    x, block, weights, out, xs, bs, ws, ys, valid_rows,
    WIDTH: tl.constexpr, CHANNELS: tl.constexpr, WEIGHTED: tl.constexpr, TILE: tl.constexpr,
):
    # Flatten the batch and channel axes, and widen row offsets before
    # computing addresses. Padded rows may have no corresponding block row.
    row_channel = tl.program_id(0)
    row = (row_channel // CHANNELS).to(tl.int64)
    channel = row_channel % CHANNELS
    col = _tile_offset(TILE)
    mask = col < WIDTH
    offset = channel * WIDTH + col
    residual = tl.load(x + xs * row + offset, mask, 0.0).to(tl.float32)
    value = tl.load(block + bs * row + col, mask & (row < valid_rows), 0.0).to(tl.float32)
    if WEIGHTED:
        value *= tl.load(weights + ws * row + channel).to(tl.float32)
    tl.store(out + ys * row + offset, residual + value, mask)


@triton.jit
def _gate_tiled(
    x, gates, out, xs, gs, ys,
    WIDTH: tl.constexpr, CHANNELS: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = _tile_offset(TILE)
    mask = col < WIDTH
    total = tl.zeros([TILE], dtype=tl.float32)
    for channel in tl.static_range(CHANNELS):
        idx = col + channel * WIDTH
        value = tl.load(x + row * xs + idx, mask, 0.0).to(tl.float32)
        gate_value = tl.load(gates + row * gs + idx, mask, 0.0).to(tl.float32)
        total += tl.sigmoid(gate_value) * value
    tl.store(out + row * ys + col, total / CHANNELS, mask)


def _target(name, caller, arguments, invoke):
    output = 2 if caller == "_hc_gate_mix" else 3
    return Launch(hc, name, caller, tuple(arguments.split()), invoke, outputs=(output,))


def _input(rows, dim, scale):
    # Deterministic values with non-unit row strides, independent of model RNG.
    data = torch.arange(rows * (dim + 16), device="npu", dtype=torch.float32)
    values = ((data % 127 - 63) * scale).to(torch.bfloat16)
    return values.reshape(rows, -1)[:, :dim]


def exercise(site):
    """Exercise an already registered torch.ops binding on an idle device."""
    x = _input(4, 8192, 0.0625).contiguous()
    if site == "qwen4.hc_combine_final":
        block = _input(4, 2048, 0.03125).contiguous()
        weights = _input(4, 4, 0.015625).contiguous()
        result = hc.combine_final(x, block, weights, 4)
    elif site == "qwen4.hc_gate_mix":
        result = hc.hc_gate_mix(x, _input(4, 8192, 0.125).contiguous(), 4)
    else:
        raise ValueError("unsupported HC probe")
    torch.npu.synchronize()
    return result


def _verify(reference, candidate, *args):
    original = [v.clone() for v in args if torch.is_tensor(v)]
    expected = reference(*args)
    actual = candidate(*args)
    torch.npu.synchronize()
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not actual.equal(expected):
        raise NumericalMismatch("Triton preflight output mismatch")
    if not all(x.equal(y) for x, y in zip(original, (v for v in args if torch.is_tensor(v)))):
        raise ValueError("Triton preflight mutated an input")


def _recipe(targets, probe):
    capture = getattr(torch.npu, "is_current_stream_capturing", lambda: False)
    return targets, probe, capture, [hc, layout, sys.modules[__name__]]


def combine(variant):
    tile = {"tile512": 512, "tile256": 256}[variant]

    def launch(grid, x, block, weights, out, *metadata, **options):
        width = options["GROUP_DIM"]
        channels = options["HC_COUNT"]
        weighted = options["HAS_INJECTION"]
        if "FULL_BLOCK" in options:
            rows, xs, bs, ws, ys = metadata
            valid = rows
        else:
            xs, bs, ws, ys, valid = metadata
            rows = x.shape[0]
        if not 0 <= valid <= rows:
            raise ValueError("invalid block row count")
        layout.axis(rows * channels)
        layout.axis(width * channels + (-width) % tile)
        inputs = [layout.matrix(x, rows, width * channels, xs), layout.matrix(block, valid, width, bs)]
        if weighted:
            inputs.append(layout.matrix(weights, rows, channels, ws))
        layout.separate([layout.matrix(out, rows, width * channels, ys)], inputs)
        sizes = (rows * channels, triton.cdiv(width, tile))
        flags = {"enable_fp_fusion": options["enable_fp_fusion"]} if "enable_fp_fusion" in options else {}
        return _combine_tiled[sizes](
            x, block, weights, out, xs, bs, ws, ys, valid, width, channels, weighted, tile, **flags,
        )

    launch.jit, launch.expected = _combine_tiled, {"TILE": tile}
    ptrs = "residual_ptr block_output_ptr injection_ptr output_ptr "
    strides = "stride_residual_row stride_block_row stride_injection_row stride_output_row "
    spec = "GROUP_DIM HC_COUNT HAS_INJECTION "
    targets = [
        _target(
            "_hc_combine_final_kernel", "_hc_combine_final",
            ptrs + strides + "block_rows " + spec + "BLOCK_SIZE", launch,
        ),
        _target(
            "_hc_combine_final_rowpair_kernel", "_hc_combine_final_rowpair",
            ptrs + "rows " + strides + spec + "FULL_BLOCK TAIL_BLOCK", launch,
        ),
    ]

    def probe(launchers):
        candidate = private_caller(hc, launchers, "_hc_combine_final", "_hc_combine_final_rowpair")
        for rows, valid, width in ((1, 1, 2048), (4, 3, 2048), (17, 17, 2048), (3, 3, 259)):
            residual = _input(rows, width * 4, 0.0625)
            block = _input(valid, width, 0.03125)
            weights = _input(rows, 4, 0.015625) if width == 2048 else None
            _verify(hc._hc_combine_final, candidate, residual, block, weights, 4)

    return _recipe(targets, probe)


def gate(variant):
    tile = {"tile256": 256, "tile128": 128}[variant]

    def launch(grid, x, gates, out, *metadata, **options):
        width = options["GROUP_DIM"]
        channels = options["HC_COUNT"]
        xs, gs, ys = metadata[-3:]
        rows = x.shape[0]
        layout.axis(rows)
        layout.axis(width * channels + (-width) % tile)
        layout.separate(
            [layout.matrix(out, rows, width, ys)],
            [layout.matrix(x, rows, width * channels, xs), layout.matrix(gates, rows, width * channels, gs)],
        )
        sizes = (rows, triton.cdiv(width, tile))
        return _gate_tiled[sizes](x, gates, out, xs, gs, ys, width, channels, tile)

    launch.jit, launch.expected = _gate_tiled, {"TILE": tile}
    ptrs = "x_ptr gate_ptr output_ptr "
    spec = "stride_x_row stride_gate_row stride_output_row GROUP_DIM HC_COUNT "
    targets = [
        _target("_hc_gate_mix_kernel", "_hc_gate_mix", ptrs + spec + "BLOCK_SIZE", launch),
        _target(
            "_hc_gate_mix_row_block_kernel", "_hc_gate_mix",
            ptrs + "rows " + spec + "ROWS_PER_BLOCK BLOCK_SIZE WIDE_OFFSETS", launch,
        ),
    ]

    def probe(launchers):
        candidate = private_caller(hc, launchers, "_hc_gate_mix")
        for rows, width in ((1, 2048), (8, 2048), (129, 2048), (3, 259)):
            _verify(hc._hc_gate_mix, candidate, _input(rows, width * 4, 0.0625), _input(rows, width * 4, 0.125), 4)
        # The device profile may never choose the row-block branch. Exercise
        # both dispatchers in private globals, without overriding a live policy.
        reference = private_caller(hc, {}, "_hc_gate_mix")
        for enabled in (True, False):
            local = SimpleNamespace(qwen4exp_hc_gate_mix_row_block_min_rows=1, supports=lambda _: enabled)
            for fn in (reference, candidate):
                fn.__globals__["get_current_hardware_profile"] = lambda: local
            _verify(reference, candidate, _input(17, 8192, 0.0625), _input(17, 8192, 0.125), 4)

    return _recipe(targets, probe)

"""Shared Gated DeltaNet prefill path, independent of model structure."""
from importlib import import_module
import sys

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

from ..triton_live import Launch, NumericalMismatch, private_caller
from . import layout

owner = import_module("vllm_ascend.ops.triton.fused_gdn_gating")


@triton.jit(do_not_specialize=["rows", "heads", "beta", "threshold"])
def _tiles(
    logits, gates, exponent, raw_a, raw_b, offset, rows, heads, beta, threshold,
    RAW: tl.constexpr, ROWS: tl.constexpr,
):
    # One program per token/head tile, no dependence on vector core count.
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    head = tl.program_id(1) * 8 + tl.arange(0, 8)
    indices = row[:, None] * heads + head[None, :]
    active = (row[:, None] < rows) & (head[None, :] < heads)
    u = tl.load(raw_a + indices, active, 0.0).to(tl.float32)
    v = tl.load(raw_b + indices, active, 0.0)
    bias = tl.load(offset + head, head < heads, 0.0).to(tl.float32)
    scale = tl.load(exponent + head, head < heads, 0.0).to(tl.float32)
    z = u + bias[None, :]
    soft = tl.where(beta * z <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * z)), z)
    tl.store(logits + indices, -tl.exp(scale[None, :]) * soft, active)
    if RAW:
        tl.store(gates + indices, v, active)
    else:
        tl.store(gates + indices, tl.sigmoid(v.to(tl.float32)), active)


def _inputs(rows, heads):
    seq = torch.arange(rows * heads, dtype=torch.float32, device="npu").view(rows, heads)
    exp = torch.arange(heads, dtype=torch.float32, device="npu") / 16 - 1
    a = (seq % 51 - 25).to(torch.bfloat16)
    b = ((seq % 43 - 21) * 0.125).to(torch.bfloat16)
    return exp, a, b, (exp * 0.5).to(torch.bfloat16)


def exercise():
    outputs = owner.fused_gdn_gating_patch(*_inputs(17, 16))
    return torch.cat([x.float().flatten() for x in outputs])


def build(variant):
    init_device_properties_triton()
    chunk = {"rows32": 32, "rows16": 16}[variant]

    def launch(grid, g, beta_out, exponent, a, b, bias, length, heads, rows, beta, threshold, **meta):
        if length != 1 or heads <= 0 or rows <= 0:
            raise ValueError("expected nonempty GDN [tokens, heads] inputs")
        layout.axis(rows, chunk)
        layout.axis(heads, 8)
        layout.separate(
            [layout.flat(g, rows, heads), layout.flat(beta_out, rows, heads)],
            [layout.flat(exponent, heads), layout.flat(a, rows, heads),
             layout.flat(b, rows, heads), layout.flat(bias, heads)],
        )
        return _tiles[(triton.cdiv(rows, chunk), triton.cdiv(heads, 8))](
            g, beta_out, exponent, a, b, bias, rows, heads, beta, threshold,
            meta["OUTPUT_RAW_BETA"] if has_raw else False, chunk,
        )

    launch.jit, launch.expected = _tiles, {"ROWS": chunk}
    names = (
        "g beta_output A_log a b dt_bias seq_len NUM_HEADS NUM_BATCHES beta threshold "
        "OUTPUT_RAW_BETA BLK_HEADS BLK_BATCHES ROW_ITER"
    )
    # A5 v0.34rc1 always applies sigmoid. Keep the explicitly versioned
    # signature strict and reject any other ABI before a single probe launch.
    actual_names = tuple(getattr(owner.fused_gdn_gating_kernel, "arg_names", ()))
    has_raw = "OUTPUT_RAW_BETA" in actual_names
    if not has_raw:
        names = names.replace("OUTPUT_RAW_BETA ", "")
    if actual_names != tuple(names.split()):
        raise ValueError("unsupported GDN gating ABI")
    target = Launch(
        owner, "fused_gdn_gating_kernel", "fused_gdn_gating_patch", tuple(names.split()), launch, outputs=(0, 1),
        parent_constants=("BLK_HEADS", "BLK_BATCHES"),
    )

    def probe(launchers):
        caller = private_caller(owner, launchers, target.caller)
        # Use both raw beta (Chunk32) and sigmoid branches, including a head tail.
        for rows, heads, raw in ((1, 8, False), (17, 16, True), (33, 32, False), (65, 13, True)):
            args = _inputs(rows, heads)
            before = tuple(x.clone() for x in args)
            mode = {"output_raw_beta": raw} if has_raw else {}
            expected = owner.fused_gdn_gating_patch(*args, **mode)
            actual = caller(*args, **mode)
            torch.npu.synchronize()
            if any(not x.equal(y) for x, y in zip(args, before)):
                raise ValueError("GDN input mutation in preflight")
            if any(x.dtype != y.dtype or not x.equal(y) for x, y in zip(actual, expected)):
                raise NumericalMismatch("GDN preflight mismatch")

    return [target], probe, getattr(torch.npu, "is_current_stream_capturing", lambda: False), [
        owner, layout, sys.modules[__name__],
    ]

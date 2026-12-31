"""Functional TextGR operands for direct checks of graph-only Qwen4 entries.

These shapes come from the running model, never from candidate code. This
module does not import the application, build a JIT wrapper or change RNG.
"""
from types import FunctionType, ModuleType

MODULE = "vllm_ascend.ops.triton.qwen4_exp.hc"
ENTRIES = frozenset(("_hc_gate_mix", "_hc_silu", "_hc_down_silu_inject", "_grouped_gemma_rmsnorm"))


def input_tensor(rows, dim, scale):
    import torch
    data = torch.arange(rows * (dim + 16), device="npu", dtype=torch.float32)
    values = ((data % 127 - 63) * scale).to(torch.bfloat16)
    return values.reshape(rows, -1)[:, :dim]


def describe(target, runner, extra=()):
    """Return only scalars. Other models, ABIs and deployment modes remain strict."""
    owner, fn = target.owner, target.method
    if (type(owner) is not ModuleType or owner.__name__ != MODULE or type(fn) is not FunctionType
            or fn.__name__ not in ENTRIES or vars(owner).get(fn.__name__) is not fn
            or fn.__globals__ is not vars(owner)):
        return
    model = runner.vllm_config.model_config
    cfg = getattr(model, "hf_text_config", None)
    channels, hidden, rank = (getattr(cfg, k, None) for k in ("hc_count", "hidden_size", "hc_lowrank"))
    if (not all(type(v) is int and v > 0 for v in (channels, hidden, rank))
            or channels * hidden > 16384 or rank > 2048 or channels > 16
            or str(getattr(model, "dtype", None)) != "torch.bfloat16"):
        return
    rows = {1, 2, 4, 8} | {n for n in extra if 0 < n <= 128}
    if fn.__name__ == "_hc_gate_mix":
        from ..live.operator_probe import _boundaries
        rows.update(n for n in _boundaries(fn) if n <= 2048)
    return dict(name=fn.__name__, hidden=hidden, rank=rank, channels=channels,
                eps=float(getattr(cfg, "rms_norm_eps", 1e-6)), rows=sorted(rows))


def inputs(test, rows):
    name = test["name"]
    channels, hidden, rank = test["channels"], test["hidden"], test["rank"]
    if name == "_hc_silu":
        return input_tensor(rows, rank, 0.03125), channels
    if name == "_hc_down_silu_inject":
        return input_tensor(rows, rank + channels, 0.03125).contiguous(), rank, channels
    x = input_tensor(rows, hidden * channels, 0.0625).contiguous()
    if name == "_hc_gate_mix":
        return x, input_tensor(rows, hidden * channels, 0.125).contiguous(), channels
    if name == "_grouped_gemma_rmsnorm":
        return x, input_tensor(1, hidden, 0.03125).reshape(-1), test["eps"], channels
    raise ValueError("no operand contract")

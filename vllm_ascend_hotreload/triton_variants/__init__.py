"""Locally reviewed model adapters. No device imports during site enumeration."""
from dataclasses import dataclass
from typing import Callable


def capture_probe(torch):
    """Observe actual stream capture even for a normally eager launcher."""
    return getattr(getattr(torch, "npu", None), "is_current_stream_capturing", lambda: False)


class NumericalMismatch(ValueError):
    """The candidate ran but changed at least one expected output."""


@dataclass(frozen=True)
class Recipe:
    variants: tuple[str, ...]
    build: Callable
    exercise: Callable | None = None
    module: str = ""
    kernels: tuple[str, ...] = ()
    in_model: bool = True

    def contract(self):
        """Build the reference ABI and preflight, including source-only sites."""
        return self.build(self.variants[0] if self.variants else None)


def _combine(variant):
    from .qwen4 import combine
    return combine(variant)


def _gate(variant):
    from .qwen4 import gate
    return gate(variant)


def _exercise(site):
    from .qwen4 import exercise
    return exercise(site)


def _gdn(variant):
    from .gdn import build
    return build(variant)


def _gdn_exercise(site):
    from .gdn import exercise
    return exercise()


def _softmax(variant):
    from .sampling import log_softmax
    return log_softmax(variant)


def _ranks(variant):
    from .sampling import build
    return build(variant)


def _ranks_exercise(site):
    from .sampling import exercise
    return exercise()


def catalog() -> dict[str, Recipe]:
    hc = "vllm_ascend.ops.triton.qwen4_exp.hc"
    return {
        "qwen4.hc_combine_final": Recipe(
            ("tile512", "tile256"), _combine, _exercise, hc,
            ("_hc_combine_final_kernel", "_hc_combine_final_rowpair_kernel"),
        ),
        "qwen4.hc_gate_mix": Recipe(
            ("tile256", "tile128"), _gate, _exercise, hc,
            ("_hc_gate_mix_kernel", "_hc_gate_mix_row_block_kernel"),
        ),
        "gdn.fused_gating": Recipe(
            ("rows32", "rows16"), _gdn, _gdn_exercise,
            "vllm_ascend.ops.triton.fused_gdn_gating", ("fused_gdn_gating_kernel",),
        ),
        # Only a reviewed, ABI-identical workspace JIT edit can select this site.
        "sample.log_softmax": Recipe(
            (), _softmax, None, "vllm_ascend.worker.v2.sample.logprob",
            ("_topk_log_softmax_kernel",), in_model=False,
        ),
        "sample.token_ranks": Recipe(
            ("tile4096", "tile2048"), _ranks, _ranks_exercise,
            "vllm_ascend.worker.v2.sample.logprob", ("_ranks_kernel",), in_model=False,
        ),
    }

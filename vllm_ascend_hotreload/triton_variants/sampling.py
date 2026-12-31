"""Model-independent token ranks in the vLLM V2 logprob sampler."""
from importlib import import_module
import sys

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

from ..triton_live import Launch, NumericalMismatch, private_caller
from . import layout

owner = import_module("vllm_ascend.worker.v2.sample.logprob")


@triton.jit
def _rank(out, logits, stride, ids, vocab, extent, TILE: tl.constexpr):
    # Model sampling emits one rank per row, counting ties inclusively.
    row = tl.program_id(0)
    begin = row.to(tl.int64) * stride
    selected = tl.load(ids + row)
    valid = (selected >= 0) & (selected < vocab)
    pivot = tl.load(logits + begin + tl.where(valid, selected, 0))
    counts = tl.zeros((TILE,), dtype=tl.int32)
    for start in range(0, extent, TILE):
        col = start + tl.arange(0, TILE)
        scores = tl.load(logits + begin + col, col < vocab, -float("inf"))
        counts += (scores >= pivot).to(tl.int32)
    tl.store(out + row, tl.where(valid, tl.sum(counts, 0), -1))


def _inputs(rows, width):
    values = torch.arange(rows * (width + 16), dtype=torch.float32, device="npu").reshape(rows, -1)
    scores = (values % 113 - 56)[:, :width]
    selected = torch.arange(rows, dtype=torch.int64, device="npu")
    return scores, selected


def exercise():
    scores, selected = _inputs(4, 8193)
    return owner.compute_topk_scores(scores, 0, selected, logits_mode=True).selected_token_ranks


def build(variant):
    init_device_properties_triton()
    tile = {"tile4096": 4096, "tile2048": 2048}[variant]

    def launch(grid, out, logits, stride, ids, width, rows, rows_per_core, **meta):
        block = meta["BLOCK_SIZE"]
        if block % tile or rows <= 0 or width <= 0:
            raise ValueError("unsupported sampled-token rank launch")
        layout.axis(rows)
        layout.axis(width, block)
        layout.separate(
            [layout.flat(out, rows)], [layout.matrix(logits, rows, width, stride), layout.flat(ids, rows)],
        )
        # Preserve the old wrapper's logical padded extent, even for -inf ties.
        return _rank[(rows,)](out, logits, stride, ids, width, triton.cdiv(width, block) * block,
                              tile, multibuffer=False)

    launch.jit, launch.expected = _rank, {"TILE": tile}
    names = "output_ptr logits_ptr logits_stride token_ids_ptr vocab_size batch_size rows_per_core BLOCK_SIZE"
    target = Launch(
        owner, "_ranks_kernel", "compute_topk_scores", tuple(names.split()), launch, outputs=(0,),
        parent_constants=("BLOCK_SIZE",),
    )

    def probe(launchers):
        caller = private_caller(owner, launchers, target.caller)
        for rows, width in ((1, 1024), (4, 8193), (9, 32768)):
            scores, selected = _inputs(rows, width)
            saved = scores.clone(), selected.clone()
            original = owner.compute_topk_scores(scores, 0, selected, logits_mode=True)
            result = caller(scores, 0, selected, logits_mode=True)
            torch.npu.synchronize()
            ranks = result.selected_token_ranks
            expected = (scores >= scores.gather(1, selected.long()[:, None])).sum(dim=-1)
            if not scores.equal(saved[0]) or not selected.equal(saved[1]):
                raise ValueError("rank probe mutated input")
            if not ranks.equal(original.selected_token_ranks) or not ranks.equal(expected):
                raise NumericalMismatch("sampled-token rank mismatch")

    from . import capture_probe
    return [target], probe, capture_probe(torch), [owner, layout, sys.modules[__name__]]



def log_softmax(variant):
    """Source-only launcher for V2 logprobs. Top-k width depends on the request."""
    if variant is not None:
        raise ValueError("only source edits supported for sample.log_softmax")
    init_device_properties_triton()
    names = ("output_ptr logits_ptr logits_stride topk_ids_ptr topk_ids_stride topk "
             "vocab_size BLOCK_SIZE TOPK_BLOCK_SIZE")

    def unbound(*args, **kwargs):
        raise ValueError("missing reviewed logprob binding")

    target = Launch(
        owner, "_topk_log_softmax_kernel", "compute_token_logprobs", tuple(names.split()),
        unbound, outputs=(0,), parent_constants=("BLOCK_SIZE",),
    )

    def probe(launchers):
        caller = private_caller(owner, launchers, target.caller)
        # Ragged logits, non-contiguous rows and a partial second vocab tile.
        for rows, width, count in ((1, 257, 2), (2, 15361, 5)):
            scores, _ = _inputs(rows, width)
            ids = torch.arange(rows * (count + 1), dtype=torch.int64, device="npu").reshape(rows, -1)
            ids = (ids * (width - 1) % width)[:, :count]
            before = scores.clone(), ids.clone()
            expected = owner.compute_token_logprobs(scores, ids)
            actual = caller(scores, ids)
            torch.npu.synchronize()
            if not scores.equal(before[0]) or not ids.equal(before[1]):
                raise ValueError("logprob preflight mutated input")
            if actual.dtype != expected.dtype or not actual.equal(expected) or not actual.isfinite().all().item():
                raise NumericalMismatch("top-k logprob mismatch")

    return [target], probe, lambda: False, [owner, sys.modules[__name__]]

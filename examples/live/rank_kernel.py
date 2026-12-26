"""Example signed Triton source for sample.token_ranks, built after engine startup."""
from dataclasses import replace
from hashlib import sha256
import inspect

from vllm.triton_utils import tl, triton

from vllm_ascend_hotreload.triton_live import KernelPatch
from vllm_ascend_hotreload.triton_variants import layout, sampling


@triton.jit
def _scan(out, scores, ids, stride, vocab, padded, TILE: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row)
    start = row.to(tl.int64) * stride
    valid = (token >= 0) & (token < vocab)
    selected = tl.load(scores + start + tl.where(valid, token, 0))
    total = tl.full((1,), 0, tl.int32)
    for chunk in range(0, padded, TILE):
        idx = chunk + tl.arange(0, TILE)
        values = tl.load(scores + start + idx, idx < vocab, -float("inf"))
        total += tl.sum((values >= selected).to(tl.int32), 0)
    tl.store(out + row + tl.arange(0, 1), tl.where(valid, total, -1))


def _launch(grid, out, scores, stride, ids, width, rows, rows_per_core, **meta):
    block = meta["BLOCK_SIZE"]
    if block % 1024 or min(width, rows) <= 0:
        raise ValueError("incompatible rank launch")
    layout.axis(rows)
    layout.axis(width, block)
    layout.separate([layout.flat(out, rows)],
                    [layout.matrix(scores, rows, width, stride), layout.flat(ids, rows)])
    extent = triton.cdiv(width, block) * block
    return _scan[(rows,)](out, scores, ids, stride, width, extent, 1024, multibuffer=False)


def build():
    targets, probe, capture, _ = sampling.build("tile2048")
    target = replace(targets[0], invoke=_launch)
    digest = sha256(inspect.getsource(sampling).encode()).hexdigest()
    patch = KernelPatch("sample.token_ranks", "scan1024", [target], digest, capture)
    patch.validate(probe)
    return patch

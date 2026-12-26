"""Sign this whole file as triton-v1 for gdn.fused_gating.

Keep all editable JIT helpers in this file. Tune ROWS offline and sign the
winner. Dynamic autotuning is intentionally outside this example's contract.
Install through the Worker transaction so captured model graphs are rebuilt.
"""

from dataclasses import replace
from functools import partial
from hashlib import sha256
import inspect
import linecache
from time import perf_counter

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend_hotreload import triton_live
from vllm_ascend_hotreload.triton_variants import gdn, layout


ROWS = 16


@triton.jit
def _softplus(z, beta, threshold):
    scaled = beta * z
    active = scaled <= threshold
    # Keep the discarded exponential finite above the softplus threshold.
    exponent = tl.where(active, scaled, 0.0)
    return tl.where(active, (1 / beta) * tl.log(1 + tl.exp(exponent)), z)


@triton.jit(do_not_specialize=["rows", "heads", "beta", "threshold"])
def _gating(g, gates, scales, a, b, bias, rows, heads, beta, threshold,
            RAW: tl.constexpr, TILE: tl.constexpr, REVISION: tl.constexpr):
    # REVISION explicitly specializes this caller on its signed dependency set.
    row = (tl.program_id(0) * TILE + tl.arange(0, TILE)).to(tl.int64)
    head = tl.program_id(1) * 8 + tl.arange(0, 8)
    indices = row[:, None] * heads + head[None, :]
    mask = (row[:, None] < rows) & (head[None, :] < heads)
    u = tl.load(a + indices, mask, 0.0).to(tl.float32)
    v = tl.load(b + indices, mask, 0.0)
    offset = tl.load(bias + head, head < heads, 0.0).to(tl.float32)
    scale = tl.load(scales + head, head < heads, 0.0).to(tl.float32)
    activation = _softplus(u + offset[None, :], beta, threshold)
    tl.store(g + indices, -tl.exp(scale[None, :]) * activation, mask)
    if RAW:
        tl.store(gates + indices, v, mask)
    else:
        tl.store(gates + indices, tl.sigmoid(v.to(tl.float32)), mask)


def _launch(kernel, helper, tile, revision, grid, g, gates, scales, a, b, bias,
            length, heads, rows, beta, threshold, **meta):
    if kernel is not _gating or helper is not _softplus or tile != ROWS:
        raise RuntimeError("GDN dependency drift after preparation")
    if length != 1 or heads <= 0 or rows <= 0:
        raise ValueError("expected nonempty GDN tokens and heads")
    layout.axis(rows, tile)
    layout.axis(heads, 8)
    layout.separate(
        [layout.flat(g, rows, heads), layout.flat(gates, rows, heads)],
        [layout.flat(scales, heads), layout.flat(a, rows, heads),
         layout.flat(b, rows, heads), layout.flat(bias, heads)],
    )
    return kernel[(triton.cdiv(rows, tile), triton.cdiv(heads, 8))](
        g, gates, scales, a, b, bias, rows, heads, beta, threshold, meta["OUTPUT_RAW_BETA"], tile, revision,
    )


def _dependencies():
    if type(ROWS) is not int or ROWS not in (16, 32):
        raise ValueError("select a reviewed offline GDN tile")
    for jit in (_gating, _softplus):
        if type(jit) is not type(gdn._tiles):
            raise ValueError("expected plain JIT, dynamic autotune is unsupported")
        if getattr(getattr(jit, "fn", None), "__globals__", None) is not globals():
            raise ValueError("GDN helpers must belong to the signed source")
    payload = "".join(linecache.getlines(__file__)).encode("utf-8")
    if __name__ != "rsi_" + sha256(payload).hexdigest():
        raise ValueError("GDN source does not match the signed module")
    # Bind the adapter and the host launch ABI as well as helper/config changes.
    dependencies = [sha256(payload).digest()]
    for module in (gdn.owner, gdn, layout, triton_live):
        dependencies.append(sha256(inspect.getsource(module).encode("utf-8")).digest())
    return sha256(b"".join(dependencies)).hexdigest()


def build():
    start = perf_counter()
    digest = _dependencies()
    targets, probe, capture, _ = gdn.build("rows" + str(ROWS))
    # A compact constexpr isolates Triton's specialization even on backends
    # that do not include transitive helper bodies in the in-process key.
    invoke = partial(_launch, _gating, _softplus, ROWS, int(digest[:15], 16))
    target = replace(targets[0], invoke=invoke)
    patch = triton_live.KernelPatch("gdn.fused_gating", "linked", [target], digest, capture)

    def verify(launchers):
        probe(launchers)
        caller = triton_live.private_caller(gdn.owner, launchers, target.caller)
        args = gdn._inputs(5, 9)
        args[1][0, 0] = 128
        args[1][0, 1] = -128
        before = [item.clone() for item in args]
        expected = gdn.owner.fused_gdn_gating_patch(*args, threshold=12.0)
        actual = caller(*args, threshold=12.0)
        torch.npu.synchronize()
        if not all(a.equal(b) for a, b in zip(args, before)):
            raise ValueError("GDN helper preflight modified an input")
        if any(a.dtype != b.dtype or not a.equal(b) for a, b in zip(expected, actual)):
            raise triton_live.NumericalMismatch("GDN helper preflight mismatch")

    patch.validate(verify)
    stats = patch.stats()
    if not stats["probe_jit"] or stats["unidentified_jit_launches"]:
        raise ValueError("GDN JIT identity unavailable")
    patch.prepare_ms = round((perf_counter() - start) * 1000, 3)
    return patch

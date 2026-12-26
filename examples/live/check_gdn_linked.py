"""Run signed GDN A/B transitions on a separate, idle NPU process.

    python -m examples.live.check_gdn_linked --negative
    python -m examples.live.check_gdn_linked --tune --rows 128 --heads 16 --emit-tuned /tmp/gdn_chosen.py

Uses an ephemeral test key and a private temporary store. Never point a live
service at this store. Measures synthetic calls to the original GDN wrapper.
Triton hashes identify specializations, not the bytes of device instructions.
Review and sign any emitted file separately for the target deployment.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

from vllm_ascend_hotreload.live import approved, packages
from vllm_ascend_hotreload.triton_live import NumericalMismatch


SITE = "gdn.fused_gating"
SOURCE = Path(__file__).with_name("gdn_linked.py")


def _edit(text, before, after):
    if text.count(before) != 1:
        raise ValueError("example changed, review the test edit")
    return text.replace(before, after)


def _sources(negative):
    edited = SOURCE.read_text(encoding="utf-8")
    inputs = {
        "initial": _edit(edited, "exponent = tl.where(active, scaled, 0.0)", "exponent = scaled"),
        "helper": edited,
        "config": _edit(edited, "ROWS = 16", "ROWS = 32"),
    }
    if negative:
        inputs["bad_helper"] = _edit(edited, "return tl.where(active,", "return 1.0 + tl.where(active,")
        inputs["bad_tile"] = _edit(edited, "ROWS = 16", "ROWS = 12")
        decorator = "@triton.autotune(configs=[triton.Config({'TILE': 16})], key=['heads'])\n"
        inputs["autotune"] = _edit(edited, "@triton.jit(do_not_specialize", decorator + "@triton.jit(do_not_specialize")
    return inputs


@contextmanager
def _signed(negative):
    with tempfile.TemporaryDirectory() as root:
        base = Path(root).resolve()
        key, store = base / "offline", base / "grants"
        profile = "isolated-gdn-probe"
        env = {"RSI_LIVE_STORE": str(store), "RSI_LIVE_PROFILE": profile,
               "RSI_LIVE_PUBKEY_HEX": approved.keygen(key)}
        variants = {}
        for label, text in _sources(negative).items():
            path = base / (label + ".py")
            path.write_bytes(text.encode("utf-8"))
            variants[label] = approved.publish(
                store=store, key=key, profile=profile, kind="triton", site=SITE, file=path,
            )
        # The dispatch checks use the public key and authenticated snapshots.
        key.unlink()
        previous = {name: os.environ.get(name) for name in env}
        try:
            os.environ.update(env)
            yield variants
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _check_version(gdn, variant, reference, synchronize):
    kernel = gdn.owner.fused_gdn_gating_kernel
    patch = packages.build("triton", SITE, variant)
    if patch.calls or gdn.owner.fused_gdn_gating_kernel is not kernel:
        raise RuntimeError("preflight altered the live GDN binding")
    patch.install()
    try:
        retired = gdn.owner.fused_gdn_gating_kernel[()]
        for _ in range(2):
            previous = patch.calls
            result = gdn.exercise()
            synchronize()
            if patch.calls != previous + 1 or not result.equal(reference):
                raise RuntimeError("GDN dispatch or numerical mismatch")
        stats = patch.stats()
        if (not stats["current"] or stats["capture_calls"] or stats["unidentified_jit_launches"]
                or not stats["probe_jit"] or sum(stats["jit"].values()) != patch.calls):
            raise RuntimeError("missing GDN JIT launch evidence")
    finally:
        patch.restore()
    if gdn.owner.fused_gdn_gating_kernel is not kernel or not patch.stats()["intact"]:
        raise RuntimeError("GDN binding was not restored")
    try:
        retired()
    except RuntimeError as exc:
        if "retired" not in str(exc):
            raise
    else:
        raise RuntimeError("old cached GDN launcher can still run")
    restored = gdn.exercise()
    synchronize()
    if patch.calls != stats["calls"] or not restored.equal(reference):
        raise RuntimeError("GDN rollback changed the result")
    return {name: stats[name] for name in ("variant", "digest", "calls", "jit", "probe_jit", "prepare_ms")}


def _compare(stages):
    identities = set()
    for label in ("initial", "helper", "config"):
        current = stages[label]
        evidence = {current["variant"], current["digest"], *current["probe_jit"], *current["jit"]}
        if not identities.isdisjoint(evidence):
            raise RuntimeError(f"{label} reused an earlier GDN identity")
        identities.update(evidence)
    for field in ("variant", "digest", "jit", "probe_jit"):
        if stages["initial"][field] != stages["repeat"][field]:
            raise RuntimeError(f"rebuilding the original GDN candidate changed {field}")


def _tune(gdn, synchronize, variants, rows, heads, raw_beta, emit):
    """Compare fixed tiles in interleaved batches outside graph capture."""
    if not 1 <= rows <= 4096 or not 1 <= heads <= 256:
        raise ValueError("expected 1-4096 rows and 1-256 heads")
    caller = gdn.owner.fused_gdn_gating_patch
    inputs = gdn._inputs(rows, heads)
    before = [value.clone() for value in inputs]
    baseline = caller(*inputs, output_raw_beta=raw_beta)
    synchronize()
    choices = ((16, "helper"), (32, "config"))
    patches = {tile: packages.build("triton", SITE, variants[label]) for tile, label in choices}
    samples = {16: [], 32: []}
    batch = 8
    for tile in (16, 32, 32, 16) * 3:
        patch = patches[tile]
        previous = patch.calls
        patch.install()
        try:
            for _ in range(3):
                caller(*inputs, output_raw_beta=raw_beta)
            synchronize()
            start = perf_counter_ns()
            for _ in range(batch):
                actual = caller(*inputs, output_raw_beta=raw_beta)
            synchronize()
            samples[tile].append((perf_counter_ns() - start) / (batch * 1000))
            stats = patch.stats()
            if patch.calls != previous + 3 + batch or not stats["current"] or stats["unidentified_jit_launches"]:
                raise RuntimeError("unexpected GDN tuning dispatch")
            if not all(a.equal(b) for a, b in zip(inputs, before)):
                raise RuntimeError("GDN tuning mutated input")
            if any(a.dtype != b.dtype or not a.equal(b) for a, b in zip(actual, baseline)):
                raise RuntimeError("GDN tuning changed output")
        finally:
            patch.restore()
    if not set(patches[16].stats()["jit"]).isdisjoint(patches[32].stats()["jit"]):
        raise RuntimeError("GDN tuning candidates reused a specialization")
    medians = {tile: median(values) for tile, values in samples.items()}
    chosen = min(medians, key=medians.get)
    grant = approved.resolve("triton", SITE, patches[chosen].variant)
    if emit is not None:
        with emit.open("xb") as file:
            file.write(grant.payload)
    return {"rows": rows, "heads": heads, "raw_beta": raw_beta, "batch": batch, "tile": chosen,
            "median_dispatch_us": medians, "dispatch_us": samples, "source_sha256": grant.digest}


def _run(gdn, synchronize, negative, *, tune=None):
    gdn.build("rows16")  # Initialize the device properties needed by the original launch policy.
    original = gdn.owner.fused_gdn_gating_kernel
    reference = gdn.exercise()
    synchronize()
    stages = {}
    rejected = {}
    report = {"scope": "synthetic_dispatch", "site": SITE, "versions": stages, "rejected": rejected}
    with _signed(negative) as variants:
        for label in ("initial", "helper", "config", "repeat"):
            variant = variants["initial" if label == "repeat" else label]
            stages[label] = _check_version(gdn, variant, reference, synchronize)
        _compare(stages)
        if negative:
            for label, failure, message in (
                ("bad_helper", NumericalMismatch, "mismatch"),
                ("bad_tile", ValueError, "offline GDN tile"),
                ("autotune", ValueError, "dynamic autotune"),
            ):
                try:
                    packages.build("triton", SITE, variants[label])
                except failure as exc:
                    if message not in str(exc):
                        raise
                    rejected[label] = str(exc)
                else:
                    raise RuntimeError(f"unacceptable candidate passed: {label}")
                restored = gdn.exercise()
                synchronize()
                if gdn.owner.fused_gdn_gating_kernel is not original or not restored.equal(reference):
                    raise RuntimeError(f"failed preflight modified GDN: {label}")
        if tune:
            report["offline_tuning"] = _tune(gdn, synchronize, variants, **tune)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative", action="store_true", help="try a wrong helper, invalid tile and dynamic tuning")
    parser.add_argument("--tune", action="store_true", help="compare synchronized dispatch batches for one input shape")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--raw-beta", action="store_true")
    parser.add_argument("--emit-tuned", type=Path, help="write the selected source to a new file for review")
    args = parser.parse_args()
    if args.emit_tuned and not args.tune:
        parser.error("--emit-tuned requires --tune")
    tune = dict(rows=args.rows, heads=args.heads, raw_beta=args.raw_beta, emit=args.emit_tuned) if args.tune else None
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend_hotreload.triton_variants import gdn

    with torch.inference_mode():
        result = _run(gdn, torch.npu.synchronize, args.negative, tune=tune)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

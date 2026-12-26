"""CPU checks of the native HC adapter. No fake module counts as a device run."""

from hashlib import sha256
import os
from pathlib import Path
import tempfile
from types import FunctionType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vllm_ascend_hotreload import triton_variants
from vllm_ascend_hotreload.live import hc_native as hc
from vllm_ascend_hotreload.triton_live import Launch

try:
    import torch
except ImportError:
    torch = None


class NativeCatalogTest(unittest.TestCase):
    def setUp(self):
        self.payload = b"\x7fELFmock extension"
        self.key = sha256(self.payload).hexdigest()
        hc.catalog.cache_clear()
        self.addCleanup(hc.catalog.cache_clear)
        images = patch.object(hc, "_resident", {})
        images.start()
        self.addCleanup(images.stop)

    def test_empty_duplicate_or_malformed_catalog(self):
        with patch.dict(os.environ, {"RSI_HC_NATIVE_CATALOG": ""}):
            self.assertEqual(hc.catalog(), {})
            with self.assertRaisesRegex(ValueError, "not pinned"):
                hc.prepare(hc.SITE, "hc256")
        field = "hc256=" + self.key
        for row in ("unknown=" + self.key, field + "," + field, field + ",hc512=" + self.key,
                    field.upper(), field[:-1], field + "0", "hc512=../../module", field + ","):
            hc.catalog.cache_clear()
            with patch.dict(os.environ, {"RSI_HC_NATIVE_CATALOG": row}):
                with self.assertRaisesRegex(ValueError, "catalog"):
                    hc.catalog()

    def test_wrong_site_abi_or_digest_never_reaches_loader(self):
        with self.assertRaisesRegex(ValueError, "site"):
            hc.prepare("qwen4.hc_gate_mix", self.key, payload=self.payload, abi="hc256")
        for payload, abi in ((b"other", "hc256"), (self.payload + b"changed", "hc256"),
                             (self.payload, "copy"), (self.payload, None), (None, "hc512")):
            with self.assertRaises(ValueError):
                hc.prepare(hc.SITE, self.key, payload=payload, abi=abi)
        self.assertFalse(hc._resident)

    def test_pinned_bytes_and_resident_abi_checked_on_every_lookup(self):
        mod = SimpleNamespace(abi=1, kind="hc_combine_final", tile=256, apply_into=Mock())
        hc._resident[self.key] = mod
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "RSI_HC_NATIVE_CATALOG": "hc256=" + self.key, "RSI_NATIVE_DIR": root,
        }):
            with self.assertRaisesRegex(ValueError, "not available"):
                hc.prepare(hc.SITE, "hc256")
            path = Path(root) / (self.key + ".so")
            path.write_bytes(self.payload)
            self.assertEqual(hc._resolve(hc.SITE, "hc256", None, None), (mod, "hc256", self.key))
            self.assertEqual(hc._resolve(hc.SITE, self.key, self.payload, "hc256"), (mod, "hc256", self.key))
            with self.assertRaisesRegex(ValueError, "ABI"):
                hc.prepare(hc.SITE, self.key, payload=self.payload, abi="hc512")
            path.write_bytes(self.payload + b"bad")
            with self.assertRaisesRegex(ValueError, "digest"):
                hc.prepare(hc.SITE, "hc256")
        mod.apply_into.assert_not_called()

    def test_rejects_new_images_instead_of_unloading_old_graphs(self):
        hc._resident.update({i: object() for i in range(hc._MAX_IMAGES)})
        with self.assertRaisesRegex(ValueError, "residency"):
            hc.prepare(hc.SITE, self.key, payload=self.payload, abi="hc512")
        self.assertEqual(len(hc._resident), hc._MAX_IMAGES)


class CpuCombine:
    def __init__(self, tile):
        self.tile = tile
        self.shapes = []

    def apply_into(self, x, block, weights, out):
        rows, channels, width = x.shape
        if (block.shape != (rows, width) or weights.shape != (rows, channels)
                or out.shape != x.shape or width % 8):
            raise ValueError("wrong geometry at the native ABI")
        for arg in (x, block, weights, out):
            if arg.dtype != torch.float32 or not arg.is_contiguous() or arg.data_ptr() % 32:
                raise ValueError("unaligned or non-contiguous native argument")
        self.shapes.append(tuple(x.shape))
        out.copy_(x + block[:, None, :] * weights[:, :, None])


def _dispatch(x, block, weights, channels):
    out = torch.empty_like(x)
    kernel[()](x, block, weights, out, x.stride(0), block.stride(0), weights.stride(0),  # noqa: F821
               out.stride(0), block.shape[0], GROUP_DIM=block.shape[1], HC_COUNT=channels,
               HAS_INJECTION=True, BLOCK_SIZE=512)
    return out


@unittest.skipIf(torch is None, "CPU Torch required")
class NativeLaunchTest(unittest.TestCase):
    def test_native_patch_uses_original_dispatch_and_separates_capture_from_probes(self):
        module = CpuCombine(512)
        owner = ModuleType("isolated_hc")
        owner.torch = torch
        old = owner.kernel = owner.alias = Mock(arg_names=("x",))

        def original(x, b, w, out, *args, **kwargs):
            data = x.float().view(x.shape[0], w.shape[1], -1) + b.float()[:, None, :] * w.float()[:, :, None]
            out.copy_(data.flatten(1))

        old.__getitem__ = Mock(return_value=original)
        dispatch = FunctionType(_dispatch.__code__, vars(owner))
        owner._hc_combine_final = owner._hc_combine_final_rowpair = dispatch
        target = Launch(owner, "kernel", "_hc_combine_final", ("x",), self.fail, outputs=(3,))

        def verify(reference, candidate, *args):
            self.assertTrue(candidate(*args).equal(reference(*args)))

        harness = SimpleNamespace(hc=owner, combine=lambda _: ([target], lambda _: None, lambda: True, []),
                                  _verify=verify, _input=lambda r, w, v: torch.full((r, w), v, dtype=torch.bfloat16))
        probe = hc._native_probe
        with (patch.object(triton_variants, "qwen4", harness, create=True),
              patch.object(hc, "_native_probe", lambda m: probe(m, "cpu")),
              patch.object(hc, "_resolve", return_value=(module, "hc512", "a" * 64))):
            candidate = hc.prepare(hc.SITE, "hc512")
        self.assertEqual(candidate.stats()["probe_launches"], {"kernel": 2})
        self.assertIs(owner.kernel, old)
        self.assertEqual(candidate.calls, 0)
        args = (torch.ones(3, 10), torch.ones(3, 5), torch.full((3, 2), -1.0), 2)
        baseline = dispatch(*args)
        candidate.install()
        self.assertIs(owner.kernel, owner.alias)
        self.assertTrue(dispatch(*args).equal(baseline))
        stats = candidate.stats()
        self.assertEqual((stats["calls"], stats["capture_calls"], stats["backend"]), (1, 1, "ascendc"))
        self.assertEqual((stats["native_digest"], stats["tile"]), ("a" * 64, 512))
        self.assertNotIn("jit", stats)
        self.assertEqual(module.shapes[-1], (3, 2, 8))
        candidate.restore()
        self.assertIs(owner.kernel, old)
        self.assertIs(owner.alias, old)
        self.assertTrue(dispatch(*args).equal(baseline))
        self.assertEqual(candidate.calls, 1)

    def case(self, rows, channels, width, valid, dtype, weighted=True, rowpair=False, stride_pad=3):
        def operand(r, w):
            backing = torch.arange(r * (w + stride_pad) + 1, dtype=torch.float32)
            return ((backing % 83 - 45) / 17).to(dtype)[1:].view(r, w + stride_pad)[:, :w]

        x = operand(rows, channels * width)
        block = operand(valid, width)
        weights = operand(rows, channels) if weighted else x
        before = [tensor.clone() for tensor in (x, block, weights)]
        backing = torch.full((rows, channels * width + 5), -73, dtype=dtype)
        out = backing[:, 2:-3]
        options = dict(GROUP_DIM=width, HC_COUNT=channels, HAS_INJECTION=weighted)
        strides = (x.stride(0), block.stride(0), weights.stride(0) if weighted else 0, out.stride(0))
        if rowpair:
            metadata = (rows, *strides)
            options.update(FULL_BLOCK=256, TAIL_BLOCK=8, enable_fp_fusion=False)
        else:
            metadata = (*strides, valid)
            options["BLOCK_SIZE"] = 512
        ref = x.float().view(rows, channels, width).clone()
        contribution = block.float()[:, None, :]
        if weighted:
            contribution = contribution * weights.float()[:valid, :, None]
        ref[:valid] += contribution
        module = CpuCombine(256)
        hc._launch(module, (), x, block, weights, out, *metadata, **options)
        self.assertEqual(module.shapes, [(rows, channels, (width + 7) // 8 * 8)])
        self.assertTrue(out.equal(ref.flatten(1).to(dtype)))
        self.assertTrue(backing[:, :2].eq(-73).all() and backing[:, -3:].eq(-73).all())
        self.assertTrue(all(a.equal(b) for a, b in zip(before, (x, block, weights))))

    def test_dynamic_channels_tile_boundaries_and_graph_padding(self):
        for width in (1, 7, 8, 9, 255, 256, 257, 511, 512, 513, 2048):
            with self.subTest(width=width):
                self.case(3, 5, width, 2, torch.bfloat16)
                self.case(2, 1, width, 0, torch.float16, weighted=False)
        self.case(17, 3, 259, 17, torch.bfloat16, rowpair=True)
        self.case(17, 2, 259, 17, torch.float16, rowpair=True, weighted=False)
        self.case(1, 9, 512, 1, torch.float32, stride_pad=0)

    def test_bf16_intermediate_must_not_round_before_add(self):
        x = torch.full((1, 1), -1.015625, dtype=torch.bfloat16)
        b = torch.full_like(x, 1.0078125)
        out = torch.empty_like(x)
        hc._launch(CpuCombine(512), (), x, b, b, out, 1, 1, 1, 1, 1,
                   GROUP_DIM=1, HC_COUNT=1, HAS_INJECTION=True, BLOCK_SIZE=512)
        self.assertEqual(out.item(), 2 ** -14)
        self.assertEqual((x + b * b).item(), 0.0)

    def test_geometry_stride_alias_and_dtype_reject_before_launch(self):
        x = torch.full((2, 24), 1.0)
        block = torch.full((2, 8), 2.0)
        weights = torch.full((2, 3), 3.0)
        out = torch.full_like(x, -73)
        module = CpuCombine(256)
        for overrides, error in (
            (dict(valid=-1), "geometry"), (dict(valid=3), "geometry"), (dict(width=0), "geometry"),
            (dict(width=1 << 26), "geometry"), (dict(width=7), "shape"),
            (dict(xs=23), "stride"), (dict(ys=25), "stride"), (dict(valid=1), "shape"),
            (dict(dst=x), "aliases"), (dict(dst=out.half()), "dtype"),
            (dict(w=weights.long()), "dtype"), (dict(w=weights.t()), "shape"),
        ):
            with self.subTest(overrides=tuple(overrides)), self.assertRaisesRegex(ValueError, error):
                hc._launch(module, (), x, block, overrides.get("w", weights), overrides.get("dst", out),
                           overrides.get("xs", 24), 8, 3, overrides.get("ys", 24), overrides.get("valid", 2),
                           GROUP_DIM=overrides.get("width", 8), HC_COUNT=3, HAS_INJECTION=True, BLOCK_SIZE=512)
        self.assertFalse(module.shapes)
        self.assertTrue(out.eq(-73).all())

    def test_fp32_probe_detects_copy_input_writes_and_sentinel_damage(self):
        for tile in hc.KINDS.values():
            module = CpuCombine(tile)
            hc._native_probe(module, "cpu")
            self.assertEqual(module.shapes, [(1, 3, 8), (2, 5, tile + 8), (17, 4, 2048)])
        for operation, error in (
            (lambda x, b, w, out: out.copy_(x), "arithmetic"),
            (lambda x, b, w, out: w.zero_(), "mutated"),
            (lambda x, b, w, out: out._base[0].zero_(), "sentinel"),
            (lambda x, b, w, out: out._base[-1].zero_(), "sentinel"),
        ):
            bad = SimpleNamespace(tile=256, apply_into=operation)
            with self.assertRaisesRegex((ValueError, hc.NumericalMismatch), error):
                hc._native_probe(bad, "cpu")

    def test_negative_suite_checks_native_error_and_storage(self):
        def reject(x, b, w, out):
            if x.dim() != 3 or x.numel() == 0 or x.shape[-1] % 8:
                raise RuntimeError("within the HC limit")
            if b.shape != (2, 8) or w.shape != (2, 3) or out.shape != x.shape:
                raise RuntimeError("Invalid HC block")
            if any(t.dtype != torch.float32 or not t.is_contiguous() or t.data_ptr() % 32 for t in (x, b, w, out)):
                raise RuntimeError("aligned contiguous FP32")
            if out.untyped_storage().data_ptr() in [t.untyped_storage().data_ptr() for t in (x, b, w)]:
                raise RuntimeError("HC output overlaps input")

        failures = hc._rejections(SimpleNamespace(apply_into=reject), "cpu")
        self.assertEqual(len(failures), 22)
        self.assertTrue({"partial_dma", "unaligned_out", "stride_weights", "out_is_block"} <= set(failures))

        def damage(x, b, w, out):
            out._base[0] += 1
            reject(x, b, w, out)

        for apply, error in ((Mock(), "accepted invalid"), (Mock(side_effect=RuntimeError("fault")), "unexpected"),
                             (damage, "guarded operand")):
            with self.assertRaisesRegex(RuntimeError, error):
                hc._rejections(SimpleNamespace(apply_into=apply), "cpu")

"""Exercise signed helper/config transitions with CPU Torch and a simulated JIT.

The helper function executes unchanged against Torch math. The main kernel and
its returned hash are simulated. Only the standalone NPU check tests Triton.
"""

from contextlib import ExitStack
from hashlib import sha256
from importlib import util
import linecache
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from examples.live import check_gdn_linked as check
from vllm_ascend_hotreload import triton_variants
from vllm_ascend_hotreload.live import approved, packages


class SimulatedJit:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def call(g, gates, scales, a, b, bias, rows, heads, beta, threshold, raw, tile, revision):
            if grid != ((rows + tile - 1) // tile, (heads + 7) // 8):
                raise AssertionError("wrong launch grid")
            helper = self.fn.__globals__["_softplus"]
            activation = helper.fn(a.float() + bias.float(), beta, threshold)
            g.copy_(-scales.float().exp() * activation)
            gates.copy_(b if raw else b.float().sigmoid())
            return SimpleNamespace(hash=f"simulated-{revision}-{tile}-{raw}")

        return call


class Original:
    arg_names = ("g beta_output A_log a b dt_bias seq_len NUM_HEADS NUM_BATCHES beta threshold "
                 "OUTPUT_RAW_BETA BLK_HEADS BLK_BATCHES ROW_ITER").split()

    def __getitem__(self, grid):
        def call(g, gates, scales, a, b, bias, length, heads, rows, beta, threshold, **options):
            z = a.float() + bias.float()
            soft = torch.where(beta * z <= threshold, (1 / beta) * torch.log(1 + torch.exp(beta * z)), z)
            g.copy_(-scales.float().exp() * soft)
            gates.copy_(b if options["OUTPUT_RAW_BETA"] else b.float().sigmoid())

        return call


def _registered(scales, a, b, bias, beta=1.0, threshold=20.0, output_raw_beta=False):
    rows, heads = a.shape
    g = torch.empty(1, rows, heads)
    gates = torch.empty_like(g, dtype=b.dtype)
    fused_gdn_gating_kernel[(1, 1)](  # noqa: F821 — defined on the simulated owner
        g, gates, scales, a, b, bias, 1, heads, rows, beta, threshold,
        OUTPUT_RAW_BETA=output_raw_beta, BLK_HEADS=8, BLK_BATCHES=64, ROW_ITER=1,
    )
    return g, gates


class SignedGatingTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(linecache.cache, {}))
        stack.enter_context(patch.object(packages, "_sources", type(packages._sources)()))
        stack.enter_context(patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True))

        def jit(fn=None, **kw):
            return SimulatedJit if fn is None else SimulatedJit(fn)

        triton = SimpleNamespace(
            jit=jit, cdiv=lambda x, y: (x + y - 1) // y, Config=dict,
            autotune=lambda **kw: lambda jit: SimpleNamespace(fn=jit),
        )
        tl = SimpleNamespace(constexpr=int, where=torch.where, log=torch.log, exp=torch.exp)
        owner = self.owner = ModuleType("vllm_ascend.ops.triton.fused_gdn_gating")
        owner.__file__ = __file__
        owner.torch = torch
        owner.fused_gdn_gating_kernel = Original()
        owner.fused_gdn_gating_patch = FunctionType(_registered.__code__, vars(owner), argdefs=_registered.__defaults__)
        path = Path(triton_variants.__file__).parent / "gdn.py"
        spec = util.spec_from_file_location(triton_variants.__name__ + "._test_gdn", path)
        self.gdn = util.module_from_spec(spec)
        stack.enter_context(patch.dict(sys.modules, {
            "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
            "vllm_ascend.ops.triton.triton_utils": SimpleNamespace(init_device_properties_triton=lambda: None),
            owner.__name__: owner, spec.name: self.gdn,
        }))
        stack.enter_context(patch.object(triton_variants, "gdn", self.gdn, create=True))
        spec.loader.exec_module(self.gdn)
        arange = torch.arange
        stack.enter_context(patch.object(torch, "arange", lambda *args, device=None, **kw: arange(*args, **kw)))

    def test_a5_signature_is_exact_and_native_constants_are_auditable(self):
        original = self.owner.fused_gdn_gating_kernel
        original.arg_names = [s for s in original.arg_names if s != "OUTPUT_RAW_BETA"]
        (target,), *_ = self.gdn.build("rows32")
        self.assertIs(target.resolve(), original)
        self.assertEqual(target.parent_constants, ("BLK_HEADS", "BLK_BATCHES"))
        original.arg_names[-1] = "other"
        with self.assertRaisesRegex(ValueError, "ABI"):
            self.gdn.build("rows32")

    def test_signed_versions_validate_install_and_restore(self):
        original = self.owner.fused_gdn_gating_kernel
        store = os.environ.get("RSI_LIVE_STORE")
        report = check._run(self.gdn, lambda: None, negative=True)
        self.assertEqual(set(report["rejected"]), {"bad_helper", "bad_tile", "autotune"})
        self.assertIs(self.owner.fused_gdn_gating_kernel, original)
        self.assertEqual(os.environ.get("RSI_LIVE_STORE"), store)
        for version in report["versions"].values():
            self.assertEqual(version["calls"], 2)
            self.assertEqual(sum(version["probe_jit"].values()), 5)
        versions = report["versions"]
        versions["helper"]["jit"] = versions["initial"]["jit"]
        with self.assertRaisesRegex(RuntimeError, "reused"):
            check._compare(versions)

    def test_helper_and_caller_are_rebuilt_in_one_signed_scope(self):
        with check._signed(False) as variants:
            first, second = [
                packages._module(approved.resolve("triton", check.SITE, variants[key]))
                for key in ("initial", "helper")
            ]
            self.assertIsNot(first._softplus, second._softplus)
            self.assertIsNot(first._gating, second._gating)
            self.assertIs(second._gating.fn.__globals__["_softplus"], second._softplus)
            self.assertNotEqual(first._dependencies(), second._dependencies())
            first._softplus = second._softplus
            with self.assertRaisesRegex(ValueError, "signed source"):
                first.build()
            linecache.cache.pop(second.__file__)
            with self.assertRaisesRegex(ValueError, "signed module"):
                second.build()

    def test_binding_refuses_helper_or_tile_drift_and_can_restore(self):
        with check._signed(False) as variants:
            candidate = packages._module(approved.resolve("triton", check.SITE, variants["helper"]))
            change = candidate.build()
            original = self.owner.fused_gdn_gating_kernel
            change.install()
            try:
                for name, value in (("_softplus", None), ("_gating", None), ("ROWS", 32)):
                    with patch.object(candidate, name, value), self.assertRaisesRegex(RuntimeError, "drift"):
                        self.gdn.exercise()
                self.assertEqual(change.calls, 0)
                self.gdn.exercise()
                self.assertEqual(change.calls, 1)
            finally:
                change.restore()
            self.assertIs(self.owner.fused_gdn_gating_kernel, original)

    def test_missing_compiler_identity_prevents_installation(self):
        with check._signed(False) as variants:
            original = self.owner.fused_gdn_gating_kernel
            get = SimulatedJit.__getitem__

            def no_identity(kernel, grid):
                def launch(*args):
                    get(kernel, grid)(*args)
                return launch

            with patch.object(SimulatedJit, "__getitem__", no_identity):
                with self.assertRaisesRegex(ValueError, "identity unavailable"):
                    packages.build("triton", check.SITE, variants["helper"])
            self.assertIs(self.owner.fused_gdn_gating_kernel, original)

    def test_offline_tuning_emits_the_exact_selected_source(self):
        with tempfile.TemporaryDirectory() as base, check._signed(False) as variants:
            dest = Path(base) / "selected.py"
            ticks = [0, 16000, 0, 8000, 0, 8000, 0, 16000] * 3
            with patch.object(check, "perf_counter_ns", side_effect=ticks):
                result = check._tune(self.gdn, lambda: None, variants, 17, 13, True, dest)
            self.assertEqual(result["tile"], 32)
            self.assertEqual(result["median_dispatch_us"], {16: 2.0, 32: 1.0})
            self.assertEqual(result["source_sha256"], variants["config"])
            self.assertEqual(sha256(dest.read_bytes()).hexdigest(), variants["config"])
            self.assertIsInstance(self.owner.fused_gdn_gating_kernel, Original)
            with self.assertRaises(FileExistsError):
                check._tune(self.gdn, lambda: None, variants, 17, 13, True, dest)
            with self.assertRaisesRegex(ValueError, "rows"):
                check._tune(self.gdn, lambda: None, variants, 4097, 13, True, None)

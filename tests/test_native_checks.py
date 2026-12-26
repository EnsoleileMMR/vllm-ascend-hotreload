"""CPU doubles exercise the benchmark gates only. Device checks require the real catalog."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from benchmarks import native_checks as bench
from vllm_ascend_hotreload.live import native


class CpuModule:
    abi = 2

    def __init__(self, name):
        self.kind, self.tile = native.KINDS[name]

    def apply_into(self, x, rhs, dst):
        if not 1 <= x.dim() <= 3 or x.numel() == 0 or x.numel() % self.tile:
            raise RuntimeError("Unsupported size")
        for value in (x, rhs, dst):
            if (value.shape != x.shape or value.dtype != torch.float32
                    or not value.is_contiguous() or value.data_ptr() % 32):
                raise RuntimeError("Expected aligned contiguous FP32")
        for src in (x, rhs):
            if src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr():
                raise RuntimeError("Output overlaps input")
        dst.copy_(x if self.kind == 1 else x + rhs)


def noop():
    pass


class NativeChecks(unittest.TestCase):
    def setUp(self):
        self.modules = {n: CpuModule(n) for n in native.KINDS}
        self.catalog = {n: str(i) * 64 for i, n in enumerate(native.KINDS)}
        for mock in (patch.object(native, "resolve", self.modules.__getitem__),
                     patch.object(native, "catalog", return_value=self.catalog)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_variants_and_bad_arguments(self):
        for name, mod in self.modules.items():
            with self.subTest(name=name):
                checked = bench._variant(mod, name, "cpu", noop)
                self.assertEqual(checked["tile"], mod.tile)
                self.assertEqual(checked["nonzero_add"], name == "add")
                self.assertIn("torch.bfloat16", checked["binding_dtypes"])
                self.assertTrue({"out_is_x", "out_is_rhs", "overlap", "unaligned_x", "unaligned_rhs",
                                 "unaligned_out", "rank4", "tail", "torch.float16"} <= set(checked["rejected"]))

    def test_nonzero_residual_detects_copy_disguised_as_add(self):
        add = self.modules["add"]
        with patch.object(add, "apply_into", side_effect=lambda left, right, dst: dst.copy_(left)):
            with self.assertRaisesRegex(RuntimeError, "incorrect result"):
                bench._operands(add, (512,), "cpu", noop)

    def test_guards_and_input_changes_are_not_ignored(self):
        for index, offset in ((0, 65), (1, 0), (2, -1), (2, 0)):
            expected, buffers = bench._buffers(1024, "cpu", bench.GUARD)

            def corrupt():
                buffers[index][offset] += 1

            with patch.object(bench, "_buffers", return_value=(expected, buffers)):
                with self.assertRaisesRegex(RuntimeError, "guard"):
                    bench._operands(self.modules["copy"], (1024,), "cpu", corrupt)

    def test_rejection_must_be_specific_and_fail_closed(self):
        mod = self.modules["copy"]
        with patch.object(mod, "apply_into", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "accepted invalid ABI input"):
                bench._rejections(mod, "cpu", noop)
        with patch.object(mod, "apply_into", side_effect=RuntimeError("device timeout")):
            with self.assertRaisesRegex(RuntimeError, "unexpected reason"):
                bench._rejections(mod, "cpu", noop)

    def test_repeat_detects_memory_drift_and_module_replacement(self):
        readings = iter((64, 64, 65, 64))
        measured = bench._repeat(self.modules, "cpu", noop, 3,
                                 lambda: {"allocated_bytes": next(readings)}, noop)
        self.assertEqual(measured["rounds"], 3)
        self.assertEqual(measured["drift"]["allocated_bytes"], 0)
        self.assertFalse(measured["stable_allocated"])
        with patch.object(native, "resolve", CpuModule):
            with self.assertRaisesRegex(RuntimeError, "resident native module changed"):
                bench._repeat(self.modules, "cpu", noop, 2, noop, noop)

    def test_incomplete_catalog_is_reported_without_loading_device(self):
        self.catalog.pop("add")
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", new_callable=io.StringIO):
            output = Path(directory) / "report.json"
            with patch("sys.argv", ["native_checks", "--output", str(output), "--rounds", "3"]):
                self.assertEqual(bench.main(), 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["ok"])
            self.assertEqual(report["stage"], "catalog")
            self.assertIn("approved", report["error"])

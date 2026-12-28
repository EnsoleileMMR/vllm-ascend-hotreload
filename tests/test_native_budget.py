"""Check native residency accounting with an in-process loader double."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vllm_ascend_hotreload.live import extensions, native


class NativeBudgetTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.module = SimpleNamespace(abi=2, kind=1, tile=1024, apply_into=Mock())
        self.loader = Mock(return_value=self.module)
        stack.enter_context(patch.dict(sys.modules, {
            "vllm_ascend_hotreload.artifacts": SimpleNamespace(load=self.loader),
        }))
        self.probe = stack.enter_context(patch.object(native, "_probe"))
        stack.enter_context(patch.object(native, "_resident", {}))
        stack.enter_context(patch.object(native, "_MAX_IMAGES", 2))
        self.data = b"\x7fELFtest"
        self.key = sha256(self.data).hexdigest()

    def load(self, data=None, abi="copy"):
        payload = self.data if data is None else data
        return native.materialize(abi, sha256(payload).hexdigest(), payload)

    def test_preflight_checks_all_names_and_poisoned_images_before_loading(self):
        artifacts = {"one": {"module": "rsi_a"}, "two": {"module": "rsi_b"}}
        pool = extensions.ImagePool()
        with patch.object(extensions, "_RESIDENT", pool), patch.object(
                extensions, "authenticate", return_value=SimpleNamespace(digest=self.key)):
            with self.assertRaisesRegex(ValueError, "conflicting"):
                extensions.preflight(artifacts)
            self.loader.assert_not_called()
            self.assertFalse(pool)
            self.loader.side_effect = ImportError("broken")
            with self.assertRaises(ImportError):
                extensions.load_image("rsi_a", self.key, self.data)
            with self.assertRaisesRegex(ValueError, "failed"):
                extensions.preflight({"one": artifacts["one"]})
            self.loader.assert_called_once()

    def test_shared_digest_cannot_change_module_identity(self):
        pool = extensions.ImagePool()
        extensions.load_image("rsi_a", self.key, self.data, cache=pool)
        with self.assertRaisesRegex(ValueError, "module"):
            extensions.load_image("rsi_b", self.key, self.data, cache=pool)
        self.assertIs(extensions.load_image("rsi_a", self.key, self.data, cache=pool), self.module)
        self.loader.assert_called_once()

    def test_unknown_abi_or_bad_bytes_do_not_spend_slots(self):
        with self.assertRaisesRegex(ValueError, "ABI"):
            self.load(abi="unknown")
        for data in (b"mismatch", bytearray(self.data), None):
            with self.assertRaisesRegex(ValueError, "digest"):
                native.materialize("copy", self.key, data)
        self.assertFalse(native._resident)
        self.loader.assert_not_called()

    def test_shared_image_accounting_includes_failed_imports_without_retry(self):
        bad = b"\x7fELFbroken"
        key = sha256(bad).hexdigest()
        with patch.object(extensions, "_RESIDENT", extensions.ImagePool()), \
                patch.object(extensions, "_TENSORS", extensions.ImagePool()), \
                patch.object(native, "_resident", extensions._TENSORS):
            self.loader.side_effect = [self.module, ImportError("broken")]
            self.load()
            self.load()
            with self.assertRaises(ImportError):
                extensions.load_image("rsi_ops", key, bad)
            with self.assertRaisesRegex(ValueError, "failed"):
                extensions.load_image("rsi_ops", key, bad)
            self.assertEqual(self.loader.call_count, 2)
            self.assertEqual(extensions.residency(), {
                "resident_extensions": 2, "resident_image_bytes": len(self.data) + len(bad),
                "failed_extensions": 1,
                "active_extensions": 0, "staged_extensions": 0, "rollback_extensions": 0,
                "unclaimed_extensions": 1, "extension_slots_free": extensions._LIMIT - 1,
            })
            state = extensions.residency(SimpleNamespace(digest=self.key))
            self.assertEqual((state["active_extensions"], state["unclaimed_extensions"]), (1, 0))

    def test_reserves_before_loading_and_keeps_failed_imports_in_budget(self):
        def fail(name, path):
            digest = sha256(path.read_bytes()).hexdigest()
            self.assertIsNone(native._resident[digest])
            self.assertEqual(name, "live_" + digest + ".rsi_tensor")
            raise ImportError("test load failed")

        self.loader.side_effect = fail
        for payload in (b"first", b"second"):
            with self.assertRaisesRegex(ImportError, "load failed"):
                self.load(payload)
            with self.assertRaisesRegex(ValueError, "failed"):
                self.load(payload)
        with self.assertRaisesRegex(ValueError, "residency"):
            self.load(b"third")
        self.assertEqual(self.loader.call_count, 2)
        self.probe.assert_not_called()

    def test_abi_and_arithmetic_failures_never_return_a_module(self):
        self.loader.side_effect = [SimpleNamespace(abi=3), self.module]
        with self.assertRaisesRegex(ValueError, "unexpected native ABI"):
            self.load(b"bad ABI")
        self.probe.side_effect = RuntimeError("test arithmetic failure")
        with self.assertRaisesRegex(RuntimeError, "arithmetic"):
            self.load(b"bad arithmetic")
        for data in (b"bad ABI", b"bad arithmetic"):
            with self.assertRaisesRegex(ValueError, "failed"):
                self.load(data)
        self.probe.assert_called_once_with(self.module)
        self.assertEqual(self.loader.call_count, 2)
        self.assertEqual(list(native._resident.values()), [None, None])

    def test_concurrent_valid_image_once_and_wrong_abi_cannot_reuse_it(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            images = list(pool.map(self.load, [self.data] * 8))
        self.assertTrue(all(m is self.module for m in images))
        with self.assertRaisesRegex(ValueError, "unexpected native ABI"):
            self.load(abi="copy_small")
        self.assertIs(self.load(), self.module)
        self.assertEqual(native._resident, {self.key: self.module})
        self.loader.assert_called_once()
        self.probe.assert_called_once_with(self.module)

"""Isolated probe control flow. Real loader hashes are checked in the image tests."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from vllm_ascend_hotreload.live import triton_programs as probe


class LoaderContract(unittest.TestCase):
    def enter(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def setUp(self):
        class Kernel:
            def _init_handles_impl(self):
                pass

        class Jit:
            def create_binder(self):
                pass

        class Utils:
            __module__ = "triton.backends.ascend.driver"

            def get_so_path(self):
                return "/test/backend.so"

            def load_binary(self, *args):
                raise AssertionError("probing must not load a program")

        self.kernel = Kernel
        self.utils = Utils()
        self.active = NS(utils=self.utils)
        self.modules = {
            "triton.backends.ascend.block_batching": NS(BatchKernel=type("Batch", (), {})),
            "triton.compiler": NS(compile=Mock()),
            "triton.compiler.compiler": NS(CompiledKernel=Kernel),
            "triton.runtime": NS(driver=NS(active=self.active)),
            "triton.runtime.jit": NS(JITFunction=Jit),
        }
        self.enter(patch.dict(sys.modules, self.modules))
        self.enter(patch.object(probe.inspect, "getfile", return_value="/test/driver.py"))
        self.enter(patch.object(probe.inspect, "getsource", side_effect=lambda fn: fn.__name__))
        self.symbols = b"aclrtBinaryLoadFromData\x00"
        self.enter(patch.object(probe.Path, "read_bytes", autospec=True,
                                side_effect=lambda p: b"source" if p.suffix == ".cpp" else self.symbols))
        self.digests = {
            b"source": "8504b5c85366696aa2d7df62a156547c3f6af211e6ebed63752b0ab665406c95",
            b"create_binder": "8a8ee96ac783bebd1da296ccc6f90a45fffdd092f9eb48d4f118a1f55edb0800",
            b"_init_handles_impl": "f8783a78046c77a4890456bb5f771ec5212388c5dd99fef6148e5fc909245048",
        }
        self.enter(patch.object(probe, "sha256", side_effect=lambda b: NS(hexdigest=lambda: self.digests[b])))

    def test_discovery_has_no_version_gate_or_stale_driver(self):
        with patch("importlib.metadata.version", side_effect=AssertionError("metadata is not a capability")):
            self.assertIs(probe._backend()[5], self.utils)
            self.active.utils = type(self.utils)()
            self.assertIs(probe._backend()[5], self.active.utils)
            self.active.utils.unload_module = Mock()
            self.assertIsNone(probe._backend())

    def test_each_digest_and_binary_contract_is_required(self):
        for key in self.digests:
            with self.subTest(key=key), patch.dict(self.digests, {key: "changed"}):
                self.assertIsNone(probe._backend())
        self.symbols += b"aclrtBinaryUnLoad\x00"
        self.assertIsNone(probe._backend())
        self.symbols = b"other_backend\x00"
        self.assertIsNone(probe._backend())

    def test_missing_and_foreign_interfaces_are_borrowed(self):
        with patch.dict(sys.modules, {"triton.compiler.compiler": None}):
            self.assertIsNone(probe._backend())
        with patch.object(self.kernel, "__del__", Mock(), create=True):
            self.assertIsNone(probe._backend())
        with patch.object(self.utils, "get_so_path", side_effect=KeyError("driver pending")):
            self.assertIsNone(probe._backend())
        self.assertIsNotNone(probe._backend())
        del self.kernel._init_handles_impl
        self.assertIsNone(probe._backend())

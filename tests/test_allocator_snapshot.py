"""Management-only NPU allocator snapshots. No device or torch import required."""
import gc
from types import SimpleNamespace
import unittest
import weakref

from vllm_ascend_hotreload.live.worker import _allocator


class Stats(dict):
    pass


class AllocatorSnapshot(unittest.TestCase):
    def test_one_read_per_call_and_no_ownership(self):
        refs = []

        def nested():
            stats = Stats(allocated_bytes={"all": {"current": len(refs), "peak": 128}},
                          reserved_bytes={"all": {"current": 256, "peak": 512}})
            refs.append(weakref.ref(stats))
            return stats

        npu = SimpleNamespace(memory_stats_as_nested_dict=nested)
        if gc.isenabled():
            self.addCleanup(gc.enable)
            gc.disable()
        rows = [_allocator(npu, peak_reserved=bool(i % 2)) for i in range(100)]
        self.assertEqual(len(refs), 100)
        self.assertTrue(all(ref() is None for ref in refs))
        for i, row in enumerate(rows):
            expected = {"allocated": i, "reserved": 256, "peak": 128}
            if i % 2:
                expected["peak_reserved"] = 512
            self.assertEqual(row, expected)

    def test_fallback_returns_one_complete_set(self):
        npu = SimpleNamespace(memory_allocated=lambda: 3, memory_reserved=lambda: 6,
                              max_memory_allocated=lambda: 4, max_memory_reserved=lambda: 7)
        self.assertEqual(_allocator(npu), {"allocated": 3, "reserved": 6, "peak": 4})
        for stats in (None, {}, {"allocated_bytes": {"all": {"current": 9, "peak": 12}},
                                 "reserved_bytes": {"all": {"current": 13}}},
                      {"allocated_bytes": {"all": {"current": True, "peak": 12}},
                       "reserved_bytes": {"all": {"current": 13, "peak": 20}}}):
            npu.memory_stats_as_nested_dict = lambda data=stats: data
            self.assertEqual(_allocator(npu, peak_reserved=True),
                             {"allocated": 3, "reserved": 6, "peak": 4, "peak_reserved": 7})

    def test_backend_failure_must_surface(self):
        def fail():
            raise RuntimeError("allocator unavailable")

        with self.assertRaisesRegex(RuntimeError, "allocator unavailable"):
            _allocator(SimpleNamespace(memory_stats_as_nested_dict=fail))


if __name__ == "__main__":
    unittest.main()

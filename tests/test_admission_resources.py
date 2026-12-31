"""Candidate admission and saved-dispatch checks without an accelerator."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tests.test_device_programs import Driver, package
from tests import test_saved_programs as fixtures
from tests.test_saved_programs import Jit, Program
from vllm_ascend_hotreload.live import extensions, programs, resource_budget as budget, saved_programs


class NativeAdmission(unittest.TestCase):
    def test_charge_each_package_once_even_with_shared_device_bytes(self):
        rows, payloads = {}, {}
        for name, tile in (("a", 32), ("alias", 32), ("b", 64)):
            rows[name], payloads[name] = package(tile=tile)
        with patch.object(extensions, "authenticate", side_effect=lambda s, r: NS(payload=payloads[s])), \
                patch.object(extensions, "_admit") as admit, patch.object(extensions, "_RESIDENT", {}):
            extensions.preflight(rows)
        registry = programs.Registry(Driver())
        with registry.prepare(NS(tx=None, pending=None)):
            for row in rows.values():
                programs.preparing().bind(None, row, b"program")
        self.assertEqual(registry.opened, {"native": 2})
        self.assertEqual(registry.closed, registry.opened)
        self.assertEqual(admit.call_args.kwargs["device_bytes"], 2 * len(b"program"))
        self.assertEqual(len(admit.call_args.args[0]), 1)

    def test_parent_and_leaf_limits_both_constrain_ram(self):
        for group, base, limit, used in (("0::", "", "memory.max", "memory.current"),
                                         ("6:memory:", "memory/", "memory.limit_in_bytes",
                                          "memory.usage_in_bytes")):
            files = {"/proc/meminfo": "MemAvailable: 12345 kB",
                     "/proc/self/cgroup": group + "/pod/rank0"}
            for suffix, ceiling, held in (("", 1200, 100), ("pod/", 1000, 990), ("pod/rank0/", 800, 700)):
                root = "/sys/fs/cgroup/" + base + suffix
                files[root + limit] = str(ceiling)
                files[root + used] = str(held)
            with patch.object(Path, "read_text", lambda p: files[p.as_posix()]), \
                    patch.object(Path, "is_file", lambda p: p.as_posix() in files):
                self.assertEqual(budget._host_headroom(), 10)

    def test_retained_pressure_recovers_without_pinning_previous_objects(self):
        state = dict(pending={}, pending_code_bytes=0, pending_unknown=0)
        memory = dict(extension_slots_free=10, rss_kb=10, reserved=100)
        npu = NS(mem_get_info=Mock())
        with patch.dict(os.environ), patch.object(budget, "_host_headroom") as host:
            os.environ.pop("RSI_LIVE_MIN_FREE_MIB", None)
            budget.inspect_budget(state, memory, 0, npu)
            host.assert_not_called()
            memory["resident_extensions"] = 1
            host.side_effect = [255 * budget.MIB, 257 * budget.MIB]
            with patch.object(Path, "read_text", return_value="Pss: 8 kB\nPss_Anon: 3 kB"):
                low = budget.inspect_budget(state, memory, 0, npu)
            self.assertEqual(low["usage"]["pss_kb"], 8)
            self.assertEqual(low["blocked"], ["free_ram"])
            memory.update(rss_kb=12, reserved=128)
            high = budget.inspect_budget(state, memory, 0, npu, previous=low["usage"])
            self.assertFalse(high["blocked"])
            self.assertNotIn("pss_kb", high["usage"])
            npu.mem_get_info.assert_not_called()
            report = budget.summarize([dict(rank=1, budget=low), dict(rank=2, budget=high)])
            self.assertEqual(report["min_host_available_bytes"], 255 * budget.MIB)
            self.assertEqual(report["blocked"][0]["rank"], 1)
            self.assertEqual(report["worst_change_since_admission"],
                             {"rss_kb": 2, "reserved": 28, "host_available_bytes": 2 * budget.MIB})


class DispatchIndex(unittest.TestCase):
    def setUp(self):
        fixtures.Stored.setUp(self)

    def test_shape_table_uses_one_preparation_index_and_checks_aliases(self):
        cache, keys, *_ = self.old.device_caches[0]
        self.holder.other = cache["two"] = Program(self.old)
        keys[((2,), "{'debug': False}")] = "two"
        sys.modules["triton.runtime.jit"].compute_cache_key = lambda index, spec, opts: "two" if spec else "key"
        with patch.object(saved_programs, "_specializations", wraps=saved_programs._specializations) as index:
            saved = saved_programs.SavedPrograms(self.recipe, self.sites, self.link)
            self.assertEqual(len(saved.reverse), 2)
            index.assert_called_once()
        keys[((3,), "{}")] = "two"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            saved_programs._rebuild(self.holder.other, self.old, Jit())

    def test_rejects_stale_specialization_before_compile(self):
        indices = {}
        saved_programs._rebuild(self.holder.slot, self.old, self.new, indices)
        self.old.device_caches[0][0]["key"] = Program(self.old)
        with self.assertRaisesRegex(ValueError, "changed during preparation"):
            saved_programs._rebuild(self.holder.slot, self.old, Jit(), indices)

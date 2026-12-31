"""Lifecycle tests with no torch import, driver, compiler or NPU required."""
import importlib.util
import json
import os
import sys
import unittest
import weakref
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend_hotreload.live import approved, bundle, cold_program, extensions, programs, triton_programs
from vllm_ascend_hotreload.live.worker import Participant
from vllm_ascend_hotreload.managed import boot, quick, restart
from vllm_ascend_hotreload.managed import extensions as catalog
from vllm_ascend_hotreload.managed.native_build import NativeBuilder
from vllm_ascend_hotreload.managed.planner import Rejected

HOST = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(46)


def package(code=b"program", tile=256, host=HOST):
    return bundle.pack(host, code, symbol="example", blocks=16, abi=1, tile=tile,
                       kind="test", module="rsi_example", entry="apply_into")


class Driver:
    def __init__(self):
        self.current = (11, 0, 1)
        self.events = []
        self.next = 40
        self.address = 0x1000

    def context(self):
        return self.current

    def load(self, binary):
        self.next += 1
        self.events.append(("load", self.next))
        return self.next

    def location(self, handle):
        return self.address + handle, 8192

    def lookup(self, handle, name):
        return handle * 2

    def synchronize(self):
        self.events.append("drain")

    def unload(self, handle):
        self.events.append(("close", handle))


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.registry = programs.Registry(self.driver)

    def revision(self, code=b"program"):
        worker = SimpleNamespace(pending=None, tx=None)
        with self.registry.prepare(worker):
            owner = programs.preparing()
            entry = owner.bind(lambda *a: a, package(code)[0], code)
            worker.tx = "tx"
            worker.pending = SimpleNamespace(installed=False)
        self.assertIsNone(programs.preparing())
        return worker.pending, entry

    def test_retired_alias_and_queue_fence(self):
        patch, entry = self.revision()
        self.assertEqual(entry(1), (82, 16, 1))
        self.registry.retire(patch, [patch])
        self.assertEqual(entry(1), (82, 16, 1))
        self.registry.retire(patch, [])
        self.registry.retire(patch, [])
        self.assertEqual(self.driver.events, [("load", 41), "drain", ("close", 41)])
        with self.assertRaisesRegex(RuntimeError, "retired"):
            entry(1)

    def test_shared_import_deduplicates_only_in_one_preparation(self):
        first, a = self.revision()
        b = first._programs.bind(lambda *a: a, package()[0], b"program")
        second, c = self.revision()
        self.assertIs(a.program, b.program)
        self.assertIsNot(a.program, c.program)
        self.assertEqual(a.program.digest, c.program.digest)
        self.assertEqual(self.registry.opened, {"native": 2})
        self.registry.retire(second, [first])
        self.assertEqual(a(1), b(1))
        with self.assertRaises(RuntimeError):
            c(1)

    def test_reuse_address_does_not_reuse_lifetime(self):
        first, a = self.revision()
        self.registry.retire(first, [])
        self.driver.next = 40
        second, b = self.revision()
        self.assertEqual(a.program.location, b.program.location)
        self.assertNotEqual(a.program.sequence, b.program.sequence)
        self.registry.retire(first, [])
        self.assertEqual(self.registry.report(second, [], None)["live"], {"native": 1})

    def test_partial_graph_rebuild_blocks_retirement_until_verified_restore(self):
        a, fa = self.revision()
        b, fb = self.revision(b"new")
        with self.registry.capture([a]):
            pass
        with self.assertRaisesRegex(RuntimeError, "partial"), self.registry.capture([a, b]):
            raise RuntimeError("partial capture")
        self.assertEqual(self.registry.report(b, [a], None)["graph_pinned"], 2)
        with self.assertRaisesRegex(RuntimeError, "graph"):
            self.registry.retire(b, [a])
        self.assertEqual(fb(1)[0], 84)
        with self.registry.capture([a]):
            pass
        self.registry.retire(b, [a])
        self.assertEqual(fa(1)[0], 82)
        state = self.registry.report(a, [], None)
        self.assertEqual(state["live"], {"native": 1})
        self.assertEqual(state["bindings"][0]["graph"], 3)
        self.assertEqual(state["graph_pinned"], 1)
        self.assertNotIn("handle", json.dumps(state))

    def test_installed_binding_blocks_unload(self):
        a, _ = self.revision()
        a.installed = True
        with self.assertRaisesRegex(RuntimeError, "binding"):
            self.registry.retire(a, [])
        self.assertFalse(self.registry.closed)

    def test_partial_prepare_cleans_up_all_owned_handles(self):
        worker = SimpleNamespace(pending=None, tx=None)
        with self.assertRaisesRegex(RuntimeError, "missing"), self.registry.prepare(worker):
            programs.preparing().bind(None, package()[0], b"program")
            self.driver.lookup = Mock(side_effect=RuntimeError("missing symbol"))
            programs.preparing().bind(None, package(b"B")[0], b"B")
        self.assertIsNone(programs.preparing())
        self.assertEqual(self.registry.opened, self.registry.closed)
        self.assertEqual(self.registry.closed["native"], 2)
        self.assertEqual(self.driver.events.count("drain"), 1)

    def test_context_change_and_handle_drift(self):
        a, entry = self.revision()
        self.driver.current = (11, 1, 2)
        self.registry.retire(a, [])
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"different_context": 1})
        with self.assertRaisesRegex(RuntimeError, "retired"):
            entry()
        self.driver.current = (11, 0, 1)
        self.driver.address += 1
        self.registry.collect()
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"identity_changed": 1})
        self.driver.address -= 1
        self.registry.collect()
        self.assertFalse(self.registry.closed)

    def test_queue_must_be_drained_before_unload(self):
        a, _ = self.revision()
        with patch.object(self.driver, "synchronize", side_effect=RuntimeError):
            self.registry.retire(a, [])
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"queue_not_drained": 1})
        self.assertFalse(self.registry.closed)
        self.registry.collect()
        self.assertEqual(self.registry.closed["native"], 1)

    def test_no_retry_of_ambiguous_unload(self):
        a, _ = self.revision()
        self.driver.unload = Mock(side_effect=RuntimeError)
        self.registry.retire(a, [])
        self.registry.collect()
        self.driver.unload.assert_called_once()
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"unload_failed": 1})

    def test_compiled_reference_defers_reclamation(self):
        class Compiled:
            module = 131
            kernel = b"image"

        compiled = Compiled()
        rev = programs.Revision(self.registry)
        rev.take_jit(compiled, weakref.ref(compiled), self.driver.context())
        self.registry.retire(SimpleNamespace(_programs=rev), [])
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"triton_reference": 1})
        del compiled
        self.registry.collect()
        self.assertEqual(self.registry.closed, {"triton": 1})

    def test_foreign_triton_uses_original_cache(self):
        worker = SimpleNamespace(pending=None, tx=None)
        jit = SimpleNamespace(device_caches={0: "framework"})
        with patch.object(triton_programs, "_backend", return_value=None), self.registry.prepare(worker):
            self.assertFalse(triton_programs.attach(jit))
        self.assertEqual(jit.device_caches, {0: "framework"})
        self.assertEqual(self.registry.borrowed, {"unverified_backend": 1})
        self.assertFalse(self.driver.events)

    def test_worker_abort_restores_graph_before_unloading_even_without_coordinator_hint(self):
        candidate, _ = self.revision()
        candidate.restore = Mock()
        worker = Participant.__new__(Participant)
        worker._init_code()
        worker.programs = self.registry
        worker.pending = worker.active = candidate
        worker.stage, worker.tx = "building", "id"
        worker.plan = SimpleNamespace(recapture=True)
        worker.old_capture_hits, worker.old_recordings = 0, None
        worker.status = dict
        worker.graphs = SimpleNamespace(rebuilds=0, snapshot=lambda: {
            "ready": True, "pending_retirements": 0, "opaque_graph_handles": 0})
        worker._restore_graph = lambda: None
        with self.registry.capture([candidate]):
            pass
        with self.assertRaisesRegex(RuntimeError, "verified graph transition"):
            worker.transition("abort", {"tx": "id"})
        self.assertIn(candidate._programs, self.registry.pinned)
        self.assertFalse(self.registry.closed)

        def restore():
            worker.graphs.rebuilds += 1
            self.driver.events.append("restore")
        worker._restore_graph = restore
        worker.transition("abort", {"tx": "id"})
        self.assertEqual(self.driver.events[-3:], ["restore", "drain", ("close", 41)])
        self.assertIsNone(worker.pending)

    def test_cli_distinguishes_retiring_an_addition_from_a_startup_edit(self):
        source = {"changes": [{"symbol": "m.caller", "operation": "modify"}], "launches": [],
                  "withdrawn": ["m.experimental_kernel"], "dependencies": {}}
        result = quick.compact({"code": "PLANNED", "source": source})
        self.assertEqual(result["changed"], ["m.caller"])
        self.assertEqual(result["withdrawn"], ["m.experimental_kernel"])

    def test_cli_uses_post_trial_counters(self):
        a, _ = self.revision()
        candidate = self.registry.report(a, [], None)
        self.registry.retire(a, [])
        result = self.registry.report(None, [], None)
        view = quick.compact({"code": "TRIAL_RESTORED", "evidence": {
            "workers": [{"programs": candidate}], "restoration": {"workers": [{"programs": result}]}}})
        self.assertEqual(view["device_programs"]["closed"], {"native": 1})
        self.assertEqual(view["device_programs"]["active"], 0)


class SplitBuild(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.catalog = self.root / "builds"
        self.catalog.mkdir(mode=0o700)
        self.workspace = SimpleNamespace(native_root=self.catalog)
        self.row, self.payload = package()
        for suffix, data in ((".hrp", self.payload), (".json", json.dumps(self.row).encode())):
            path = self.catalog / (self.row["sha256"] + suffix)
            path.write_bytes(data)
            path.chmod(0o600)

    def test_manifest_grid_and_symbol_are_bound_to_approved_payload(self):
        row = catalog.parse(json.dumps(self.row).encode())
        self.assertEqual(bundle.unpack(self.payload, row), (HOST, b"program"))
        for values in ({"blocks": 17}, {"symbol": "different"}, {"binary_sha256": "a" * 64},
                       {"host_sha256": "b" * 64}):
            altered = dict(row, program={**row["program"], **values})
            with self.assertRaisesRegex(ValueError, "binding"):
                bundle.unpack(self.payload, altered)
        with self.assertRaisesRegex(ValueError, "binding"):
            bundle.unpack(self.payload, dict(row, tile=512))
        for data in (self.payload[:-7], b"bad", HOST, b"x" + self.payload[1:], self.payload + b"x"):
            with self.assertRaises(ValueError):
                bundle.unpack(data, row)
        approved._check_entry("native", self.payload, bundle.ABI)
        with self.assertRaisesRegex(ValueError, "ELF64"):
            approved._check_entry("native", self.payload, "extension-v1")

    def test_invalid_descriptors_rejected_at_ingress(self):
        for values in ({"blocks": True}, {"blocks": 0}, {"blocks": 65536}, {"symbol": "a/b"},
                       {"binary_sha256": "xyz"}, {"magic": 1}):
            altered = dict(self.row, program={**self.row["program"], **values})
            with self.assertRaises(Rejected):
                catalog.parse(json.dumps(altered).encode())
        altered = {k: v for k, v in self.row.items() if k != "entry"}
        with self.assertRaises(Rejected):
            catalog.parse(json.dumps(dict(altered, entries=["apply_into"])).encode())

    def test_build_freezes_both_segments_and_validates_the_cache(self):
        inputs = {"csrc/device.asc": sha256(b"input").hexdigest()}
        stage = self.root / "stage"
        stage.mkdir(mode=0o700)
        rows = NativeBuilder._read_images(self.catalog, inputs, stage)
        self.assertEqual(rows, NativeBuilder._read_images(stage, inputs))
        self.assertEqual(catalog.checked_image(self.workspace, rows[0], build_root=stage), self.payload)
        path = next(stage.glob("*.hrp"))
        path.write_bytes(self.payload[:-1] + b"!")
        with self.assertRaises(Rejected):
            NativeBuilder._read_images(stage, inputs)
        with self.assertRaises(Rejected):
            catalog.checked_image(self.workspace, rows[0], build_root=stage)

    def test_many_programs_claim_one_host_slot_but_legacy_host_budget_is_observed(self):
        grants, rows = {}, {}
        for i in range(18):
            symbol = "test" + str(i)
            row, payload = package(bytes([i + 1]), (i + 1) * 32)
            rows[symbol] = row
            grants[symbol] = SimpleNamespace(digest=row["sha256"], payload=payload)
        pool = extensions.ImagePool()
        pool.update({str(i): object() for i in range(7)})
        with patch.object(extensions, "_RESIDENT", pool), patch.object(
                extensions, "authenticate", side_effect=lambda name, _: grants[name]):
            extensions.preflight(rows)
            self.assertEqual(len(pool), 7)
            pool["eighth"] = object()
            with self.assertRaisesRegex(ValueError, "budget"):
                extensions.preflight(rows)
            self.assertEqual(len(pool), 8)

    def test_cannot_run_outside_worker_preparation(self):
        grant = SimpleNamespace(abi=bundle.ABI, payload=self.payload)
        with (patch.object(extensions, "authenticate", return_value=grant),
              self.assertRaisesRegex(ValueError, "preparation")):
            extensions.prepare("test", self.row)

    @unittest.skipUnless(os.name == "posix", "cold overlay uses symlinks")
    def test_cold_reference_uses_frozen_program_and_checks_both_files(self):
        installed = self.root / "installed"
        installed.mkdir()
        (installed / "test.py").write_bytes(b"pass")
        snapshot = restart.Snapshot("tree", (
            restart.File("hr-ops/rsi_example.json", b"", json.dumps(self.row).encode(), "add"),
            restart.File("vllm_ascend/test.py", b"pass", b"pass\n")))
        env = {boot.MANAGED: str(self.root)}
        boot.enroll(env, snapshot)
        with patch.object(restart, "_locate", return_value=installed):
            dest = restart.materialize(snapshot, self.root / "cold", workspace=self.workspace)
        spec = importlib.util.spec_from_file_location("rsi_example", dest / "rsi_example.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertIs(cold_program.check(mod, self.row), mod.apply_into)
        self.assertIsNone(mod.apply_into.binding)
        with patch.dict(os.environ, env), patch.dict(sys.modules, {"rsi_example": mod}):
            self.assertEqual(boot.inspect_worker()["modules"]["rsi_example"], "loaded")
            (dest / "rsi_example.hrp").write_bytes(b"drift")
            self.assertEqual(boot.inspect_worker()["modules"]["rsi_example"], "changed_file")
            with self.assertRaises(ValueError):
                mod.apply_into()

"""Emulate only the audited cold-path interfaces. Never import a real accelerator."""
import sys
import unittest
from collections import defaultdict
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_device_programs import Driver
from vllm_ascend_hotreload.live import programs, transaction, triton_programs


class Jit:
    def __init__(self):
        self.device_caches = defaultdict(self.create_binder)
        def add():
            pass
        add.__code__ = add.__code__.replace(co_filename="<ascend-hr-test.py>")
        self.fn = add

    def create_binder(self):
        self.compile = compile_kernel
        return {}, {}, None, None, None

    def run(self):
        pass


class Compiled:
    def __init__(self, jit, name, hook=False):
        self.src = SimpleNamespace(fn=jit)
        self._load_hook_started = hook
        self._initialization_started = False
        self.hash = name
        self.kernel = name.encode()
        self.function = self.module = None


class Batch:
    def __init__(self, main, alternate):
        self.baseline = main
        self.candidate = alternate


def compile_kernel(spec):
    return spec


class Utils:
    def load_binary(self):
        pass


class PrivateJit(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.registry = programs.Registry(self.driver)
        utils = Utils()
        self.worker = SimpleNamespace(tx="a", pending=SimpleNamespace(installed=False))
        self.jit = Jit()
        self.runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=utils)))

        def init(k):
            k.module = self.driver.load(k.kernel)
            k.function = k.module + 100

        backend = (Jit, Compiled, Batch, compile_kernel, init, utils, Utils.load_binary)
        p = patch.object(triton_programs, "_backend", return_value=backend)
        p.start()
        self.addCleanup(p.stop)
        p = patch.dict(sys.modules, {"triton.runtime": self.runtime})
        p.start()
        self.addCleanup(p.stop)

    def attach(self):
        with self.registry.prepare(self.worker):
            self.assertTrue(triton_programs.attach(self.jit))
        self.revision = self.worker.pending._programs
        self.jit.device_caches[0]

    def release(self):
        self.registry.retire(self.worker.pending, [])

    def test_two_independent_variants_track_actual_dispatch_and_graph(self):
        self.attach()
        first, other = Compiled(self.jit, "baseline"), Compiled(self.jit, "alternate")
        bundle = Batch(first, other)
        self.assertIs(self.jit.compile(bundle), bundle)
        self.assertEqual(self.registry.opened, {})
        first._init_handles_impl()
        other._init_handles_impl()
        self.jit.device_caches[0][0]["batch"] = bundle
        with self.registry.capture([self.worker.pending]):
            self.revision.verified_jit(first, True, SimpleNamespace(current=(True, "decode-4"), reference=None))
            # A warm-up launch of the fast path is not evidence it entered the graph.
            self.revision.verified_jit(other, False, SimpleNamespace(current=(False, "decode-4")))
        states = self.registry.report(self.worker.pending, [], None)
        a, b = states["bindings"]
        self.assertEqual([(p["variant"], p["recorded_calls"]) for p in (a, b)], [("baseline", 1), ("candidate", 0)])
        self.assertEqual(a["descriptors"], {"decode-4": 1})
        self.assertFalse(b["descriptors"])
        joint = {"binaries": {a["dispatch_key"]: 1, b["dispatch_key"]: 1},
                 "paths": {"capture": {"decode-4": {"name": {a["dispatch_key"]: 1}}}}}
        transaction._check_program_evidence(states, joint)
        with self.assertRaises(transaction.Refused):
            transaction._check_program_evidence(states, dict(joint, paths={}))
        with self.registry.capture([]):
            pass
        del first, bundle
        self.release()
        self.assertEqual(self.registry.closed["triton"], 1)
        self.assertEqual(self.registry.report(None, [], None)["pending"], {"triton_reference": 1})
        del other
        self.registry.collect()
        self.assertEqual(self.registry.closed["triton"], 2)
        with self.assertRaisesRegex(RuntimeError, "retired"):
            self.jit.run()

    def test_cold_first_specialization_after_publication(self):
        self.attach()
        with self.registry.capture([self.worker.pending]):
            pass
        result = self.jit.compile(Compiled(self.jit, "later"))
        result._init_handles_impl()
        row = self.registry.report(self.worker.pending, [], None)["bindings"][0]
        self.assertEqual(row["graph"], 1)
        self.assertEqual(row["sha256"], sha256(b"later").hexdigest())
        self.assertEqual(row["verified_calls"], 0)
        self.assertFalse(row["descriptors"])
        with self.assertRaisesRegex(RuntimeError, "graph"):
            self.release()

    def test_shared_cache_hit_foreign_result_and_hook_keep_backend_ownership(self):
        self.attach()
        cached = Compiled(self.jit, "already_ready")
        cached.module = 48
        external = Compiled(Jit(), "foreign")
        guarded = Compiled(self.jit, "load_hook", hook=True)
        for obj in (cached, external, guarded):
            self.assertIs(self.jit.compile(obj), obj)
        self.assertNotIn("_init_handles_impl", vars(cached))
        self.assertNotIn("_init_handles_impl", vars(external))
        guarded._init_handles_impl()
        self.release()
        self.assertEqual(self.registry.borrowed, {"external_compilation": 2, "external_load_hook": 1})
        self.assertEqual(self.driver.events, [("load", 41)])

    def test_driver_replaced_before_load_never_transfers_ownership(self):
        self.attach()
        kernel = self.jit.compile(Compiled(self.jit, "changed"))
        self.runtime.driver.active.utils = Utils()
        kernel._init_handles_impl()
        self.release()
        self.assertEqual(self.registry.borrowed, {"external_loader": 1})
        self.assertFalse(self.registry.opened)

    def test_reject_ledger_mismatch(self):
        self.registry.opened["native"] = 1
        with self.assertRaisesRegex(RuntimeError, "ledger"):
            self.registry.report(None, [], None)

    def test_loaded_native_program_is_not_a_hit(self):
        row = {"kind": "native", "dispatch_key": "bundle", "graph": 1, "recorded_calls": 0, "verified_calls": 0}
        with self.assertRaises(transaction.Refused):
            transaction._check_program_evidence({"bindings": [row]}, {"native": {"alias": "bundle"}})
        row.update(verified_calls=1)
        transaction._check_program_evidence({"bindings": [row]}, {"native": {"alias": "bundle"}})
        with self.assertRaises(transaction.Refused):
            transaction._check_program_evidence({"bindings": [row]}, {"native": {"alias": "other"}})

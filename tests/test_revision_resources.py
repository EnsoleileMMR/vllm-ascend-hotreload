"""CPU-only tests for per-revision receipts at the Worker safe point."""
import gc
import json
import sys
import unittest
import weakref
from collections import Counter, defaultdict
from copy import copy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_workspace_triton as workspace
from tests.test_device_programs import Driver, package
from tests.test_private_jit_programs import Batch, Compiled, Jit, Utils, compile_kernel
from vllm_ascend_hotreload import triton_live
from vllm_ascend_hotreload.live import programs, transaction, triton_programs, worker
from vllm_ascend_hotreload.live.joint import Joint
from vllm_ascend_hotreload.managed.triton_edit import build_edit


class RevisionResources(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.registry = programs.Registry(self.driver)

    def native(self, tx, *images):
        worker = SimpleNamespace(tx=tx, pending=SimpleNamespace(installed=False))
        with self.registry.prepare(worker, tx):
            for image in images:
                programs.preparing().bind(None, package(image)[0], image)
        return worker.pending

    def report(self, active=None):
        return self.registry.report(active, [], None)

    def test_all_current_bindings_are_local_and_rpc_is_bounded(self):
        base = self.native("base", b"A")
        trial = self.native("B", *(bytes([i]) for i in range(60)))
        with self.registry.capture([base, trial]):
            pass
        rows = programs.active_bindings(trial)
        self.assertIs(iter(rows), rows)
        trial._programs.programs[-1].verified(True)
        local = list(rows)
        self.assertEqual([p["load"] for p in local], list(range(2, 62)))
        self.assertEqual(local[-1]["recorded_calls"], 1)
        self.assertEqual({p["graph"] for p in local}, {1})
        remote = self.registry.report(trial, [base], None)
        self.assertEqual(remote["bindings"], local[:32])
        self.assertEqual(remote["omitted_bindings"], 28)
        self.assertFalse(list(programs.active_bindings(None)))

    def test_stale_eager_launch_cannot_pass_even_beyond_rpc_sample(self):
        owner = programs.Revision(self.registry, "B")
        current = SimpleNamespace(_programs=owner)
        jit = Jit()
        kernels = [Compiled(jit, str(i)) for i in range(60)]
        for k in kernels:
            k.module = self.driver.load(k.kernel)
            k.function = k.module + 1000
            owner.take_jit(k, weakref.ref(k), self.driver.context(), launcher="m.op")

        def check(compiled):
            observer = SimpleNamespace(programs=owner, trace=None, launches={"m.op": 0},
                                       eager_launches=Counter(), binaries=Counter(), unidentified=0)
            Joint._record_program(observer, "m.op", compiled, False)
            joint = {"launches": observer.launches, "helpers": {}, "binaries": observer.binaries, "recordings": {},
                     "in_graph": [], "unidentified": observer.unidentified, "retired_calls": 0}
            report = self.report(current)
            if not observer.unidentified:
                report["evidence"] = programs.verify_bindings(programs.active_bindings(current), joint)
            graph = {"rebuilds": 0, "shapes": [], "descriptors": {}}
            before = {"graph": graph}
            built = {"active": {"stats": {"calls": 0, "member_calls": [0],
                                          "joint": {"launches": {"m.op": 0}, "helpers": {}}}}}
            snapshot = {"graph": graph, "programs": report,
                        "active": {"stats": {"calls": 1, "member_calls": [1], "joint": joint}}}
            plan = {"recapture": False, "actions": ["link_revision"], "targets": ["model.op"], "kind": "python"}
            transaction._check_execution([before], [built], [snapshot], plan, False, False)
            return report["evidence"]

        stale = Compiled(Jit(), kernels[-1].hash)
        stale.module, stale.function = 40, 1040
        with self.assertRaises(transaction.Refused) as failure:
            check(stale)
        self.assertEqual(failure.exception.outcome, "NOT_HIT")
        with patch.object(kernels[-1], "function", stale.function), self.assertRaises(transaction.Refused):
            check(kernels[-1])
        self.assertTrue(all(p.verified_calls == 0 for p in owner.programs))
        # A proxy with the exact live module, function and hash is legitimate.
        self.assertEqual(check(weakref.proxy(kernels[-1])), {"checked": 60, "used": 1, "captured": 0})
        self.assertEqual(owner.programs[-1].verified_calls, 1)

    def test_external_result_does_not_waive_other_dispatch_checks(self):
        utils, jit = Utils(), Jit()
        runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=utils)))

        def initialize(kernel):
            kernel.module = self.driver.load(kernel.kernel)
            kernel.function = kernel.module + 1

        backend = (Jit, Compiled, Batch, compile_kernel, initialize, utils, Utils.load_binary)
        worker = SimpleNamespace(tx="B", pending=SimpleNamespace(installed=False))
        with self.registry.prepare(worker), patch.object(triton_programs, "_backend", return_value=backend):
            self.assertTrue(triton_programs.attach(jit, launcher="m.op"))
        owner = worker.pending._programs
        jit.device_caches[0]
        pair = jit.compile(Batch(Compiled(jit, "base"), Compiled(jit, "alternate")))
        with patch.dict(sys.modules, {"triton.runtime": runtime}):
            pair.baseline._init_handles_impl()
            pair.candidate._init_handles_impl()
        pair.block_batching, pair.hash = True, "plan"
        pair.last_launch = {"plan_id": "plan", "runtime_status": "APPLIED", "owner": "block_batching"}
        observer = SimpleNamespace(programs=owner, trace=None, launches=Counter(), eager_launches=Counter(),
                                   binaries=Counter(), unidentified=0)
        Joint._record_program(observer, "m.op", pair, False)
        self.assertEqual([p.verified_calls for p in owner.programs], [0, 1])
        external = Compiled(jit, "cached")
        external.module, external.function = 201, 202
        self.assertIs(jit.compile(external), external)
        Joint._record_program(observer, "m.op", external, False)
        Joint._record_program(observer, "m.framework", Compiled(Jit(), "framework"), False)
        self.assertEqual(observer.unidentified, 0)
        foreign = Compiled(Jit(), "cached")
        foreign.module, foreign.function = 203, 204
        Joint._record_program(observer, "m.op", jit.compile(foreign), False)
        Joint._record_program(observer, "m.other", pair.candidate, False)
        self.assertEqual(observer.unidentified, 2)
        self.assertEqual(observer.launches, {"m.op": 2, "m.framework": 1})
        self.assertEqual([p.verified_calls for p in owner.programs], [0, 1])
        ref = weakref.ref(external)
        del external
        self.assertIsNone(ref())

    def test_foreign_compiler_hit_cannot_be_the_only_evidence_for_a_new_jit(self):
        fresh, old = Jit(), Compiled(Jit(), "same-hash")
        old.module, old.function = 201, 202
        pending = SimpleNamespace(installed=False)
        backend = (Jit, Compiled, Batch, compile_kernel, None, Utils(), Utils.load_binary)
        with self.registry.prepare(SimpleNamespace(tx="B", pending=pending)), patch.object(
                triton_programs, "_backend", return_value=backend):
            self.assertTrue(triton_programs.attach(fresh, launcher="m.op"))
        fresh.device_caches[0]
        stale = fresh.compile(old)
        self.assertFalse(pending._programs.verified_jit(stale, False, launcher="m.op"))
        self.registry.retire(pending, [])
        self.assertEqual(self.report()["framework_managed"], {"external_compilation": 1})
        self.assertFalse(self.driver.events)

    def test_live_compiled_view_delays_unload_but_a_weak_proxy_does_not(self):
        owner = programs.Revision(self.registry, "B")
        current = SimpleNamespace(_programs=owner, installed=False)
        kernel = Compiled(Jit(), "same")
        kernel.module = self.driver.load(kernel.kernel)
        kernel.function = kernel.module + 1
        owner.take_jit(kernel, weakref.ref(kernel), self.driver.context(), launcher="m.op")
        view, proxy = copy(kernel), weakref.proxy(kernel)
        self.assertTrue(owner.verified_jit(proxy, False, launcher="m.op"))
        self.assertTrue(owner.verified_jit(view, False, launcher="m.op"))
        del kernel
        self.registry.retire(current, [])
        self.assertEqual(self.report()["pending"], {"triton_reference": 1})
        self.assertFalse(self.registry.closed)
        with self.assertRaises(ReferenceError):
            _ = proxy.module
        del view
        self.registry.collect()
        self.assertEqual(self.registry.closed, {"triton": 1})

    def test_copied_handles_with_unrelated_source_are_not_candidate_evidence(self):
        owner = programs.Revision(self.registry, "B")
        kernel = Compiled(Jit(), "name")
        kernel.module = self.driver.load(kernel.kernel)
        kernel.function = kernel.module + 1
        owner.take_jit(kernel, weakref.ref(kernel), self.driver.context(), launcher="m.op")
        other = Compiled(Jit(), kernel.hash)
        other.module, other.function = kernel.module, kernel.function
        self.assertFalse(owner.verified_jit(other, False, launcher="m.op"))
        self.assertEqual(owner.programs[0].verified_calls, 0)
        del kernel
        self.registry.retire(SimpleNamespace(_programs=owner, installed=False), [])
        self.assertEqual(self.report()["pending"], {"triton_reference": 1})
        del other
        self.registry.collect()
        self.assertEqual(self.registry.closed, {"triton": 1})

    def test_same_hash_cannot_spend_one_dispatch_twice(self):
        row = {"kind": "triton", "dispatch_key": "shared", "verified_calls": 1, "recorded_calls": 0}
        with self.assertRaisesRegex(ValueError, "unverified Triton"):
            programs.verify_bindings([row, row], {"binaries": {"shared": 1}})

    def workspace_trial(self, *, private=True, selected="selected"):
        fixture = workspace.TritonWorkspace()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        result = SimpleNamespace(current=None)

        class Kernel(workspace.Jit):
            def __init__(self, fn):
                super().__init__(fn)
                self.device_caches = defaultdict(self.create_binder)

            def create_binder(self):
                self.compile = compile_kernel
                return {}, {}, None, None, None

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    if result.current is None:
                        self.device_caches[0]
                        pair = self.compile(Batch(Compiled(self, "new"), Compiled(self, "selected")))
                        pair.candidate.hash = selected
                        pair.block_batching, pair.hash = True, "new"
                        pair.last_launch = {"plan_id": "new", "runtime_status": "APPLIED", "owner": "block_batching"}
                        pair.baseline._init_handles_impl()
                        pair.candidate._init_handles_impl()
                        result.current = pair
                    return result.current
                return launch

        def initialize(kernel):
            kernel.module = self.driver.load(kernel.kernel)
            kernel.function = kernel.module + 1

        utils = Utils()
        runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=utils)))
        backend = (Kernel, Compiled, Batch, compile_kernel, initialize, utils, Utils.load_binary)
        worker = SimpleNamespace(tx="workspace", pending=None)
        if private:
            fixture.owner.triton.jit = Kernel
        with (self.registry.prepare(worker), patch.dict(sys.modules, {"triton.runtime": runtime}),
              patch.object(triton_programs, "_backend", return_value=backend if private else None)):
            proposal = build_edit("fixture", fixture.edit.identity(), fixture.edit.source)
            worker.pending = triton_live.prepare_signed("fixture", "f" * 64, proposal)
        return fixture, worker.pending, result

    def test_workspace_uses_selected_program_and_removes_check_at_commit(self):
        fixture, candidate, result = self.workspace_trial()
        revision = candidate._programs
        self.assertEqual(revision.private_jit, {"primary"})
        self.assertEqual([p.verified_calls for p in revision.programs], [0, 0])
        self.assertEqual(candidate.stats()["probe_jit"], {"new": 1, "second": 1})
        candidate.install()
        fixture.owner.dispatch(fixture.tensor, False)
        self.assertFalse(candidate.calls)
        fixture.capture = True
        with self.registry.capture([candidate]):
            self.assertIs(fixture.owner.dispatch(fixture.tensor, True), result.current)
        self.assertEqual(candidate.stats()["jit"], {"second": 1, "selected": 1})
        self.assertEqual(candidate.stats()["private_binaries"], {sha256(b"selected").hexdigest(): 1})
        self.assertEqual([p.recorded_calls for p in revision.programs], [0, 1])
        candidate.finish_verification()
        candidate.finish_verification()
        self.assertNotIn("_record", vars(candidate))
        with patch.object(revision, "verified_jit", side_effect=AssertionError("check on request path")):
            fixture.capture = False
            fixture.owner.dispatch(fixture.tensor, True)
            candidate.restore()
            candidate.install()  # The abort of an undo reinstalls a published patch.
            self.assertNotIn("_record", vars(candidate))
            fixture.owner.dispatch(fixture.tensor, True)
            candidate.restore()
        self.assertEqual(candidate.stats()["private_binaries"], {sha256(b"selected").hexdigest(): 1})

    def test_workspace_private_key_uses_binary_bytes_without_stringification(self):
        binary = b"\xff\x00\x85"
        fixture, candidate, _ = self.workspace_trial(selected=binary)
        candidate.install()
        for _ in range(2):
            fixture.owner.dispatch(fixture.tensor, True)
        stats = candidate.stats()
        self.assertEqual(stats["jit"], {str(binary): 2})
        self.assertEqual(stats["private_binaries"], {sha256(binary).hexdigest(): 2})
        proof = programs.verify_bindings(programs.active_bindings(candidate), {"binaries": stats["private_binaries"]})
        self.assertEqual(proof, {"checked": 2, "used": 1, "captured": 0})
        candidate.restore()

    def test_workspace_worker_checks_last_load_and_detaches_probe_on_commit(self):
        fixture, candidate, result = self.workspace_trial()
        revision = candidate._programs
        other = [Compiled(Jit(), str(i)) for i in range(58)]
        for k in other:
            k.module = self.driver.load(k.kernel)
            k.function = k.module + 1000
            revision.take_jit(k, weakref.ref(k), self.driver.context(), launcher="primary")
        result.current = other[-1]
        candidate.install()
        participant = worker.Participant.__new__(worker.Participant)
        participant._init_code()
        participant.programs = self.registry
        participant.active = participant.pending = candidate
        participant.stage, participant.tx = "built", "workspace"
        participant.plan = SimpleNamespace(kind="triton", recapture=False, actions=[])
        participant.runner = SimpleNamespace()
        participant.graphs = SimpleNamespace(snapshot=lambda: {"shapes": [], "rebuilds": 0})
        participant.compiled, participant.graph_limit, participant.rss_limit_kb = False, 256, 0
        with patch.object(worker, "_memory", return_value={}), patch.object(worker, "_resources", return_value={}):
            initial = [participant.status()]
            fixture.owner.dispatch(fixture.tensor, True)
            observed = participant.status()
            self.assertEqual(observed["programs"]["omitted_bindings"], 28)
            self.assertEqual(observed["programs"]["evidence"], {"checked": 60, "used": 1, "captured": 0})
            plan = vars(participant.plan)
            transaction._check_execution(initial, initial, [observed], plan, False, False)
            with patch.dict(candidate._private_binaries, clear=True), self.assertRaises(transaction.Refused):
                transaction._check_execution(initial, initial, [participant.status()], plan, False, False)
            participant.transition("seal", {"tx": "workspace"})
            participant.transition("commit", {"tx": "workspace"})
        self.assertNotIn("_record", vars(candidate))
        candidate.restore()

    def test_workspace_stale_program_and_missing_batch_selection_are_not_hits(self):
        fixture, candidate, result = self.workspace_trial()
        candidate.install()
        result.current.last_launch = {}
        fixture.owner.dispatch(fixture.tensor, True)
        result.current = SimpleNamespace(hash="new", module=40, function=41)
        fixture.owner.dispatch(fixture.tensor, True)
        self.assertEqual(candidate.stats()["unidentified_jit_launches"], 2)
        self.assertEqual(candidate.calls, 0)
        self.assertEqual(candidate.stats()["jit"], {})
        self.assertEqual(candidate.stats()["private_binaries"], {})
        with patch.object(candidate, "_drift", return_value="changed"), self.assertRaisesRegex(RuntimeError, "drift"):
            candidate.restore()
        self.assertNotIn("_record", vars(candidate))
        candidate.restore()

    def test_unmanaged_workspace_keeps_original_accounting(self):
        fixture, candidate, _ = self.workspace_trial(private=False)
        candidate.install()
        self.assertNotIn("_record", vars(candidate))
        fixture.owner.dispatch(fixture.tensor, True)
        self.assertEqual(candidate.stats()["jit"], {"new": 1})
        self.assertNotIn("private_binaries", candidate.stats())
        self.assertEqual(candidate.stats()["unidentified_jit_launches"], 0)
        candidate.restore()

    def test_next_trial_cannot_claim_a_previous_delayed_close(self):
        a = self.native("base", b"A")
        b = self.native("trial", b"same")
        with patch.object(self.driver, "synchronize", side_effect=RuntimeError):
            self.registry.retire(b, [a])
        first = self.report(a)["retired"]
        self.assertEqual(first["loads"], [2])
        self.assertEqual(first["pending"], {"queue_not_drained": 1})
        self.assertEqual(first["pending_code_bytes"], 8192)
        self.assertEqual(first["closed"], {})

        # Reusing the same transaction label, binary and Worker must not
        # credit B's deferred close to C, even if both unload at one fence.
        c = self.native("trial", b"same")
        self.assertIsNone(self.registry.report(c, [a], None)["retired"])
        self.registry.retire(c, [a])
        final = self.report(a)
        self.assertEqual(final["live"], {"native": 1})
        self.assertEqual(final["closed"], {"native": 2})
        self.assertEqual(final["retired"]["loads"], [3])
        self.assertEqual(final["retired"]["closed"], {"native": 1})
        self.assertEqual(final["retired"]["pending_code_bytes"], 0)
        self.assertEqual(first["closed"], {})

    def test_failed_prepare_and_missing_size_do_not_hide_a_pending_program(self):
        worker = SimpleNamespace(tx=None, pending=None)
        with (patch.object(self.driver, "location", side_effect=RuntimeError("no size")),
              patch.object(self.driver, "synchronize", side_effect=RuntimeError),
              self.assertRaisesRegex(RuntimeError, "no size"),
              self.registry.prepare(worker, "partial")):
            programs.preparing().bind(None, package()[0], b"program")
        state = self.report()
        self.assertEqual(state["retired"]["tx"], "partial")
        self.assertEqual(state["pending_unknown"], 1)
        self.assertEqual(state["retired"]["pending_unknown"], 1)
        self.assertEqual(state["pending_code_bytes"], 0)
        self.registry.collect()
        self.assertEqual(self.report()["retired"]["closed"], {"native": 1})
        self.assertEqual(self.report()["pending_unknown"], 0)
        with self.assertRaisesRegex(ValueError, "empty"), self.registry.prepare(worker, "empty"):
            raise ValueError("empty")
        self.assertIsNone(self.report()["retired"])

    def test_uncertain_unload_and_identity_changes_are_never_retried(self):
        b = self.native("B", b"old")
        self.driver.unload = Mock(side_effect=RuntimeError)
        self.registry.retire(b, [])
        c = self.native("C", b"new")
        self.driver.address += 1
        self.registry.retire(c, [])
        self.driver.address -= 1
        self.registry.collect()
        state = self.report()
        self.assertEqual(state["pending"], {"unload_failed": 1, "identity_changed": 1})
        self.assertEqual(state["pending_code_bytes"], 16384)
        self.assertEqual(state["retired"]["pending"], {"identity_changed": 1})
        self.assertEqual(state["retired"]["pending_code_bytes"], 8192)
        self.driver.unload.assert_called_once()

    def test_bounded_receipt_does_not_pin_revisions_or_programs(self):
        b = self.native("B", *(bytes([i]) for i in range(1, 38)))
        revision, program = weakref.ref(b._programs), weakref.ref(b._programs.programs[0])
        with patch.object(self.driver, "current", (11, 1, 1)):
            self.registry.retire(b, [])
        pending = self.report()["retired"]
        self.assertEqual([p["load"] for p in pending["pending_loads"]], list(range(1, 33)))
        self.assertEqual(pending["omitted_pending_loads"], 5)
        self.assertEqual(pending["pending_code_bytes"], 37 * 8192)
        self.registry.collect()
        del b
        gc.collect()
        self.assertIsNone(revision())
        self.assertIsNone(program())
        receipt = self.report()["retired"]
        self.assertEqual(receipt["loads"], list(range(1, 33)))
        self.assertEqual(receipt["omitted_loads"], 5)
        self.assertEqual(receipt["opened"], {"native": 37})
        self.assertEqual(receipt["closed"], receipt["opened"])
        self.assertFalse(receipt["pending_loads"])
        self.assertNotIn("handle", json.dumps(receipt))
        receipt["closed"].clear()
        self.assertEqual(self.report()["retired"]["closed"], {"native": 37})

    def test_framework_managed_is_per_trial_and_not_an_unload(self):
        jit = Jit()
        worker = SimpleNamespace(tx="B", pending=SimpleNamespace(installed=False))
        with patch.object(triton_programs, "_backend", return_value=None), self.registry.prepare(worker):
            self.assertFalse(triton_programs.attach(jit))
        self.registry.retire(worker.pending, [])
        receipt = self.report()["retired"]
        self.assertEqual(receipt["tx"], "B")
        self.assertEqual(receipt["framework_managed"], {"unverified_backend": 1})
        self.assertFalse(receipt["opened"] or receipt["closed"] or receipt["pending"])
        c = self.native("C", b"C")
        self.registry.retire(c, [])
        self.assertEqual(self.report()["framework_managed"], {"unverified_backend": 1})
        self.assertEqual(self.report()["retired"]["framework_managed"], {})
        self.registry.retire(SimpleNamespace(), [])
        self.assertIsNone(self.report()["retired"])

    def test_mixed_partial_release_and_external_triton_cache(self):
        utils, jit = Utils(), Jit()
        runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=utils)))

        def initialize(kernel):
            kernel.module = self.driver.load(kernel.kernel)
            kernel.function = kernel.module + 1

        backend = (Jit, Compiled, Batch, compile_kernel, initialize, utils, Utils.load_binary)
        worker = SimpleNamespace(tx="B", pending=SimpleNamespace(installed=False))
        with self.registry.prepare(worker), patch.object(triton_programs, "_backend", return_value=backend):
            programs.preparing().bind(None, package()[0], b"program")
            self.assertTrue(triton_programs.attach(jit))
        binder = jit.device_caches.default_factory
        jit.device_caches[0]
        compile_one = jit.compile
        pair = compile_one(Batch(Compiled(jit, "one"), Compiled(jit, "two")))
        with patch.dict(sys.modules, {"triton.runtime": runtime}):
            pair.baseline._init_handles_impl()
            pair.candidate._init_handles_impl()
        external = {0: pair.candidate}
        jit.device_caches = external
        del pair
        self.registry.retire(worker.pending, [])
        self.assertIs(jit.device_caches, external)
        first = self.report()["retired"]
        self.assertEqual(first["loads"], [1, 2, 3])
        self.assertEqual(first["opened"], {"native": 1, "triton": 2})
        self.assertEqual(first["closed"], {"native": 1, "triton": 1})
        self.assertEqual(first["pending"], {"triton_reference": 1})
        self.assertEqual(first["pending_loads"], [{"load": 3, "kind": "triton", "reason": "triton_reference"}])
        self.assertEqual(first["framework_managed"], {"external_cache": 1})
        for stale in (binder, compile_one):
            with self.assertRaisesRegex(RuntimeError, "retired"):
                stale()
        external.clear()
        self.registry.collect()
        last = self.report()["retired"]
        self.assertEqual(last["closed"], last["opened"])
        self.assertFalse(last["pending"])
        self.assertEqual(last["framework_managed"], {"external_cache": 1})

    def test_repeated_trials_preserve_only_the_live_baseline(self):
        base = self.native("A", b"A")
        versions = weakref.WeakSet()
        for i in range(96):
            trial = self.native(str(i), b"op", bytes([i]))
            versions.add(trial._programs)
            if i % 3 == 0:
                with patch.object(self.driver, "synchronize", side_effect=RuntimeError):
                    self.registry.retire(trial, [base])
                self.registry.collect()
            else:
                self.registry.retire(trial, [base])
            del trial
            state = self.report(base)
            self.assertEqual(state["retired"]["tx"], str(i))
            self.assertEqual(state["retired"]["closed"], {"native": 2})
            self.assertEqual(state["live"], {"native": 1})
            self.assertEqual(state["bindings"][0]["load"], 1)
        gc.collect()
        self.assertFalse(versions)
        self.assertEqual(self.registry.opened, {"native": 193})
        self.assertEqual(self.registry.closed, {"native": 192})

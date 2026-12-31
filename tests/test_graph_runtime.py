"""CPU contracts for V2 graph inventory, probes and lifecycle selection."""
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from copy import deepcopy
import sys
import weakref
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.graph import Graphs, queue_mode
from vllm_ascend_hotreload.live.graph_runtime import dispatch_summary
from vllm_ascend_hotreload.live.graph_runtime import Verification, capture_keys, evidence_keys, lifecycle


@dataclass(frozen=True)
class Descriptor:
    num_tokens: int
    num_reqs: int = 1
    num_active_loras: int = 0
    num_ubatches: int = 1


class TaskQueue(unittest.TestCase):
    def test_legacy_preflight_requires_known_synchronous_mode(self):
        with patch.dict("os.environ", TASK_QUEUE_ENABLE="0"):
            self.assertEqual(queue_mode(NS()), 0)
            with self.assertRaisesRegex(ValueError, "switch"):
                queue_mode(NS(get_task_queue_enable=lambda: 1))
        with patch.dict("os.environ", TASK_QUEUE_ENABLE="1"):
            with self.assertRaisesRegex(ValueError, "inspect"):
                queue_mode(NS())
            self.assertEqual(queue_mode(NS(get_task_queue_enable=lambda: 0)), 0)

    def test_temporary_queue_switch_even_on_failure(self):
        g = Graphs(NS(cudagraph_manager=manager(Descriptor(4))))
        for initial in (0, 1, 2):
            calls = [initial]
            npu = NS(get_task_queue_enable=lambda: calls[-1], set_task_queue_enable=calls.append,
                     synchronize=lambda: None)
            with self.assertRaisesRegex(RuntimeError, "broken"), g._sync_capture(npu):
                self.assertEqual(calls[-1], 0)
                raise RuntimeError("broken graph")
            self.assertEqual(calls, [initial, 0, initial] if initial else [0])
            self.assertEqual(g.queue, dict(before=initial, during=0, after=initial, restored=True))
            evidence_keys(g.snapshot())
            g.queue["after"] = 3
            with self.assertRaisesRegex(ValueError, "queue"):
                evidence_keys(g.snapshot())

    def test_failed_restore_is_retried_without_adopting_temporary_mode(self):
        g = Graphs(NS(cudagraph_manager=manager(Descriptor(4))))
        modes = [2]
        npu = NS(get_task_queue_enable=lambda: modes[-1], synchronize=lambda: None,
                 set_task_queue_enable=lambda level: modes.append(0))
        with self.assertRaisesRegex(RuntimeError, "restoration"), g._sync_capture(npu):
            pass
        self.assertFalse(g.snapshot()["ready"])
        npu.set_task_queue_enable = modes.append
        with g._sync_capture(npu):
            self.assertEqual(modes[-1], 0)
        self.assertEqual(modes[-1], 2)
        self.assertTrue(g.queue["restored"])


def manager(*descs):
    graphs = {d: NS(replay=lambda: None) for d in descs}
    return NS(graphs=graphs, _graphs_captured=True, needs_capture=lambda: True,
              run_fullgraph=lambda desc: graphs[desc].replay(), _capture_stream=lambda desc: desc)


class Inventory(unittest.TestCase):
    def test_runner_drives_capture_once_without_being_recorded_on_stream(self):
        from vllm_ascend_hotreload.managed.restart_reference import capture_ok
        descs = [Descriptor(1), Descriptor(4)]
        m = manager(*descs)
        runner = NS(cudagraph_manager=m)
        g = Graphs(runner)
        driver = NS(site="runner.capture_model", target=NS(owner=runner), calls=0, capture_calls=0)
        candidate = NS(capture_members=(), capture_driver=driver, capture_calls=0, capture_vector=())
        with g.recordings(candidate) as records:
            driver.calls += 1
            for desc in descs:
                m._capture_stream(desc)
        self.assertEqual(records, {"1": 0, "4": 0})
        self.assertEqual(candidate.driver_calls, 1)
        stats = dict(member_calls=[1], member_captures=[0], capture_calls=0, driver_calls=1)
        state = dict(active=dict(stats=stats), recordings=records, capture_hits=1)
        self.assertTrue(capture_ok(state, [driver.site], g.labels, {driver.site}))
        self.assertFalse(capture_ok(state, ["model.forward"], g.labels, {"model.forward"}))
        stats["driver_calls"] = 0
        self.assertFalse(capture_ok(state, [driver.site], g.labels, {driver.site}))
        with self.assertRaisesRegex(ValueError, "capture driver"), g.recordings(candidate):
            for desc in descs:
                m._capture_stream(desc)
        with self.assertRaisesRegex(ValueError, "capture driver"), g.recordings(candidate):
            driver.calls += 1
            m._capture_stream(descs[0])

    def test_program_changed_under_the_same_descriptor_invalidates_evidence(self):
        class Program:
            pass

        d = Descriptor(4)
        m = manager(d)
        m.graphs[d] = Program()
        g = Graphs(NS(cudagraph_manager=m))
        previous = weakref.ref(m.graphs[d])
        g.replays["4"] = 1
        m.graphs[d] = Program()
        self.assertIsNone(previous())
        self.assertFalse(g.snapshot()["ready"])
        with self.assertRaisesRegex(RuntimeError, "program changed"):
            g.prepare_recapture()

    def test_segmented_capture_is_tracked_without_pinning_it(self):
        class Capture:
            pass

        d = Descriptor(4)
        entry = NS(batch_descriptor=d, capture=Capture())
        m = manager()
        m.use_breakable_cg = True
        m.breakable_cg_runner = NS(entries={d: entry})
        g = Graphs(NS(cudagraph_manager=m))
        previous = weakref.ref(entry.capture)
        self.assertTrue(g.snapshot()["ready"])
        entry.capture = Capture()
        self.assertIsNone(previous())
        self.assertFalse(g.snapshot()["ready"])

    def test_segment_replacement_does_not_inherit_replays_from_same_wrapper(self):
        class Segment:
            def replay(self):
                pass

        class Capture:
            __slots__ = ("__weakref__", "segments")

        d = Descriptor(4)
        capture = Capture()
        capture.segments = [Segment().replay, lambda: None, Segment().replay]
        entry = NS(batch_descriptor=d, capture=capture)
        m = manager()
        m.use_breakable_cg = True
        m.breakable_cg_runner = NS(entries={d: entry})
        g = Graphs(NS(cudagraph_manager=m))
        self.assertTrue(g.snapshot()["ready"])
        self.assertEqual(len(g.inventory.programs), 3)
        self.assertEqual(g.snapshot()["segment_graphs"], 2)
        old = weakref.ref(capture.segments[2].__self__)
        capture.segments[2] = Segment().replay
        self.assertIsNone(old())
        self.assertFalse(g.snapshot()["ready"])
        with self.assertRaisesRegex(RuntimeError, "program changed"):
            g.prepare_recapture()

    def test_unidentifiable_segment_cannot_be_retired_by_dropping_only_its_wrapper(self):
        class Capture:
            segments = None

        d = Descriptor(4)
        capture = Capture()
        capture.segments = [lambda: None]
        m = manager()
        m.use_breakable_cg = True
        m.breakable_cg_runner = NS(entries={d: NS(batch_descriptor=d, capture=capture)})
        graph = Graphs(NS(cudagraph_manager=m))
        self.assertEqual(graph.snapshot()["opaque_graph_handles"], 1)
        with self.assertRaisesRegex(ValueError, "opaque graph"):
            graph.prepare_recapture()
        self.assertIs(m.breakable_cg_runner.entries[d].capture, capture)

    def test_changed_capture_schedule_fails_before_releasing_active_graphs(self):
        d = Descriptor(4)
        m = manager(d)
        m._capture_descs = {"FULL": [d, Descriptor(8)]}
        g = Graphs(NS(cudagraph_manager=m))
        m._capture_descs["FULL"].reverse()
        self.assertFalse(g.snapshot()["ready"])
        with self.assertRaisesRegex(RuntimeError, "schedule changed"):
            g.prepare_recapture()
        self.assertIn(d, m.graphs)

    def test_global_release_is_refused_if_another_live_graph_would_be_erased(self):
        g = Graphs(NS(cudagraph_manager=manager(Descriptor(8))))
        foreign = NS(entries={4: NS(capture=object())})
        acl = NS(concrete_aclgraph_entries={4: NS(aclgraph=object())})
        with patch.dict(sys.modules, {
                "vllm.compilation.breakable_cudagraph": NS(BreakableCUDAGraphWrapper=NS(_all_instances=[foreign])),
                "vllm_ascend.compilation.acl_graph": NS(_acl_graph_wrappers=[acl])}):
            self.assertEqual(g.inventory.unverified(), ["untracked_aclgraph", "untracked_breakable"])
            with self.assertRaisesRegex(ValueError, "cannot verify"):
                g.inventory.require_known_scope()
            foreign.entries.clear()
            acl.concrete_aclgraph_entries.clear()
            g.inventory.require_known_scope()

    def test_replaced_manager_rejected_before_release(self):
        d = Descriptor(4)
        m = manager(d)
        runner = NS(cudagraph_manager=m)
        g = Graphs(runner)
        runner.cudagraph_manager = manager(d)
        with self.assertRaisesRegex(RuntimeError, "manager changed"):
            g.prepare_recapture()

    def test_slot_backed_graph_owners_without_running_properties(self):
        class Draft:
            __slots__ = ("decode_aclgraph_manager",)

            @property
            def other_aclgraph_manager(self):
                raise AssertionError("arbitrary property")

        class Runner:
            __slots__ = ("cudagraph_manager", "speculator")

        runner = Runner()
        runner.cudagraph_manager = manager(Descriptor(8))
        runner.speculator = Draft()
        runner.speculator.decode_aclgraph_manager = manager(Descriptor(8))
        g = Graphs(runner)
        self.assertEqual(g.inventory.active(), {"target", "draft.decode_aclgraph_manager"})
        self.assertEqual(len(g.labels), 2)

    def test_retired_descriptor_cannot_pin_auxiliary_execution_handles(self):
        @dataclass(frozen=True)
        class Batch:
            num_tokens: int
            handle: object = field(compare=False)

        class Handle:
            pass

        desc = Batch(8, Handle())
        handle = weakref.ref(desc.handle)
        m = manager(desc)
        g = Graphs(NS(cudagraph_manager=m))
        self.assertEqual(g.labels, {"8"})
        del desc
        m.graphs.clear()
        self.assertIsNone(handle())
        self.assertFalse(g.snapshot()["ready"])

    def test_active_encoder_graphs_are_not_silently_treated_as_eager(self):
        enc = NS(budget_graphs={}, graph_pool=None)
        g = Graphs(NS(model_state=NS(encoder_runner=NS(cudagraph_manager=enc))))
        g.inventory.require_known_scope()
        self.assertEqual(g.snapshot()["unverified_owners"], [])
        enc.budget_graphs["vision"] = {(32, 2): object()}
        self.assertEqual(g.snapshot()["unverified_owners"], ["encoder"])
        self.assertEqual(g.snapshot()["shapes"], [])
        with self.assertRaisesRegex(ValueError, "encoder"):
            g.inventory.require_known_scope()

    def test_mtp_and_prefill_do_not_confuse_requests_with_tokens(self):
        from vllm_ascend_hotreload.live.transaction import Refused, _prompts, verification_plan

        @dataclass(frozen=True)
        class Batch:
            num_tokens: int
            num_reqs: int | None
            uniform_token_count: int | None

        m = manager(Batch(12, 4, 3), Batch(12, 4, None), Batch(127, 4, None))
        c = NS(managed=True, client=NS(vllm_config=NS(model_config=NS(max_model_len=67))))
        settings = {"max_num_active_reqs": 4, "max_num_scheduled_tokens": 128}
        graph = Graphs(NS(cudagraph_manager=m)).snapshot()
        plan = verification_plan(c, graph, settings)
        self.assertEqual(plan.waves, ((1, 0), (1, 12), (2, 127), (4, 0)))
        self.assertEqual(len(plan.expected), 3)
        self.assertTrue(plan.check(graph))
        prompts = _prompts(c, 2, 127)
        self.assertEqual(list(map(len, prompts)), [64, 63])
        self.assertNotEqual(prompts[0][0], prompts[1][0])
        self.assertEqual(_prompts(c, 2, 127), prompts)
        settings["max_num_scheduled_tokens"] = 100
        with self.assertRaisesRegex(Refused, "prefill"):
            verification_plan(c, graph, settings)
        self.assertEqual(Verification.plan({"shapes": [1, 4]}, 64).waves, ((1, 0), (4, 0)))

    def test_replay_drift_with_unchanged_token_count_is_not_credited(self):
        d = Descriptor(4)
        m = manager(d)
        g = Graphs(NS(cudagraph_manager=m))
        initial = g.snapshot()
        plan = Verification.plan(initial, 64)
        forged = deepcopy(initial)
        forged["descriptors"]["4"]["fields"]["num_reqs"] = 2
        self.assertFalse(plan.check(forged))
        forged["descriptors"]["4"]["fields"]["num_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "invalid graph"):
            evidence_keys(forged)
        original = m.run_fullgraph = lambda desc: 42
        with g.replay_probe():
            self.assertEqual(m.run_fullgraph(replace(d, num_reqs=2)), 42)
        self.assertIs(m.run_fullgraph, original)
        self.assertFalse(g.snapshot()["ready"])

    def test_dispatch_must_replay_its_own_program(self):
        d = Descriptor(4)
        other = replace(d, num_reqs=2)
        for stale in (False, True):
            m = manager(d, other)
            original = m.graphs[other].replay
            m.run_fullgraph = lambda desc: m.graphs[other].replay() if stale else 42
            g = Graphs(NS(cudagraph_manager=m))
            with g.replay_probe():
                m.run_fullgraph(d)
            self.assertFalse(g.snapshot()["ready"])
            self.assertIs(m.graphs[other].replay, original)
            self.assertNotIn(g.inventory.key("target", "full", d), g.replays)

    def test_two_breakable_dispatch_keys_with_the_same_descriptor(self):
        d = Descriptor(8, None)
        entries = {(d, i): NS(batch_descriptor=d, capture=object()) for i in (0, 1)}
        c = NS(capture_calls=0)
        def capture(entry):
            c.capture_calls += 1
        wrapper = NS(entries=entries, _capture=capture, _replay=lambda entry: 11)
        m = manager()
        m.use_breakable_cg = True
        m.breakable_cg_runner = wrapper
        g = Graphs(NS(cudagraph_manager=m))
        self.assertEqual(len(g.labels), 2)
        self.assertEqual(Verification.plan(g.snapshot(), 64).waves, ((1, 0), (1, 8)))
        with g.recordings(c) as counts:
            for entry in entries.values():
                wrapper._capture(entry)
        self.assertEqual(counts, dict.fromkeys(g.labels, 1))
        with g.replay_probe():
            wrapper._replay(entries[d, 0])
            wrapper._replay(entries[d, 0])
        self.assertEqual(len(g.labels - g.replays.keys()), 1)

    def test_pool_tokens_detect_drift_reuse_and_independent_draft_pools(self):
        main, draft = manager(Descriptor(4)), manager(Descriptor(8))
        main.pool, draft.pool = (1, 0), (2, 0)
        main.use_breakable_cg = True
        main.breakable_cg_runner = NS(entries={}, graph_pool=main.pool)
        graph = Graphs(NS(cudagraph_manager=main, speculator=NS(cudagraph_manager=draft)))
        main.pool = (1, 1)
        self.assertFalse(graph.snapshot()["ready"])
        with self.assertRaisesRegex(RuntimeError, "pool changed"):
            graph.prepare_recapture()
        main.pool = (1, 0)
        with self.assertRaisesRegex(RuntimeError, "retired handle"):
            graph.inventory.renew_pools(lambda: None)

        def renew():
            main.pool, draft.pool = (3, 0), (4, 0)

        graph.inventory.renew_pools(renew)
        self.assertEqual(main.breakable_cg_runner.graph_pool, main.pool)
        self.assertEqual(draft.pool, (4, 0))
        self.assertTrue(graph.snapshot()["ready"])

        # sleep() may detach handles before the provider renews them. Its
        # global reset can also point *all* breakable runners at one pool.
        draft.use_breakable_cg = True
        draft.breakable_cg_runner = NS(entries={}, graph_pool=draft.pool)
        inventory = Graphs(graph.runner).inventory
        npu = NS()
        calls = []

        def global_reset():
            main.pool = main.breakable_cg_runner.graph_pool = draft.breakable_cg_runner.graph_pool = (5, 0)

        with patch.dict(sys.modules, torch=NS(npu=npu)):
            with self.assertRaisesRegex(ValueError, "independent graph pools"):
                inventory.prepare_pool_renewal(global_reset)
            npu.graph_pool_handle = lambda: calls.append(1) or (6, 0)
            refresh = inventory.prepare_pool_renewal(global_reset)
            self.assertFalse(calls)
            main.pool = draft.pool = None
            refresh()
        self.assertEqual(calls, [1])
        self.assertEqual(main.pool, (5, 0))
        self.assertEqual(draft.pool, (6, 0))
        self.assertEqual(draft.breakable_cg_runner.graph_pool, draft.pool)
        main.pool = main.breakable_cg_runner.graph_pool = None
        with self.assertRaisesRegex(RuntimeError, "retired handle"):
            inventory.renew_pools(global_reset, lambda: (7, 0))

    def test_common_pool_renewal_after_retiring_all_owners(self):
        self._check_common_pool_renewal(legacy=False)

    def test_legacy_full_capture_retires_target_and_draft_together(self):
        self._check_common_pool_renewal(legacy=True)

    def _check_common_pool_renewal(self, legacy):
        class Program:
            pass
        ops = []
        d = Descriptor(4)
        main, draft = manager(d), manager(d)
        old = []
        for m in (main, draft):
            m.graphs[d] = Program()
            old.append(weakref.ref(m.graphs[d]))
            m.pool = "retired"
            m.release_graphs = lambda owner=m: owner.graphs.clear()
        def renew(runner):
            self.assertTrue(all(ref() is None for ref in old))
            main.pool = object()
            ops.append("renew")
        def capture():
            self.assertIs(main.pool, draft.pool)
            for owner in (main, draft):
                owner.graphs[d] = Program()
            ops.append("capture")
        runner = NS(vllm_config=NS(), cudagraph_manager=main, capture_model=capture,
                    speculator=NS(decode_cudagraph_manager=draft))
        g = Graphs(runner)
        g.fence = lambda: ops.append("fence")
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: ops.append("sync"), get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=renew)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: ops.append("sleep"))),
        }
        if legacy:
            del runner.capture_model
            recovery = modules["vllm_ascend.worker.sentinel"].graph_recovery
            recovery._recapture_model = lambda r: capture()
            with patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, "segmented"):
                lifecycle(runner, main, segmented=True)
            self.assertFalse(ops)
        with patch.dict(sys.modules, modules):
            g.recapture()
            self.assertEqual(ops, ["sync", "fence", "sleep", "renew", "sync", "fence",
                                   "capture", "sync", "fence"])
            self.assertEqual(g.destroyed, 2)
            self.assertTrue(g.snapshot()["ready"])
            held = draft.graphs[d]
            with self.assertRaisesRegex(RuntimeError, "still referenced"):
                g.recapture()
            self.assertEqual(ops.count("renew"), 1)
            self.assertEqual(g.snapshot()["pending_retirements"], 1)
            self.assertIsInstance(held, Program)
            # Retrying an abort may not forget a reference from the failed
            # retirement just because the manager's current table is empty.
            with self.assertRaisesRegex(RuntimeError, "still referenced"):
                g.recapture()
            self.assertEqual(ops.count("renew"), 1)
            del held
            g.recapture()
            self.assertTrue(g.snapshot()["ready"])
            self.assertEqual(ops.count("renew"), 2)

    def test_segment_alias_delays_pool_renewal_then_fused_capture_replays(self):
        events = []

        class Segment:
            def replay(self):
                events.append("replay")

        class Capture:
            def __init__(self, fused=False):
                self.segments = [Segment().replay]
                if not fused:
                    self.segments.extend([lambda: None, Segment().replay])

        d = Descriptor(4)
        m = manager()
        m.use_breakable_cg = True
        m.pool = (1, 0)
        probe = NS(capture_calls=0)

        def capture(entry):
            probe.capture_calls += 1
            entry.capture = Capture(fused=True)

        wrapper = m.breakable_cg_runner = NS(
            entries={d: NS(batch_descriptor=d, capture=Capture())}, graph_pool=m.pool,
            _capture=capture, _replay=lambda entry: entry.capture.segments[0]())
        m.release_graphs = lambda: wrapper.entries.clear()

        def renew(runner):
            events.append("renew")
            m.pool = (2, 0)

        def rebuild():
            wrapper.entries[d] = NS(batch_descriptor=d, capture=None)
            wrapper._capture(wrapper.entries[d])

        graph = Graphs(NS(vllm_config=NS(), cudagraph_manager=m, capture_model=rebuild))
        graph.fence = lambda: None
        leaked = wrapper.entries[d].capture.segments[-1]
        modules = {
            "torch": NS(npu=NS(synchronize=lambda: None, get_task_queue_enable=lambda: 0)),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=renew)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: None)),
        }
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "still referenced"):
                graph.recapture()
            self.assertEqual(events, [])
            self.assertEqual(graph.snapshot()["pending_retirements"], 1)
            del leaked
            with graph.recordings(probe) as hits:
                graph.recapture()
            self.assertEqual(hits, dict.fromkeys(graph.labels, 1))
            with graph.replay_probe():
                wrapper._replay(wrapper.entries[d])
            self.assertEqual(graph.replays, hits)
        self.assertEqual(events, ["renew", "replay"])
        self.assertEqual(graph.snapshot()["segment_graphs"], 1)
        self.assertTrue(graph.snapshot()["ready"])

    def test_same_size_descriptors_cannot_cover_each_other(self):
        d = Descriptor(4)
        ds = [d, replace(d, num_reqs=4), replace(d, num_active_loras=1), replace(d, num_ubatches=2)]
        m = manager(*ds)
        g = Graphs(NS(cudagraph_manager=m))
        self.assertEqual(g.snapshot()["shapes"], [4])
        self.assertEqual(len(g.labels), 4)
        self.assertEqual(g.labels, evidence_keys(g.snapshot()))
        original = m.run_fullgraph
        with g.replay_probe():
            for desc in ds[:-1]:
                m.run_fullgraph(desc)
        self.assertIs(m.run_fullgraph, original)
        self.assertEqual(len(g.labels - g.replays.keys()), 1)
        candidate = NS(capture_calls=0)
        with g.recordings(candidate) as counts:
            for desc in ds:
                m._capture_stream(desc)
                candidate.capture_calls += 1
        self.assertEqual(counts, dict.fromkeys(g.labels, 1))
        del m.graphs[ds[0]]
        m.graphs[replace(d, num_reqs=2)] = None
        self.assertFalse(g.snapshot()["ready"])

    def test_separate_model_ownership_scopes_capture_but_never_replay(self):
        d = Descriptor(8)
        main, draft = manager(d), manager(d)
        layer = NS()
        model, proposer = NS(_modules={"layer": layer}), NS(_modules={})
        runner = NS(model=model, cudagraph_manager=main, speculator=NS(model=proposer, cudagraph_manager=draft))
        g = Graphs(runner)
        scope = g.inventory.capture_owners
        self.assertEqual(scope([layer]), ("target",))
        layer.plan = NS()
        self.assertEqual(scope([layer.plan]), ("target",))
        proposer.shared = layer.plan
        self.assertEqual(scope([layer.plan]), ())
        del proposer.shared
        self.assertEqual(scope([proposer]), ("draft",))
        self.assertEqual(scope([layer, proposer]), ())
        self.assertEqual(scope([NS()]), ())
        c = NS(capture_calls=0, capture_owners=scope([layer]),
               capture_members=[NS(site="model.layer.forward", target=NS(owner=layer))])
        with g.recordings(c) as counts:
            main._capture_stream(d)
            c.capture_calls += 1
            draft._capture_stream(d)
        graph = g.snapshot()
        self.assertEqual(set(counts), capture_keys(graph, ("target",)))
        self.assertEqual(len(counts), 1)
        self.assertEqual(len(evidence_keys(graph)), 2)
        with self.assertRaisesRegex(ValueError, "unknown graph"):
            capture_keys(graph, ("other",))
        with self.assertRaisesRegex(ValueError, "unexpected graph owner"), g.recordings(c):
            main._capture_stream(d)
            c.capture_calls += 1
            draft._capture_stream(d)
            c.capture_calls += 1
        with self.assertRaisesRegex(ValueError, "incomplete multi-owner"), g.recordings(c):
            main._capture_stream(d)
            c.capture_calls += 1
        proposer._modules["shared"] = layer
        self.assertEqual(scope([layer]), ())
        with self.assertRaisesRegex(RuntimeError, "ownership changed"):
            g.recording_labels(c)

    def test_mixed_and_draft_owners_keep_distinct_recordings(self):
        d = Descriptor(8)
        entry = NS(batch_descriptor=d, capture=object())
        c = NS(capture_calls=0)
        def capture(entry, *args):
            c.capture_calls += 2
        wrapper = NS(entries={d: entry}, _capture=capture, _replay=lambda entry: 7)
        main, draft = manager(d), manager(d)
        main.use_breakable_cg = True
        main.breakable_cg_runner = wrapper
        runner = NS(cudagraph_manager=main, speculator=NS(decode_cudagraph_manager=draft,
                                                         prefill_cudagraph_manager=draft))
        g = Graphs(runner)
        self.assertEqual(g.snapshot()["kind"], "mixed")
        self.assertEqual(len(g.labels), 3)
        with g.replay_probe():
            draft.run_fullgraph(d)
            main.run_fullgraph(d)
            self.assertEqual(wrapper._replay(entry), 7)
        self.assertEqual(set(g.replays), g.labels)
        with g.recordings(c) as recorded:
            main._capture_stream(d)
            c.capture_calls += 1
            wrapper._capture(entry, (), {})
            draft._capture_stream(d)
            c.capture_calls += 3
        self.assertEqual(set(recorded), g.labels)
        self.assertEqual(sorted(recorded.values()), [1, 2, 3])
        self.assertIs(wrapper._capture, capture)
        runner.speculator.decode_cudagraph_manager = manager(d)
        with self.assertRaisesRegex(RuntimeError, "manager changed"):
            g.snapshot()

    def test_recording_error_traceback_cannot_pin_segmented_graphs(self):
        class Capture:
            pass

        d = Descriptor(4)
        m = manager()
        m.use_breakable_cg = True
        wrapper = m.breakable_cg_runner = NS(entries={d: NS(batch_descriptor=d, capture=Capture())},
                                            _capture=lambda entry: None)
        old = weakref.ref(wrapper.entries[d].capture)
        graph = Graphs(NS(cudagraph_manager=m))
        try:
            with graph.recordings(NS(capture_calls=0, members=[NS(site="model.forward")])):
                wrapper._capture(wrapper.entries[d])
        except ValueError as exc:
            self.assertIn("missing recording evidence", str(exc))
            wrapper.entries.clear()
            self.assertIsNone(old(), "the failed observation itself prevented graph recovery")
        else:
            self.fail("expected missing recording evidence")

    def test_hooks_removed_on_error_and_no_capture_on_lookup(self):
        d = Descriptor(4)
        m = manager(d)
        old = m._capture_stream
        g = Graphs(NS(cudagraph_manager=m))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with g.recordings(NS(capture_calls=0)):
                m._capture_stream(d)
                raise RuntimeError("failed")
        self.assertIs(m._capture_stream, old)

    def test_capabilities_checked_before_release_and_no_version_dispatch(self):
        ops = []
        r = NS(capture_model=lambda: ops.append("capture"))
        m = NS(release_graphs=lambda: ops.append("release"))
        api = ModuleType("vllm_ascend.worker.sentinel")
        api.graph_recovery = NS(_renew_graph_pool=lambda runner: ops.append("pool"))
        with patch.dict(sys.modules, {api.__name__: api}):
            actions = lifecycle(r, m, segmented=True)
            self.assertEqual(ops, [])
            for action in actions:
                action()
            self.assertEqual(ops, ["release", "pool", "capture"])
            r.capture_model = lambda required: None
            with self.assertRaises(TypeError):
                lifecycle(r, m)
            del m.release_graphs
            api.graph_recovery._recapture_model = lambda runner: ops.append("old")
            release, _, capture = lifecycle(r, m)
            self.assertIsNone(release)
            capture()
            self.assertEqual(ops[-1], "old")
            with self.assertRaises(ValueError):
                lifecycle(r, m, segmented=True)


class GraphDispatch(unittest.TestCase):
    def test_classify_active_graphs_without_assuming_startup_flags(self):
        desc = {"num_tokens": 8, "kind": "full", "fields": {"uniform_token_count": 1}}
        token = {**desc, "fields": {"uniform_token_count": None}}
        g = {"effective_mode": "FULL_DECODE_ONLY", "descriptors": {"d": desc}}
        self.assertEqual(dispatch_summary([g, g]), {"uniform_requests": 2, "token_keyed": 0,
                                                   "effective_modes": ["FULL_DECODE_ONLY"]})
        self.assertEqual(dispatch_summary([{"descriptors": {"a": desc, "b": token}}]),
                         {"token_keyed": 1, "uniform_requests": 1})

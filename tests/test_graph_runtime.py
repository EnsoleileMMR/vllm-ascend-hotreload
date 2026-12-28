"""CPU contracts for V2 graph inventory, probes and lifecycle selection."""
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from copy import deepcopy
import sys
import weakref
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_runtime import Verification, evidence_keys, lifecycle


@dataclass(frozen=True)
class Descriptor:
    num_tokens: int
    num_reqs: int = 1
    num_active_loras: int = 0
    num_ubatches: int = 1


def manager(*descs):
    graphs = {d: NS(replay=lambda: None) for d in descs}
    return NS(graphs=graphs, _graphs_captured=True, needs_capture=lambda: True,
              run_fullgraph=lambda desc: graphs[desc].replay(), _capture_stream=lambda desc: desc)


class Inventory(unittest.TestCase):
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

    def test_common_pool_renewal_after_retiring_all_owners(self):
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
            "torch": NS(npu=NS(synchronize=lambda: ops.append("sync"))),
            "vllm.config": NS(set_current_vllm_config=nullcontext),
            "vllm_ascend.worker.sentinel": NS(graph_recovery=NS(_renew_graph_pool=renew)),
            "vllm_ascend.device_allocator.sleep_mem_optimized": NS(
                AclGraphSleepWakeupManager=lambda *_: NS(sleep=lambda: ops.append("sleep"))),
        }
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
            self.assertIsInstance(held, Program)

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

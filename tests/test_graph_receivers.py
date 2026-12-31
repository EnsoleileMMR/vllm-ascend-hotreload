"""Graph coverage follows actual receiver instances and exact V2 descriptors."""
import unittest
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace as NS

from tests.test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.live.definitions import Definitions
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.graph_runtime import capture_ok


class Program:
    def replay(self):
        return None


class Mode(Enum):
    PIECEWISE = 1


@dataclass(frozen=True)
class Piece(Descriptor):
    cg_mode: Mode = Mode.PIECEWISE


def candidate(*owners):
    revision = Definitions.__new__(Definitions)
    revision.members = [NS(site=f"model.layer.{i}.forward", target=NS(in_model=True, owner=owner),
                           calls=0, capture_calls=0, errors=0) for i, owner in enumerate(owners)]
    revision.capture_driver = revision.joint = None
    revision.capture_owners = ()
    revision.installed = False
    revision.sealed = True
    revision.monitor_errors = revision.retired_calls = 0
    revision.entry_window = None
    revision.monitored = False
    revision.observed = set()
    revision.changes, revision.device_checks = {}, {}
    return revision


def capture(revision, m, desc, hits, warmup=None):
    if warmup is not None:
        def forward():
            assert desc.num_tokens > 0
            for index in warmup:
                revision.members[index].calls += 1
        m._warmup_for_capture(forward)
    m._capture_stream(desc)
    for index in hits:
        revision.members[index].calls += 1
        revision.members[index].capture_calls += 1
    m.graphs[desc] = Program()


class GraphReceivers(unittest.TestCase):
    def setUp(self):
        self.small, self.large = Descriptor(4), Descriptor(4, num_reqs=2)
        self.main = manager(self.small, self.large)
        self.draft = manager(self.small)
        self.a, self.b, self.shared = NS(), NS(), NS()
        model = NS(_modules={"a": self.a, "tied": self.shared})
        proposer = NS(_modules={"b": self.b, "tied": self.shared})
        self.runner = NS(model=model, cudagraph_manager=self.main,
                         speculator=NS(model=proposer, cudagraph_manager=self.draft))

    def state(self, g, revision, records):
        self.sites = [m.site for m in revision.members]
        self.labels = g.labels
        row = {"graph": g.snapshot(), "recordings": records, "capture_hits": revision.calls,
               "active": {"stats": revision.stats()}}
        self.assertTrue(self.valid(row))
        return row

    def valid(self, row):
        return capture_ok(row, self.sites, self.labels, set(self.sites))

    def test_exclusive_receivers_and_a_tied_layer_in_one_revision(self):
        g = Graphs(self.runner)
        rev = candidate(self.a, self.b, self.shared)
        with g.recordings(rev) as records:
            capture(rev, self.main, self.small, (0, 2))
            capture(rev, self.main, self.large, (0, 2))
            capture(rev, self.draft, self.small, (1, 2))
            g._finish_capture()
        row = self.state(g, rev, records)
        self.assertEqual(rev.capture_vector, (2, 1, 3))
        self.assertEqual(set(records), g.labels)
        self.assertEqual(rev.member_recordings["roles"], {self.sites[0]: "target", self.sites[1]: "draft"})
        for key in ("roles", "capture", "sites", "inventory", "generation"):
            broken = deepcopy(row)
            broken["active"]["stats"]["member_recordings"].pop(key)
            self.assertFalse(self.valid(broken), key)
        row["graph"]["rebuilds"] += 1
        self.assertFalse(self.valid(row))

    def test_missing_tied_receiver_and_cross_owner_execution_are_rejected(self):
        for draft_hits in ((1,), (0, 1, 2), (2,)):
            g = Graphs(self.runner)
            rev = candidate(self.a, self.b, self.shared)
            with self.assertRaisesRegex(ValueError, "missing recording"), g.recordings(rev):
                capture(rev, self.main, self.small, (0, 2))
                capture(rev, self.main, self.large, (0, 2))
                capture(rev, self.draft, self.small, draft_hits)
                g._finish_capture()

    def test_manager_cannot_change_owner_mid_capture(self):
        g = Graphs(self.runner)
        rev = candidate(self.a, self.b)
        with self.assertRaisesRegex(RuntimeError, "ownership changed"), g.recordings(rev):
            capture(rev, self.main, self.small, (0,))
            capture(rev, self.main, self.large, (0,))
            capture(rev, self.draft, self.small, (1,))
            self.runner.speculator.model._modules["a"] = self.a
            g._finish_capture()

    def test_same_token_count_separate_branches_have_independent_proofs(self):
        del self.runner.speculator
        self.main._warmup_for_capture = original = lambda fn: fn()
        g = Graphs(self.runner)
        rev = candidate(self.a, self.shared)
        with g.recordings(rev) as records:
            capture(rev, self.main, self.small, (0,), (0,))
            capture(rev, self.main, self.large, (1,), (1,))
            g._finish_capture()
        self.assertIs(self.main._warmup_for_capture, original)
        row = self.state(g, rev, records)
        proof = row["active"]["stats"]["member_recordings"]
        self.assertEqual(proof["warmup"], proof["capture"])
        self.assertEqual(len(proof["warmup"]), 2)
        label = g.inventory.key("target", "full", self.small)
        for key in ("warmup", "capture"):
            broken = deepcopy(row)
            broken["active"]["stats"]["member_recordings"][key][label] = [0, 1]
            self.assertFalse(self.valid(broken))
        row["active"]["stats"]["member_calls"][0] -= 1
        self.assertFalse(self.valid(row))

    def test_control_must_run_even_when_a_branch_has_no_edited_method(self):
        del self.runner.speculator
        for warmup, hits, ok in (((), (0,), True), (None, (0,), False), ((0,), (0,), False), ((), (), False)):
            self.main._warmup_for_capture = saved = lambda fn: fn()
            g, rev = Graphs(self.runner), candidate(self.a)
            def run(g=g, rev=rev, hits=hits, warmup=warmup):
                with g.recordings(rev) as records:
                    capture(rev, self.main, self.small, hits, hits)
                    capture(rev, self.main, self.large, (), warmup)
                    g._finish_capture()
                return records
            if ok:
                row = self.state(g, rev, run())
                self.assertEqual(sorted(row["recordings"].values()), [0, 1])
                row["active"]["stats"]["member_recordings"].pop("warmup")
                self.assertFalse(self.valid(row))
            else:
                with self.assertRaisesRegex(ValueError, "missing recording"):
                    run()
            self.assertIs(self.main._warmup_for_capture, saved)

    def test_empty_manager_hook_does_not_attest_conditional_skip(self):
        del self.runner.speculator
        self.main._warmup_for_capture = lambda fn: None
        g, rev = Graphs(self.runner), candidate(self.a)
        with self.assertRaisesRegex(ValueError, "missing recording"), g.recordings(rev):
            capture(rev, self.main, self.small, (0,), (0,))
            capture(rev, self.main, self.large, (), ())
            g._finish_capture()

    def test_mixed_breakable_and_full_capture_use_their_own_program_paths(self):
        from vllm_ascend_hotreload.live.joint import Joint
        from vllm_ascend_hotreload.live.paths import recording_scope

        del self.runner.speculator
        self.main.graphs.pop(self.large)
        self.main._warmup_for_capture = lambda fn: fn()
        self.main.use_breakable_cg = True
        rev = candidate(self.a, self.shared)
        j = rev.joint = Joint.__new__(Joint)
        j.in_graph = ["decode", "prefill"]
        j.helper_digests = dict(zip(j.in_graph, ("a" * 64, "b" * 64)))
        j.launches, j.entries, j.recordings = {}, {}, {}
        j.captures = dict.fromkeys(j.in_graph, 0)
        j.helpers = j.captures.copy()

        def invoke(i, stream):
            name = j.in_graph[i]
            rev.members[i].calls += 1
            rev.members[i].capture_calls += int(stream)
            j.helpers[name] += 1
            j.captures[name] += int(stream)
            j.trace.record(name, j.helper_digests[name], stream)

        def warm(desc, i):
            def forward():
                self.assertEqual(desc.num_tokens, 4)
                invoke(i, False)
            self.main._warmup_for_capture(forward)

        def segmented(entry):
            invoke(1, True)
            entry.capture = Program()

        entry = NS(batch_descriptor=self.large, capture=Program())
        wrapper = self.main.breakable_cg_runner = NS(
            entries={self.large: entry}, runnable=self.runner.model, _capture=segmented, _replay=lambda x: None)
        g = Graphs(self.runner)
        with g.recordings(rev) as records:
            warm(self.small, 0)
            self.main._capture_stream(self.small)
            invoke(0, True)
            self.main.graphs[self.small] = Program()
            warm(Piece(4, num_reqs=2), 1)
            wrapper._capture(entry)
            g._finish_capture()
        self.assertIsNone(j.trace)
        self.assertIs(wrapper._capture, segmented)
        scope = recording_scope(vars(j), g.labels, g.rebuilds)
        self.assertEqual(scope["prefill"], {g.inventory.key("target", "segmented", entry)})
        self.assertEqual(scope["decode"], {g.inventory.key("target", "full", self.small)})
        rev.joint = None
        self.state(g, rev, records)
        with g.replay_probe():
            self.main.run_fullgraph(self.small)
            wrapper._replay(entry)
        self.assertEqual(g.replays, records)

    def test_opaque_breakable_dispatch_key_cannot_be_guessed_from_a_batch(self):
        self.main.use_breakable_cg = True
        entry = NS(batch_descriptor=self.large, capture=Program())
        self.main.breakable_cg_runner = NS(entries={(self.large, 1): entry}, runnable=self.runner.model)
        g = Graphs(self.runner)
        self.assertIsNone(g.inventory.warmup_key("target", Piece(4, num_reqs=2)))

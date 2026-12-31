"""Conditional paths must be predicted by a separate run of the same descriptor."""
import ast
from copy import deepcopy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.test_graph_runtime import Descriptor, manager
from vllm_ascend_hotreload.live.graph import Graphs
from vllm_ascend_hotreload.live.paths import (
    CapturePaths, boundary_counts, boundary_kernels, dispatched_program, observe_paths, recording_scope,
)
from vllm_ascend_hotreload.managed.changes import analyze_group, driver_helpers
from vllm_ascend_hotreload.managed.quick import _path_details, _recorded_programs
from vllm_ascend_hotreload.managed.restart import File, Snapshot, _probe_thresholds
from vllm_ascend_hotreload.managed.restart_reference import _branch_checks


def recorded():
    paths = {"1": {"small": {"a" * 64: 2}}, "4": {"wide": {"b" * 64: 1}}}
    return dict(in_graph=["small", "wide", "helper"], launches={"small": 4, "wide": 3},
                captures={"small": 2, "wide": 1, "helper": 2},
                helpers={"helper": 3}, binaries={"a" * 64: 4, "b" * 64: 3},
                paths={"generation": 2, "warmup": paths, "capture": deepcopy(paths)},
                recordings={"1": {"small": 2, "wide": 0, "helper": 1},
                            "4": {"small": 0, "wide": 1, "helper": 1}})


class Paths(unittest.TestCase):
    def test_pending_shape_evidence_survives_same_size_collisions(self):
        from vllm_ascend_hotreload.live.programs import Program, verify_bindings
        a, b = Descriptor(4), Descriptor(4, num_reqs=2)
        old = Graphs(NS(cudagraph_manager=manager(a))).inventory
        new = Graphs(NS(cudagraph_manager=manager(a, b))).inventory
        trace = CapturePaths({"k1", "k2"}, None, ())
        program = Program("triton", 1, "b" * 64, (), 1, dispatch_key="a" * 64)
        warm = trace._wrap(lambda fn: fn(), old, "target")
        for desc, name in ((a, "k1"), (b, "k2")):
            def run(desc=desc, name=name):
                def forward():
                    trace.record(name, "a" * 64, False)
                    return desc

                self.assertEqual(warm(forward), desc)
                trace.begin(old._add({}, "target", "full", desc))
                trace.record(name, "a" * 64, True)
                program.verified(True, trace)
            run()
        self.assertFalse(program.descriptors)
        with self.assertRaisesRegex(ValueError, "unknown graph descriptor"):
            trace.bind_descriptors(old.labels)
        trace.bind_descriptors(new.labels)
        proof = trace.finish(2)
        self.assertEqual(proof["warmup"], proof["capture"])
        self.assertEqual(len(proof["capture"]), 2)
        joint = {"paths": proof, "binaries": {"a" * 64: 2}}
        self.assertEqual(verify_bindings([program.receipt(2)], joint)["captured"], 1)
        self.assertEqual(set(program.descriptors), set(proof["capture"]))
        with patch.dict(program.descriptors, {"4": 1}), self.assertRaisesRegex(ValueError, "missing"):
            verify_bindings([program.receipt(2)], joint)
        for desc, name in ((a, "k1"), (b, "k2")):
            self.assertEqual(proof["capture"][new.key("target", "full", desc)], {name: {"a" * 64: 1}})

    def test_only_a_literal_entry_in_a_mixed_registry_is_passive(self):
        from vllm_ascend_hotreload.managed.restart import NeedsRebuild
        base = ("import triton\n@triton.jit\ndef k(x):\n    return x + 1\n"
                "def run(x):\n    return k[(1,)](x)\n"
                "NAME = 'foo' if is_active() else 'bar'\n")

        def resolve(registry):
            before = (base + registry).encode()
            return analyze_group(Snapshot("tree", (File("vllm_ascend/example.py", before,
                                                        before.replace(b"x + 1", b"1 + x")),)))

        decl = "table: dict = {NAME: other, 'active': k}\n"
        self.assertEqual(resolve(decl)[1]["launches"], ["vllm_ascend.example.k"])
        for text in [decl + "start(table)\n", "table = {NAME: k}\n",
                     "table = {NAME: init(k), 'active': k}\n", "table = {make_key(k): k}\n"]:
            with self.assertRaises(NeedsRebuild):
                resolve(text)

    def test_helpers_are_bound_to_their_actual_phase(self):
        edges = {"driver": ["only", "shared"], "entry": ["shared"], "only": ["leaf"]}
        self.assertEqual(driver_helpers(edges, {"entry", "driver"}, {"driver"}, {"only", "shared", "leaf"}),
                         {"only", "leaf"})
        item = recorded()
        item["helper_digests"] = {"helper": "c" * 64}
        item["captures"]["helper"] = 1
        item["recordings"]["4"]["helper"] = 0
        for stage in ("capture", "warmup"):
            item["paths"][stage]["1"]["helper"] = {"c" * 64: 1}
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["helper"], {"1"})
        with patch.dict(item, helper_digests={"helper": "d" * 64}), self.assertRaisesRegex(ValueError, "helper body"):
            recording_scope(item, {"1", "4"}, 2)
        item.pop("helper_digests")
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)

    def test_unchanged_indirect_launcher_keeps_a_live_dispatcher(self):
        before = b"""import triton
from vllm.utils.torch_utils import direct_register_custom_op
_TEST_MIN_ROWS = 16
@triton.jit
def kernel(x):
    return x + 1
def launch(x):
    return kernel[(1,)](x)
def run(x):
    if x.shape[0] >= _TEST_MIN_ROWS:
        return launch(x)
    return x
def fake(x):
    return x
direct_register_custom_op(op_name="compute", op_func=run, fake_impl=fake, dispatch_key="PrivateUse1")
"""
        after = before.replace(b"x + 1", b"1 + x")
        path = "vllm_ascend/example.py"
        entries, bundle = analyze_group(Snapshot("base", (File(path, before, after),)))
        self.assertEqual([e.qualname for e, _ in entries], ["run"])
        self.assertIn("launch", bundle["modules"]["vllm_ascend.example"]["bridges"])
        self.assertNotIn("launch", bundle["modules"]["vllm_ascend.example"]["definitions"])
        self.assertEqual(bundle["thresholds"], [16])
        extra = b"\ndef other(x):\n    return launch(x)\n"
        entries, bundle = analyze_group(Snapshot("base", (File(path, before + extra, after + extra),)))
        self.assertEqual([e.qualname for e, _ in entries], ["launch"])
        self.assertNotIn("bridges", bundle["modules"]["vllm_ascend.example"])

    def test_only_related_profile_variants_can_be_compared(self):
        before = b"""import triton
from vllm.utils.torch_utils import direct_register_custom_op
@triton.jit
def small(x):
    return x + 1
@triton.jit
def large(x):
    return x + 2
@triton.jit
def unrelated(x):
    return x + 3
def run(x):
    if x.shape[0] >= profile.ops_min_rows:
        return large[(1,)](x)
    return small[(1,)](x)
def fake(x):
    return x
direct_register_custom_op(op_name="compute", op_func=run, fake_impl=fake, dispatch_key="PrivateUse1")
"""
        after = before.replace(b"x + 2", b"2 + x")
        path = "vllm_ascend/example.py"
        _, bundle = analyze_group(Snapshot("base", (File(path, before, after),)))
        self.assertEqual(boundary_kernels(bundle), ["vllm_ascend.example.large", "vllm_ascend.example.small"])
        self.assertEqual(set(bundle["modules"]["vllm_ascend.example"]["definitions"]), {"large", "small"})
        bundle["changes"].append(dict(kind="python", operation="modify", symbol="entry"))
        self.assertEqual(len(boundary_kernels(bundle)), 2)
        self.assertFalse(boundary_kernels(bundle, "entry"))
        bundle["dependencies"]["vllm_ascend.example.run"].append("entry")
        self.assertFalse(boundary_kernels(bundle))

    def test_newly_added_equality_is_only_a_probe_hint(self):
        old = ast.parse("def op(rows):\n return k[1](rows)")
        new = ast.parse("def op(rows):\n if rows == 9: return special[1](rows)\n return k[1](rows)")
        self.assertEqual(_probe_thresholds(old, old.body[0], new.body[0]), [9])

    def test_first_attempt_covers_both_sides_of_integer_boundaries(self):
        old = ast.parse("def op(rows):\n return k[1](rows)")
        for condition, expected in [
                ("rows <= 2", [3]), ("2 >= rows", [3]), ("9 < rows < 13", [10, 13]),
                ("rows > 10", [11]), ("rows <= 2048", []), ("int(rows) in (9, 11)", [])]:
            new = ast.parse(f"def op(rows):\n if {condition}: return special[1](rows)\n return k[1](rows)")
            self.assertEqual(_probe_thresholds(old, old.body[0], new.body[0]), expected, condition)

    def test_module_bound_becomes_a_literal(self):
        old = ast.parse("N=16\ndef op(rows):\n if rows>=N: return k[1](rows)")
        new = ast.parse("def op(rows):\n if rows>=32: return k[1](rows)")
        self.assertEqual(_probe_thresholds(old, old.body[-1], new.body[0]), [16, 32])
        self.assertEqual(_probe_thresholds(old, old.body[-1], old.body[-1]), [])

    def test_branch_digests_are_required_for_both_installed_versions(self):
        rows = [15, 16, 31, 32]
        proof = {k: "f" * 64 for k in ("before", "after", "unwrapped")}
        proof["rows"] = rows.copy()
        result = {"branches": proof}
        self.assertTrue(_branch_checks(result, rows))
        for k, v in (("after", "e" * 64), ("rows", [15, 16]), ("limit", True), ("before", None)):
            with patch.dict(proof, {k: v}):
                self.assertFalse(_branch_checks(result, rows))
        del proof["unwrapped"]
        self.assertFalse(_branch_checks(result, rows))
        self.assertTrue(_branch_checks(result, rows, undo=True))
        self.assertFalse(_branch_checks({}, rows))

    def test_native_identity_and_sparse_jit_in_one_revision(self):
        item = recorded()
        item["paths"]["basis"] = "operator"
        item["paths"]["operator"] = item["paths"].pop("warmup")
        item["native"] = {"small": "a" * 64}
        item["helpers"]["small"] = item["launches"].pop("small")
        del item["binaries"]["a" * 64]
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["small"], {"1"})
        item["native"]["small"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "native image"):
            recording_scope(item, {"1", "4"}, 2)

    def test_only_live_capture_baseline_can_bridge_a_variant_change(self):
        class Plan:
            pass
        plan = Plan()
        plan.candidate, plan.baseline = Plan(), Plan()
        trace = CapturePaths({"small", "wide"}, {"1", "4"}, [])
        trace.begin("4")
        cache = {"base": plan.baseline}
        kernel = NS(device_caches={0: (cache,)})
        trace._batch("wide", plan.baseline, plan.baseline, "b" * 64, True, kernel)
        with trace.direct({}, label="4"):
            other = deepcopy(plan)
            cache.update(other=other, unrelated=other.baseline)
            trace._batch("wide", other, other.candidate, "c" * 64, False, kernel)
            trace._batch("wide", plan, plan.candidate, "c" * 64, False, kernel)
            self.assertFalse(trace.fallbacks)
            cache["auto"] = plan
            trace._batch("wide", plan, plan.candidate, "c" * 64, False, kernel)
        item = recorded()
        paths = item["paths"]
        paths.update(basis="operator", operator=paths.pop("warmup"))
        paths["operator"]["4"]["wide"] = {"c" * 64: 1}
        item["binaries"]["c" * 64] = 1
        item["binaries"]["b" * 64] -= 1
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)
        paths["capture_baseline"] = trace.fallbacks
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], {"4"})
        del item["binaries"]["c" * 64]
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)

    def test_warmup_before_capture_uses_same_live_batch_plan_and_complete_counts(self):
        class Batch:
            pass
        plan = Batch()
        plan.candidate, plan.baseline = Batch(), Batch()
        cache = {"base": plan.baseline}
        kernel = NS(device_caches={0: (cache,)})
        trace = CapturePaths({"small", "wide"}, {"1", "4"}, [])
        item = recorded()
        trace.warmup = item["paths"]["warmup"]
        trace.capture = item["paths"]["capture"]
        trace.warmup["4"]["wide"] = {"c" * 64: 1}
        trace.current = False, "4"
        trace._batch("wide", plan, plan.candidate, "c" * 64, False, kernel)
        trace.current = True, "4"
        trace._batch("wide", plan.baseline, plan.baseline, "b" * 64, True, kernel)
        with self.assertRaisesRegex(ValueError, "operator path changed"):
            trace.finish(2)
        cache["auto"] = plan
        trace._batch("wide", plan.baseline, plan.baseline, "b" * 64, True, kernel)
        self.assertFalse(trace.fallbacks)
        item["paths"] = trace.finish(2)
        item["binaries"]["c" * 64] = 1
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], {"4"})
        trace.warmup["4"]["wide"]["c" * 64] = 2
        with self.assertRaises(ValueError):
            trace.finish(2)
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)

    def test_batch_plan_is_not_the_selected_program(self):
        batch = NS(baseline=NS(hash="old"), candidate=NS(hash="new"), block_batching={},
                   hash="new", last_launch={"plan_id": "new", "runtime_status": "BASELINE_SELECTED",
                                           "owner": "baseline"})
        self.assertIs(dispatched_program(batch), batch.baseline)
        batch.last_launch.update(runtime_status="APPLIED", owner="block_batching")
        self.assertIs(dispatched_program(batch), batch.candidate)
        for change in (dict(plan_id="stale"), dict(runtime_status="EMPTY_GRID"),
                       dict(runtime_status="NOT_LAUNCHED"), dict(owner="baseline")):
            with patch.dict(batch.last_launch, change):
                self.assertIsNone(dispatched_program(batch))
        self.assertIs(dispatched_program(batch.candidate), batch.candidate)

    def test_strict_dense_capture_cannot_hide_a_missing_branch(self):
        item = recorded()
        paths = item["paths"]
        paths["basis"] = "complete"
        del paths["warmup"]
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)
        for name, shape, code in (("wide", "1", "b"), ("small", "4", "a")):
            paths["capture"][shape][name] = {code * 64: 1}
            item["captures"][name] += 1
            item["recordings"][shape][name] = 1
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], {"1", "4"})

    def test_operator_boundary_is_separate_from_serving(self):
        item = recorded()
        paths = item["paths"]
        paths["basis"] = "operator"
        paths["operator"] = paths.pop("warmup")
        for key in ("operator", "capture"):
            paths[key]["4"] = {}
        item["recordings"]["4"]["wide"] = item["captures"]["wide"] = 0
        item["parameters"] = {name: {"TILE": 8} for name in ("small", "wide")}
        item["launches"]["small"] += 1
        item["binaries"]["a" * 64] += 1
        paths["boundaries"] = {
            str(n): {"before": {name: {"f" * 64: 1}}, "after": {name: {code * 64: 1}}, "equal": True}
            for n, name, code in ((31, "small", "a"), (32, "wide", "b"))}
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], set())
        self.assertEqual(boundary_counts(item)[0]["wide"], 1)
        summary = {}
        _path_details(summary, [{"joint": item}], {"wide": {"expected": 0}})
        self.assertEqual(summary, {"path_basis": ["operator"], "operator_probe_rows": {"wide": [[32]]}})
        for attr, value in (("equal", False), ("after", {}), ("before", {"wide": {}})):
            with patch.dict(paths["boundaries"]["32"], {attr: value}), self.assertRaises(ValueError):
                recording_scope(item, {"1", "4"}, 2)
        del paths["boundaries"]["31"]
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)

    def test_independent_expected_counts(self):
        item = recorded()
        scope = recording_scope(item, {"1", "4"}, 2)
        self.assertEqual(scope, {"small": {"1"}, "wide": {"4"}, "helper": {"1", "4"}})

    def test_sparse_proof_cannot_cover_stale_or_missing_execution(self):
        for path, value in [
                (("paths", "warmup", "1"), {}),
                (("paths", "capture", "1"), {}),
                (("paths", "capture", "1", "small"), {"b" * 64: 2}),
                (("paths", "generation"), 0),
                (("recordings", "1", "helper"), 0),
                (("recordings", "4", "wide"), 0),
                (("recordings", "1", "small"), True),
                (("binaries", "a" * 64), 1),
                (("paths",), None)]:
            with self.subTest(path=path):
                item = recorded()
                row = item
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                with self.assertRaises(ValueError):
                    recording_scope(item, {"1", "4"}, 2)

    def test_absent_from_graph_still_needs_real_eager_hit(self):
        item = recorded()
        for name in ("capture", "warmup"):
            item["paths"][name]["4"] = {}
        item["recordings"]["4"]["wide"] = 0
        item["captures"]["wide"] = 0
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)
        item["eager_launches"] = {"wide": 1}
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], set())

    def test_strict_default_when_hooks_unavailable(self):
        item = recorded()
        del item["paths"]
        with self.assertRaises(ValueError):
            recording_scope(item, {"1", "4"}, 2)
        for row in item["recordings"].values():
            row.update(small=1, wide=1)
        self.assertEqual(recording_scope(item, {"1", "4"}, 2)["wide"], {"1", "4"})

    def test_expected_program_counts_exclude_other_branches(self):
        stats = [{"joint": recorded()}, {"joint": recorded()}]
        graph = {"rebuilds": 2, "shapes": [1, 4], "descriptors": {
            str(n): {"owner": "target", "kind": "full", "num_tokens": n, "fields": {"num_tokens": n}}
            for n in (1, 4)}}
        workers = [{"graph": graph}, {"graph": graph}]
        self.assertEqual(_recorded_programs(workers, stats, None), {
            "small": {"expected": 2, "hit": 2}, "wide": {"expected": 2, "hit": 2},
            "helper": {"expected": 4, "hit": 4}})
        stats[1]["joint"]["paths"]["generation"] = 1
        self.assertEqual(_recorded_programs(workers, stats, None), {})


class Hooks(unittest.TestCase):
    def setUp(self):
        self.descs = (Descriptor(4), Descriptor(4, num_reqs=2))
        self.m = manager(*self.descs)
        self.m._warmup_for_capture = lambda fn: fn()
        self.original = self.m._warmup_for_capture
        self.g = Graphs(NS(cudagraph_manager=self.m))
        self.member = NS(calls=0)
        self.joint = NS(in_graph=["a", "b"], launches={"a": 0, "b": 0})
        self.keep = lambda meta: None
        self.calls = {self.keep}
        chain = NS(add=self.calls.add, remove=self.calls.remove)
        triton = NS(knobs=NS(runtime=NS(launch_enter_hook=chain)))
        self.enterContextCompat(patch.dict(sys.modules, triton=triton))

    def enterContextCompat(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def observe(self):
        return observe_paths(self.joint, self.g.inventory, self.g.labels, [self.member])

    def invoke(self, symbol, stream=False, handle=37):
        self.member.calls += 1
        with self.joint.trace.launch() as frame:
            for cb in self.calls:
                cb(NS(data={"function": handle}, get=lambda: self.fail("ran lazy metadata")))
        self.joint.trace.note(symbol, NS(function=37), symbol * 64, stream, frame)

    def run_bucket(self, desc, expected, actual, handle=37):
        def forward():
            self.assertIsNotNone(desc)
            self.invoke(expected)
        self.m._warmup_for_capture(forward)
        self.joint.trace.begin(self.g.inventory.key("target", "full", desc))
        if actual:
            self.invoke(actual, True, handle)

    def tearDown(self):
        self.assertIs(self.m._warmup_for_capture, self.original)
        self.assertEqual(self.calls, {self.keep})
        self.assertIsNone(self.joint.trace)

    def test_same_size_different_descriptors_are_independent(self):
        with self.observe() as trace:
            self.run_bucket(self.descs[0], "a", "a")
            self.run_bucket(self.descs[1], "b", "b")
        evidence = trace.finish(3)
        self.assertEqual(evidence["capture"], evidence["warmup"])
        self.assertEqual(set(evidence["warmup"]), self.g.labels)
        self.assertEqual(len(self.g.labels), 2)

    def test_one_missing_capture_or_wrong_branch_never_credited_from_warmup(self):
        for kernel in ("a", None):
            with self.observe() as trace:
                self.run_bucket(self.descs[0], "a", "a")
                self.run_bucket(self.descs[1], "b", kernel)
            with self.assertRaisesRegex(ValueError, "path changed"):
                trace.finish(3)

    def test_stale_program_handle_and_observer_cleanup_on_error(self):
        with self.observe() as trace:
            self.run_bucket(self.descs[0], "a", "a", handle=12)
        with self.assertRaisesRegex(ValueError, "unverified Triton launch"):
            trace.finish(3)
        with self.assertRaisesRegex(RuntimeError, "interrupted"), self.observe():
            raise RuntimeError("interrupted")

    def test_no_descriptor_no_conditional_exception(self):
        with self.observe() as trace:
            self.m._warmup_for_capture(lambda: self.invoke("a"))
            trace.begin(next(iter(self.g.labels)))
        self.assertIsNone(trace.finish(3))

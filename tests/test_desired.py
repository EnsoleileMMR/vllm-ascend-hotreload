import unittest
from types import SimpleNamespace as NS
from vllm_ascend_hotreload.managed.desired import diff, view
from vllm_ascend_hotreload.managed.planner import Rejected, Plan
from vllm_ascend_hotreload.managed.profile import _startup_settings


class Desired(unittest.TestCase):
    def test_read_only_config_round_trip_and_partial_update(self):
        cfg = NS(model_config=NS(max_model_len=4096, enforce_eager=True, model="private/path"),
                 scheduler_config=NS(async_scheduling=False),
                 cache_config=NS(enable_prefix_caching=True, cache_dtype="auto", gpu_memory_utilization=0.875,
                                 kv_cache_memory_bytes=None, num_gpu_blocks=0, block_size=128))
        state = {"topology": {"tp": 2, "dp": 4, "ep": False, "pcp": 1},
                 "startup_settings": _startup_settings(cfg), "startup_limits": {"max_num_active_reqs": 8}}
        snapshot = view(state)
        self.assertNotIn("private/path", str(snapshot))
        self.assertNotIn("num_gpu_blocks", snapshot["settings"])
        self.assertNotIn("kv_cache_memory_bytes", snapshot["settings"])
        self.assertEqual(snapshot["settings"]["tensor_parallel_size"], 2)
        self.assertFalse(snapshot["settings"]["async_scheduling"])
        self.assertEqual(snapshot["settings"]["kv_cache_dtype"], "auto")
        self.assertIsNone(diff(snapshot, state))
        snapshot["settings"]["max_num_active_reqs"] = 4
        self.assertEqual(diff(snapshot, state), {"kind": "scheduler", "limits": {"max_num_active_reqs": 4}})

    def test_reject_whole_spec_by_highest_dependency_independent_of_order(self):
        state = {"topology": {"tp": 2, "ep": False}, "startup_settings": {"max_model_len": 4096}}
        fields = [("max_num_seqs", 4), ("kv_cache_dtype", "int8"), ("max_model_len", 8192),
                  ("tensor_parallel_size", 4), ("enable_expert_parallel", False)]
        for order in (fields, list(reversed(fields))):
            with self.assertRaises(Rejected) as e:
                diff({"settings": dict(order)}, state)
            self.assertEqual(e.exception.code, "REQUIRES_L6")
            self.assertEqual(e.exception.blocked, [
                {"setting": "tensor_parallel_size", "code": "REQUIRES_L6", "observed": True},
                {"setting": "max_model_len", "code": "REQUIRES_L5", "observed": True},
                {"setting": "kv_cache_dtype", "code": "UNSUPPORTED_L4", "observed": False},
            ])

    def test_no_boolean_coercion_or_inferred_noop(self):
        for key, value, code in [
            ("enable_expert_parallel", 1, "INVALID_SPEC"), ("tensor_parallel_size", True, "INVALID_SPEC"),
            ("max_model_len", 4096, "REQUIRES_L5"), ("enable_prefix_caching", False, "REQUIRES_L5"),
            ("gpu_memory_utilization", 1.01, "INVALID_SPEC"), ("enforce_eager", "true", "INVALID_SPEC"),
            ("dtype", "bfloat16", "COLD_START_REQUIRED"),
        ]:
            with self.subTest(key=key), self.assertRaises(Rejected) as exc:
                diff({"settings": {key: value}}, {"topology": {"tp": 1, "ep": True}})
            self.assertEqual(exc.exception.code, code)

    def test_partial_update_noop_and_canonical_limits(self):
        state = {"startup_limits": {"max_num_active_reqs": 8}}
        self.assertIsNone(diff({"settings": {"max_num_seqs": 8}}, state))
        desired = {"settings": {"max_num_seqs": 4},
                   "code": [{"target": "runner.sample", "kind": "python", "source": "observe"}],
                   "kernels": [{"site": "model.forward", "package": "a"*64}]}
        initial = diff(desired, state)
        self.assertEqual(initial["kind"], "batch")
        self.assertEqual(len(initial["changes"]), 3)
        state["publications"] = [{"request_id": "all", "spec": initial}]
        self.assertIsNone(diff(desired, state))
        self.assertEqual(view(state)["settings"], {"max_num_active_reqs": 4})
        self.assertEqual(view(state)["code"], desired["code"])
        self.assertEqual(view(state)["kernels"], desired["kernels"])
        self.assertIsNone(diff({}, state))

    def test_all_or_none_classification(self):
        for key, value, code in [
            ("tensor_parallel_size", 8, "REQUIRES_L6"), ("kv_cache_dtype", "int8", "UNSUPPORTED_L4"),
            ("max_num_seqs", True, "INVALID_SPEC"), ("unknown", 0, "UNKNOWN_SETTING")
        ]:
            with self.subTest(key=key), self.assertRaises(Rejected) as err:
                diff({"settings": {key: value}}, {})
            self.assertEqual(err.exception.code, code)

    def test_batch_union_of_targets(self):
        state = {"instance": "i", "revision": 2, "features": {}, "topology": {"tp": 2}}
        plan = Plan.create(state, {}, {"kind": "batch", "levels": ["L0", "L4"],
                                        "actions": [{"site": x} for x in
                                                    ("api.input", "runner.sample", "scheduler.limits")]}, "L4")
        self.assertEqual(plan.as_dict()["modify"], ["api", "engine", "worker:0", "worker:1"])

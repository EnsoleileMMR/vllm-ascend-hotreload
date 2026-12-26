"""Exercise the KV utility with a private, instrumentable multi-group pool."""

from itertools import cycle
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.test_live_scheduler import Core
from vllm_ascend_hotreload import live_scheduler
from vllm_ascend_hotreload.live.kv_quota import Quota


class Pool:
    enable_caching = enable_kv_cache_events = False
    metrics_collector = None

    def __init__(self, count):
        self.num_gpu_blocks = count
        self.blocks = [NS(block_id=i, ref_cnt=0, is_null=not i, block_hash=None,
                          prev_free_block=None, next_free_block=None) for i in range(count)]
        self.null_block = self.blocks[0]
        self.free = self.blocks[1:]
        self.free_block_queue = NS(iter_blocks_after=lambda cursor: iter(self.free))
        self._reuse_watchers = {}
        self.fault = None
        self.events = []

    def get_num_free_blocks(self):
        return len(self.free)

    def get_new_blocks(self, num_blocks):
        self.events.append(("take", num_blocks))
        if num_blocks > len(self.free):
            if self.fault == "overflow":
                return []
            if self.fault == "mutate_overflow":
                self.free.reverse()
            raise ValueError("too many blocks")
        result = self.free[:num_blocks]
        del self.free[:num_blocks]
        for block in result:
            block.ref_cnt = 1
        if self.fault == "after_take":
            raise RuntimeError("partial allocation")
        if self.fault == "duplicate":
            result[-1] = result[0]
        if self.fault == "held":
            result[-1] = self.blocks[1]
        if self.fault == "reused":
            result[-1] = self.blocks[21]
        if self.fault == "null":
            result[-1] = self.null_block
        if self.fault == "oob":
            result[-1].block_id = self.num_gpu_blocks
        if self.fault == "foreign":
            result[-1] = NS(**vars(result[-1]))
        return result

    def free_blocks(self, blocks):
        blocks = list(blocks)
        self.events.append(("free", len(blocks)))
        for block in blocks:
            if block.is_null or block.ref_cnt != 1:
                raise AssertionError("unknown or double free")
            block.ref_cnt = 0
        self.free[:0] = blocks
        if self.fault == "after_free":
            raise RuntimeError("partial free")


class Engine(Core):
    def __init__(self):
        super().__init__()
        self._kv_cache_reclaimable = False
        cfg, s = self.vllm_config, self.scheduler
        p = self.pool = Pool(101)
        cfg.parallel_config.decode_context_parallel_size = 1
        cfg.model_config.enable_sleep_mode = False
        cfg.model_config.max_model_len = s.max_model_len
        cfg.cache_config = NS(enable_prefix_caching=False, enable_extensible_kv_cache=False,
                              num_gpu_blocks=p.num_gpu_blocks)
        cfg.kv_transfer_config = None
        cfg.scheduler_config.async_scheduling = False
        s.defer_block_free = s.defer_async_loads = False
        s.deferred_frees, s.deferred_loads = [], {}
        s.sched_step_seq = s.processed_step_seq = 0
        s._inflight_prefills, s._parked_reservations, s._parked_reserved_blocks = set(), {}, 0
        s._kv_transfer_req_ids = set()
        s.aux_output_connector = None
        parts, groups = [], []
        # The four-token circular buffer consumes one block, NOT 4096/4.
        for i, (size, n) in enumerate(((4, 1), (1152, 4), *((4096, 1),) * 4)):
            groups.append(NS(host_resident=False, max_allocated_blocks_per_request=lambda cfg, n=n: n))
            parts.append(NS(block_pool=p, _null_block=p.null_block, kv_cache_group_id=i, block_size=size,
                            enable_caching=False, req_to_blocks={}, num_cached_block={}, _partial_hit_reqs={},
                            _pending_cow_copies=[], _pending_boundary_state_offloads=[]))
        s.kv_cache_config = NS(num_blocks=p.num_gpu_blocks, hisparse_host_num_blocks=None, kv_cache_groups=groups)
        s.kv_cache_manager = NS(coordinator=NS(single_type_managers=parts, block_pool=p),
                                block_pool=p, enable_caching=False, kv_cache_config=s.kv_cache_config,
                                reclaim_blocks=None, watermark_blocks=2)


live_scheduler._install(Engine)


class QuotaTest(unittest.TestCase):
    def setUp(self):
        mode = patch.dict("os.environ", VLLM_SERVER_DEV_MODE="0")
        mode.start()
        self.addCleanup(mode.stop)
        self.core = Engine()
        self.s, self.p = self.core.scheduler, self.core.pool
        self.manager = self.s.kv_cache_manager
        self.cfg = self.core.vllm_config
        self.q = Quota(self.core)

    def pause(self):
        self.core.pause_generation("wait", clear_cache=False)

    def test_plan_and_status_are_read_only_and_group_aware(self):
        state = json.loads(json.dumps(self.q.status()))
        self.assertTrue(state["supported"], state)
        self.assertFalse(state["quarantined"] or state["observing"])
        self.assertEqual(state["physical_blocks"], 101)
        self.assertEqual(state["null_blocks"], 1)
        self.assertEqual(state["minimum"], 8 * 9 + 2)
        self.assertEqual([g["max_blocks_per_request"] for g in state["groups"]], [1, 4, 1, 1, 1, 1])
        self.assertEqual(self.q.plan(74), 74)
        self.assertEqual(self.q.plan(100), 100)
        for invalid in (0, 73, 101, -1, 1.0, True, "80", None, 10**30):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "KV_RANGE"):
                self.q.plan(invalid)
        self.assertEqual(self.q.status(), state)
        self.assertNotIn("get_new_blocks", vars(self.p))
        self.assertEqual(self.p.events, [])

    def test_quota_holds_real_blocks_and_restores_exact_owner_and_order(self):
        original = self.p.get_new_blocks
        original_ids = [id(b) for b in self.p.free]
        self.pause()
        for target in (80, 80, 74, 83, 100):
            state = self.q.set_limit(target)
            self.assertTrue(state["supported"])
            self.assertEqual(state["free_blocks"], target)
            self.assertEqual(state["held_blocks"], 100 - target)
            self.assertEqual(state["request_used_blocks"], 0)
            self.assertEqual(state["observing"], target < 100)
            self.assertEqual(self.cfg.cache_config.num_gpu_blocks, 101)
            self.assertIs(self.s.kv_cache_manager, self.manager)
            self.assertIs(self.manager.block_pool, self.p)
            self.assertEqual(self.p.null_block.ref_cnt, 0)
        self.assertEqual([id(b) for b in self.p.free], original_ids)
        self.assertEqual(self.p.get_new_blocks, original)
        self.assertNotIn("get_new_blocks", vars(self.p))

    def test_real_allocations_observe_high_ids_and_exclude_held_ids(self):
        self.pause()
        self.q.set_limit(80)
        self.q.reset_metrics()
        self.core.resume_scheduler()
        a = self.p.get_new_blocks(25)
        b = self.p.get_new_blocks(num_blocks=55)
        self.assertEqual({block.block_id for block in a + b}, set(range(21, 101)))
        state = self.q.status()
        self.assertEqual(state["request_used_blocks"], 80)
        self.assertEqual(state["free_blocks"], 0)
        self.p.free_blocks(b)
        self.p.free_blocks(a)
        self.pause()
        state = self.q.finish_metrics()
        self.assertTrue(state["observing"])
        self.assertEqual(state["request_used_blocks"], 0)
        self.assertEqual(state["metrics"], dict(allocations=2, issued_blocks=80, peak_in_use=80,
                                                min_free=0, max_block_id=100, violations=0, observation_errors=0))
        self.assertEqual(self.q.set_limit(80), state)
        self.assertFalse(self.q.set_limit(100)["observing"])

    def test_temporary_baseline_observer_uninstalls_and_keeps_snapshot(self):
        self.pause()
        self.assertTrue(self.q.reset_metrics()["observing"])
        wrapped = self.p.get_new_blocks
        self.p.free_blocks(wrapped(3))
        result = self.q.finish_metrics()
        self.assertFalse(result["observing"])
        self.assertNotIn("get_new_blocks", vars(self.p))
        self.p.free_blocks(self.p.get_new_blocks(4))
        self.assertEqual(self.q.status()["metrics"]["issued_blocks"], 3)
        with self.assertRaisesRegex(RuntimeError, "INACTIVE"):
            wrapped(1)
        self.assertEqual(self.q.reset_metrics()["metrics"]["issued_blocks"], 0)
        self.q.finish_metrics()

    def test_real_probe_rejects_overflow_preserves_ownership_and_does_not_count_traffic(self):
        self.pause()
        for limit in (100, 74, 100):
            self.q.set_limit(limit)
            before = self.q.status()
            result = self.q.probe_capacity()
            self.assertEqual(result, dict(kv_allocatable_blocks=limit, overflow_rejected=True,
                                          issued_blocks=limit, free_before=limit, free_after=limit,
                                          held_blocks=100 - limit, max_block_id=100, disjoint=True))
            self.assertEqual(self.q.status(), before)
            self.assertEqual(self.p.events[-3:], [("take", limit + 1), ("take", limit), ("free", limit)])

    def test_malformed_or_incompatible_profiles_refuse_without_mutation(self):
        first = self.manager.coordinator.single_type_managers[0]
        group = self.s.kv_cache_config.kv_cache_groups[0]
        for obj, field, value in (
            (self.cfg.parallel_config, "pipeline_parallel_size", 2),
            (self.cfg.parallel_config, "decode_context_parallel_size", 2),
            (self.cfg.model_config, "enable_sleep_mode", True),
            (self.cfg.model_config, "max_model_len", 1024),
            (self.cfg.cache_config, "enable_prefix_caching", True),
            (self.cfg.cache_config, "enable_extensible_kv_cache", True),
            (self.cfg.scheduler_config, "async_scheduling", True),
            (self.cfg, "kv_transfer_config", object()),
            (self.cfg, "speculative_config", object()),
            (self.s, "connector", object()),
            (self.s, "aux_output_connector", object()),
            (self.s.kv_cache_config, "hisparse_host_num_blocks", 64),
            (self.manager, "reclaim_blocks", object()),
            (self.manager, "watermark_blocks", 29),
            (self.p, "metrics_collector", object()),
            (self.p, "_reuse_watchers", {1: object()}),
            (self.p, "enable_caching", True),
            (first, "block_pool", Pool(101)),
            (group, "host_resident", True),
            (group, "max_allocated_blocks_per_request", lambda cfg: 0),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                q = Quota(self.core)
                self.assertFalse(q.status()["supported"])
                with self.assertRaises(ValueError):
                    q.set_limit(80)
        with patch.dict("os.environ", VLLM_SERVER_DEV_MODE="1"):
            self.assertEqual(Quota(self.core).status()["reason"], "KV_MAINTENANCE")
        self.assertFalse(Quota(NS()).status()["supported"])
        self.assertEqual(self.p.events, [])
        self.assertNotIn("get_new_blocks", vars(self.p))

    def test_wait_and_hidden_reservations_must_be_drained(self):
        for mode in ("abort", "keep", "wait"):
            self.core.pause_generation(mode)
            if mode == "wait":
                self.core.resume_scheduler()
            for op in (lambda: self.q.set_limit(80), self.q.reset_metrics, self.q.probe_capacity):
                with self.assertRaisesRegex(ValueError, "NOT_DRAINED"):
                    op()
        self.pause()
        for field, value in (("deferred_frees", [1]), ("deferred_loads", {"r": None}),
                             ("_inflight_prefills", {1}), ("_parked_reservations", {"r": None}),
                             ("_parked_reserved_blocks", 1), ("_kv_transfer_req_ids", {"r"}),
                             ("sched_step_seq", 1), ("requests", {"r": None})):
            with patch.object(self.s, field, value), self.assertRaisesRegex(ValueError, "NOT_DRAINED"):
                self.q.set_limit(80)
        self.assertEqual(self.p.events, [])

    def test_invalid_live_issuance_never_reaches_the_worker(self):
        for fault in ("duplicate", "held", "reused", "null", "oob", "foreign", "after_take"):
            with self.subTest(fault=fault):
                core = Engine()
                core.pause_generation("wait", False)
                q = Quota(core)
                q.set_limit(80)
                if fault == "reused":
                    self.assertEqual(core.pool.get_new_blocks(1)[0].block_id, 21)
                core.pool.fault = fault
                with self.assertRaises(RuntimeError):
                    core.pool.get_new_blocks(2)
                result = q.status()
                self.assertTrue(result["quarantined"])
                self.assertFalse(result["supported"])
                m = result["metrics"]
                self.assertEqual(m["violations"] + m["observation_errors"], 1)
                with self.assertRaises(RuntimeError):
                    q.set_limit(100)

    def test_unknown_write_or_probe_outcomes_are_sticky(self):
        for fault in ("after_take", "after_free", "overflow", "mutate_overflow"):
            with self.subTest(fault=fault):
                core = Engine()
                core.pause_generation("wait", False)
                q = Quota(core)
                q.set_limit(80)
                core.pool.fault = fault
                with self.assertRaises(RuntimeError):
                    if fault.startswith("after"):
                        q.set_limit(74 if fault == "after_take" else 100)
                    else:
                        q.probe_capacity()
                self.assertTrue(q.status()["quarantined"])
                with self.assertRaises(RuntimeError):
                    q.plan(100)

    def test_queue_cycle_and_hidden_request_references_are_fatal(self):
        self.pause()
        self.p.free_block_queue.iter_blocks_after = lambda cursor: cycle(self.p.free)
        with self.assertRaises(RuntimeError):
            self.q.set_limit(80)
        self.assertTrue(self.q.status()["quarantined"])
        core = Engine()
        core.pause_generation("wait", False)
        q = Quota(core)
        core.scheduler.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks["r"] = []
        with self.assertRaises(RuntimeError):
            q.reset_metrics()
        self.assertTrue(q.status()["quarantined"])

    def test_drift_or_foreign_writer_cannot_be_overwritten(self):
        self.pause()
        self.q.set_limit(80)
        self.assertEqual(Quota(self.core).status()["reason"], "KV_OTHER_OWNER")
        foreign = self.p.get_new_blocks = lambda count: []
        self.assertTrue(self.q.status()["quarantined"])
        with self.assertRaises(RuntimeError):
            self.q.set_limit(100)
        self.assertIs(self.p.get_new_blocks, foreign)
        for fault in ("lost_hold", "manager", "pool"):
            with self.subTest(fault=fault):
                core = Engine()
                core.pause_generation("wait", False)
                q = Quota(core)
                q.set_limit(80)
                if fault == "lost_hold":
                    core.pool.blocks[1].ref_cnt = 0
                elif fault == "manager":
                    core.scheduler.kv_cache_manager = NS()
                else:
                    core.scheduler.kv_cache_manager.block_pool = Pool(101)
                self.assertTrue(q.status()["quarantined"])

    def test_missing_metadata_and_lost_ownership_are_detected(self):
        del self.manager.watermark_blocks
        self.assertEqual(Quota(self.core).status()["reason"], "KV_MISSING_WATERMARK_BLOCKS")
        self.manager.watermark_blocks = 2
        del self.s.deferred_frees
        self.assertEqual(Quota(self.core).status()["reason"], "KV_MISSING_DEFERRED_FREES")
        self.s.deferred_frees = []
        self.pause()
        self.q.set_limit(80)
        self.p.get_new_blocks(1)
        state = self.q.status()
        self.assertEqual(state["reason"], "KV_DRAIN_ACCOUNTING")
        self.assertTrue(state["quarantined"])

    def test_live_utility_keeps_quota_independent_of_scheduler_settings(self):
        call = self.core.rsi_scheduler
        self.pause()
        basic = call({"action": "status"})
        self.assertFalse(hasattr(self.core, "_rsi_quota"))
        self.assertTrue(call({"action": "kv_plan", "limit": 80})["ok"])
        self.assertNotIn("get_new_blocks", vars(self.p))
        self.assertEqual(call({"action": "kv_set", "previous": 100, "limit": 80})["value"]["held_blocks"], 20)
        self.assertTrue(call({"action": "kv_probe"})["value"]["overflow_rejected"])
        self.assertTrue(call({"action": "kv_start"})["value"]["observing"])
        self.core.resume_scheduler()
        self.p.free_blocks(self.p.get_new_blocks(7))
        self.pause()
        info = call({"action": "kv_finish"})["value"]
        self.assertEqual(info["metrics"]["issued_blocks"], 7)
        self.assertEqual(call({"action": "kv_set", "previous": 80, "limit": 100})["value"]["held_blocks"], 0)
        self.assertFalse(call({"action": "kv_status"})["value"]["observing"])
        self.assertEqual(call({"action": "status"}), basic)


if __name__ == "__main__":
    unittest.main()

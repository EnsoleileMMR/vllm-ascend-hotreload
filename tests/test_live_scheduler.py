"""CPU contract tests for the EngineCore utility. No vLLM import required."""

from concurrent.futures import Future
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload import live_scheduler as live


class Scheduler:
    def __init__(self):
        self.scheduler_config = NS(
            max_num_seqs=8,
            max_num_active_seqs=None,
            max_num_batched_tokens=2048,
            max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,
            long_prefill_token_threshold_adaptive=False,
            enable_chunked_prefill=True,
            disable_chunked_mm_input=False,
        )
        self.adaptive_long_prefill_threshold = False
        self.max_num_active_reqs = 8
        self.max_num_scheduled_tokens = 2048
        self.max_model_len = 4096
        self.need_mamba_block_aligned_split = False
        self.connector = self.ec_connector = None
        self.requests = {}
        self.running = []
        self.waiting = []
        self.num_waiting_for_streaming_input = 0
        self.pause_state = NS(name="UNPAUSED")

    def get_request_counts(self):
        return len(self.running), len(self.waiting)

    def schedule(self, requests, tokens=0):
        self.running = list(range(min(self.max_num_active_reqs, requests)))
        return NS(total_num_scheduled_tokens=min(tokens, self.max_num_scheduled_tokens))


class Core:
    def __init__(self):
        self.scheduler = Scheduler()
        self.vllm_config = NS(
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, nnodes=1),
            model_config=NS(multimodal_config=None),
            scheduler_config=self.scheduler.scheduler_config,
            speculative_config=None,
        )
        self.scheduler.vllm_config = self.vllm_config
        self.reject_new_requests = False
        self._checkpoint_state = NS(name="RUNNING")
        self.model_executor = NS(is_sleeping=False)
        self.batch_queue = self.deferred_step = self.future = None
        self.busy = False

    def has_work(self):
        return self.busy

    def is_running(self):
        return True

    def pause_generation(self, mode="abort", clear_cache=True):
        self.reject_new_requests = mode != "keep"
        self.scheduler.pause_state.name = "PAUSED_NEW" if self.reject_new_requests else "PAUSED_ALL"
        return self.future

    def resume_scheduler(self):
        self.reject_new_requests = False
        self.scheduler.pause_state.name = "UNPAUSED"


class LiveScheduler(unittest.TestCase):
    def setUp(self):
        class Engine(Core):
            pass

        live._install(Engine)
        self.core = Engine()
        self.s = self.core.scheduler

    def call(self, action="status", epoch=0, **kwargs):
        if action != "status":
            kwargs["expected_epoch"] = epoch
        result = self.core.rsi_scheduler(dict(action=action, **kwargs))
        return json.loads(json.dumps(result))

    def test_register_opt_in_idempotence_and_method_conflict(self):
        class Engine(Core):
            pass

        with patch.dict(sys.modules, {"vllm.v1.engine.core": NS(EngineCoreProc=Engine)}), patch.dict(
            "os.environ", {"RSI_LIVE_SCHEDULER": "0"}
        ) as env:
            live.register()
            self.assertFalse(hasattr(Engine, "rsi_scheduler"))
            env["RSI_LIVE_SCHEDULER"] = "1"
            live.register()
            self.assertTrue(Engine().rsi_scheduler({"action": "status"})["ok"])
        pause = type(self.core).pause_generation
        live._install(type(self.core))
        self.assertIs(type(self.core).pause_generation, pause)
        with self.assertRaises(RuntimeError):
            live._install(type("Conflict", (Core,), {"rsi_scheduler": print}))

    def test_wait_is_required_even_when_idle(self):
        self.assertFalse(self.call()["drained"])
        for mode in ("abort", "keep", "wait"):
            self.core.pause_generation(mode)
            if mode == "wait":
                self.assertTrue(self.call()["drained"])
                self.core.resume_scheduler()
            result = self.call("apply", max_num_active_reqs=2)
            self.assertEqual(result["code"], "NOT_DRAINED")
            self.assertEqual(result["max_num_active_reqs"], 8)

    def test_wait_future_must_complete_successfully(self):
        for failure in ("cancel", "exception", None):
            self.core.future = Future()
            future = self.core.pause_generation("wait")
            self.assertIs(future, self.core.future)
            self.assertFalse(self.call()["drained"])
            if failure == "cancel":
                future.cancel()
            elif failure == "exception":
                future.set_exception(RuntimeError("device unavailable"))
            else:
                future.set_result(None)
            self.assertEqual(self.call()["drained"], failure is None)

    def test_hidden_queues_and_external_pauses_are_not_drained(self):
        self.core.pause_generation("wait")
        for owner, field, value in (
            (self.core, "busy", True),
            (self.core, "batch_queue", [1]),
            (self.core, "deferred_step", object()),
            (self.core, "reject_new_requests", False),
            (self.core.model_executor, "is_sleeping", True),
            (self.core._checkpoint_state, "name", "PREPARING"),
            (self.s, "waiting", [1]),
            (self.s, "requests", {"1": object()}),
            (self.s, "num_waiting_for_streaming_input", 1),
            (self.s, "running", [1]),
            (self.s.pause_state, "name", "PAUSED_ALL"),
        ):
            with self.subTest(field=field), patch.object(owner, field, value):
                self.assertEqual(self.call("apply", max_num_active_reqs=2)["code"], "NOT_DRAINED")
                self.assertEqual(self.call("reset_metrics")["code"], "NOT_DRAINED")

    def test_plan_apply_measure_rollback(self):
        limits = dict(max_num_active_reqs=2, max_num_scheduled_tokens=512)
        initial = self.call()
        plan = self.call("plan", **limits)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["target"], limits)
        self.assertEqual(self.call(), initial)
        for epoch, target, active, tokens in [
            (0, limits, 2, 512),
            (1, dict(max_num_scheduled_tokens=1152), 2, 1152),
            (2, None, 2, 512),
            (3, None, 8, 2048),
        ]:
            self.core.pause_generation("wait")
            result = self.call("apply", epoch, **target) if target else self.call("rollback", epoch)
            self.assertTrue(result["ok"])
            self.assertEqual(result["epoch"], epoch + 1)
            self.assertEqual(result["metrics"]["steps"], 0)
            self.assertEqual(result["capacity"], initial["capacity"])
            self.assertEqual(self.call("rollback", epoch)["code"], "STALE")
            self.core.resume_scheduler()
            self.s.schedule(0, 0)
            self.s.schedule(8, tokens=2048)
            self.s.schedule(1, 7)
            self.s.running.clear()
            metrics = self.call()["metrics"]
            self.assertEqual(metrics["steps"], 2)
            self.assertEqual(metrics["peak_active_reqs"], active)
            self.assertEqual(metrics["peak_scheduled_tokens"], tokens)
            self.assertEqual(metrics["total_scheduled_tokens"], tokens + 7)
            self.assertEqual(metrics["token_limit_hits"], 1)
            self.assertEqual(metrics["admission_limit_hits"], 1)
            self.assertEqual(metrics["limit_violations"], 0)
            self.assertEqual(metrics["observation_errors"], 0)
        self.core.pause_generation("wait")
        self.assertEqual(self.call("rollback", 4)["code"], "NO_HISTORY")
        self.assertEqual(self.call("reset_metrics", 4)["metrics"]["steps"], 0)
        self.assertEqual(self.call()["epoch"], 4)

    def test_bad_requests_preserve_limits(self):
        self.core.pause_generation("wait")
        baseline = self.call()
        for params in (
            {},
            {"max_num_batched_tokens": 128},
            {"max_num_active_reqs": True},
            {"max_num_active_reqs": None},
            {"max_num_active_reqs": -2},
            {"max_num_active_reqs": 9},
            {"max_num_scheduled_tokens": 7},
            {"max_num_scheduled_tokens": 2049},
            {"max_num_active_reqs": 8},
            {"max_num_scheduled_tokens": "512"},
            {"max_num_scheduled_tokens": 512, "arbitrary": True},
        ):
            with self.subTest(params=params):
                self.assertFalse(self.call("apply", **params)["ok"])
                self.assertEqual(self.call(), baseline)
        for epoch in (None, False, "0", -1):
            self.assertEqual(self.call("apply", epoch, max_num_active_reqs=1)["code"], "STALE")
        self.assertFalse(self.call("rollback", max_num_active_reqs=2)["ok"])
        self.assertFalse(self.call("execute")["ok"])

    def test_prefill_independent_plan_and_undo_preserve_shared_configuration(self):
        config = self.s.scheduler_config
        config.long_prefill_token_threshold = 768
        startup = vars(config).copy()
        limits = {"max_num_active_reqs": 8, "max_num_scheduled_tokens": 2048}
        change = {"long_prefill_token_threshold": 512}
        plan = self.call("plan", **change)
        self.assertEqual(plan["target"], {**limits, **change})
        self.assertEqual(plan["capacity"], limits)
        self.assertEqual(plan["long_prefill_token_threshold"], 768)
        self.assertEqual(self.call("apply", **change)["code"], "NOT_DRAINED")
        self.assertEqual(vars(config), startup)
        self.core.pause_generation("wait")
        for epoch, action, threshold, params in (
            (0, "apply", 512, change),
            (1, "apply", 0, {"long_prefill_token_threshold": 0}),
            (2, "rollback", 512, {}),
            (3, "rollback", 768, {}),
        ):
            result = self.call(action, epoch, **params)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["long_prefill_token_threshold"], threshold)
            self.assertEqual(result["epoch"], epoch + 1)
            self.assertIs(self.core.vllm_config.scheduler_config, config)
            self.assertIs(self.s.scheduler_config, config)
            self.assertEqual(vars(config), {**startup, "long_prefill_token_threshold": threshold})
            self.assertEqual(live._limits(self.s), (8, 2048))
        self.assertEqual(self.call()["depth"], 0)
        self.assertEqual(self.call("plan", 4, max_num_scheduled_tokens=512)["target"],
                         {**limits, "max_num_scheduled_tokens": 512})

    def test_prefill_and_step_limits_share_one_rollback(self):
        self.core.pause_generation("wait")
        change = dict(max_num_active_reqs=2, max_num_scheduled_tokens=1024, long_prefill_token_threshold=512)
        self.assertEqual(self.call("plan", **change)["target"], change)
        applied = self.call("apply", **change)
        self.assertEqual((applied["epoch"], applied["depth"]), (1, 1))
        self.assertEqual(live._settings(self.s), (2, 1024, 512))
        self.assertTrue(self.call("rollback", 1)["ok"])
        self.assertEqual(live._settings(self.s), (8, 2048, 0))

    def test_prefill_requires_observable_change(self):
        self.core.pause_generation("wait")
        before = self.call()
        for value in (-1, 0, 2048, 4096, 512.0, False, True, None, "512"):
            with self.subTest(value=value):
                self.assertFalse(self.call("apply", long_prefill_token_threshold=value)["ok"])
                self.assertEqual(self.call(), before)
        self.assertEqual(self.call("plan", max_num_scheduled_tokens=512, long_prefill_token_threshold=512)["code"],
                         "PREFILL_RANGE")
        with patch.object(self.s, "max_model_len", 256):
            self.assertEqual(self.call("plan", long_prefill_token_threshold=256)["code"], "PREFILL_RANGE")
        self.assertTrue(self.call("apply", max_num_scheduled_tokens=768)["ok"])
        self.assertEqual(self.call("plan", 1, long_prefill_token_threshold=768)["code"], "PREFILL_RANGE")
        self.assertTrue(self.call("apply", 1, long_prefill_token_threshold=1)["ok"])
        self.assertEqual(self.call("rollback", 2)["long_prefill_token_threshold"], 0)
        self.assertEqual(live._limits(self.s), (8, 768))

    def test_two_limit_adapter_does_not_gain_an_unusable_prefill_field(self):
        del self.s.scheduler_config.long_prefill_token_threshold
        del self.s.vllm_config
        del self.core.vllm_config.scheduler_config
        self.core.pause_generation("wait")
        self.assertEqual(self.call("plan", long_prefill_token_threshold=512)["code"], "PREFILL_UNSUPPORTED")
        limits = {"max_num_active_reqs": 2, "max_num_scheduled_tokens": 512}
        self.assertEqual(self.call("plan", **limits)["target"], limits)
        self.assertTrue(self.call("apply", **limits)["ok"])
        self.assertTrue(self.call("rollback", 1)["ok"])
        self.assertFalse(hasattr(self.s.scheduler_config, "long_prefill_token_threshold"))

    def test_prefill_rejects_incompatible_schedulers_and_unsplittable_inputs(self):
        self.core.pause_generation("wait")
        config = self.s.scheduler_config
        request = {"long_prefill_token_threshold": 512}
        for owner, field, value, reason in (
            (config, "enable_chunked_prefill", False, "PREFILL_UNSUPPORTED"),
            (config, "async_scheduling", True, "PREFILL_SCHEDULER"),
            (config, "scheduler_cls", "custom.Scheduler", "PREFILL_SCHEDULER"),
            (self.s, "_balance_enabled", True, "PREFILL_SCHEDULER"),
            (config, "long_prefill_token_threshold_adaptive", True, "ADAPTIVE_PREFILL"),
            (self.s, "adaptive_long_prefill_threshold", True, "ADAPTIVE_PREFILL"),
            (config, "max_num_partial_prefills", 2, "PARTIAL_PREFILL_QUOTA"),
            (config, "max_long_partial_prefills", 2, "PARTIAL_PREFILL_QUOTA"),
            (self.s, "num_prefill_lookahead", 2, "PREFILL_UNSUPPORTED"),
            (self.s, "is_encoder_decoder", True, "PREFILL_UNSUPPORTED"),
            (self.s, "need_mamba_block_aligned_split", True, "MAMBA_ALIGNMENT"),
        ):
            with self.subTest(field=field), patch.object(owner, field, value, create=True):
                self.assertEqual(self.call("apply", **request)["code"], reason)
                self.assertEqual(self.call()["epoch"], 0)
        config.disable_chunked_mm_input = True
        mm = self.core.vllm_config.model_config.multimodal_config = NS(language_model_only=False)
        self.assertEqual(self.call("plan", **request)["code"], "UNSPLITTABLE_MEDIA")
        mm.language_model_only = True
        self.assertTrue(self.call("plan", **request)["ok"])
        config.scheduler_cls = "vllm.v1.core.sched.scheduler.Scheduler"
        self.assertTrue(self.call("plan", **request)["ok"])

    def setup_wave(self, threshold):
        # Mirror vLLM: eligibility is sampled before admission and request
        # counters have advanced by the time the output reaches the observer.
        def schedule(rows):
            counts = {}
            self.s.requests.clear()
            for rid, (prompt, start, count) in enumerate(rows):
                self.s.requests[rid] = NS(num_prompt_tokens=prompt, num_computed_tokens=start + count,
                                          is_prefill_chunk=start + count < prompt)
                counts[rid] = count
            self.s.waiting.clear()
            self.s.running = list(self.s.requests)
            return NS(total_num_scheduled_tokens=sum(counts.values()), num_scheduled_tokens=counts)

        self.s.schedule = schedule
        self.core.pause_generation("wait")
        if threshold:
            self.assertTrue(self.call("apply", long_prefill_token_threshold=threshold)["ok"])
        else:
            self.call()
        self.core.resume_scheduler()

    def wave(self, *rows, eligible=None):
        self.s.running.clear()
        self.s.waiting = list(range(len(rows) if eligible is None else eligible))
        self.s.schedule(rows)
        return self.call()["metrics"]

    def test_prefill_peak_distinguishes_budget_and_sole_request(self):
        self.setup_wave(512)
        # One partial chunk, one final prompt chunk and one decode.
        m = self.wave((1377, 0, 512), (1024, 512, 512), (11, 11, 1))
        self.assertEqual(m["peak_scheduled_tokens"], 1025)
        self.assertEqual(m["peak_contended_prefill_tokens"], 512)
        self.assertEqual(m["prefill_limit_hits"], 2)
        m = self.wave((1377, 0, 1377))
        self.assertEqual(m["peak_prefill_tokens"], 1377)
        self.assertEqual(m["peak_contended_prefill_tokens"], 512)
        self.assertEqual(m["prefill_limit_violations"], 0)
        self.assertEqual(m["limit_violations"], 0)
        self.assertEqual(m["observation_errors"], 0)

    def test_prefill_violation_counts_requests_and_steps_before_queue_changes(self):
        self.setup_wave(512)
        self.wave((1377, 0, 513), eligible=2)
        m = self.wave((1030, 0, 514), (1028, 512, 516))
        self.assertEqual(m["peak_contended_prefill_tokens"], 516)
        self.assertEqual(m["prefill_limit_violations"], 3)
        self.assertEqual(m["limit_violations"], 2)
        self.assertEqual(m["prefill_limit_hits"], 0)
        self.assertEqual(m["observation_errors"], 0)

    def test_prefill_baseline_measures_prompt_only_without_cap(self):
        self.setup_wave(0)
        m = self.wave((1377, 0, 1377), (1377, 0, 671))
        self.assertEqual(m["peak_contended_prefill_tokens"], 1377)
        self.assertEqual(m["peak_scheduled_tokens"], 2048)
        self.assertEqual(m["prefill_limit_hits"], 0)
        self.assertEqual(m["limit_violations"], 0)
        m = self.wave((10, 10, 1), (65, 65, 1))
        self.assertEqual(m["peak_prefill_tokens"], 1377)
        self.assertEqual(m["observation_errors"], 0)

    def test_existing_adaptive_cap_does_not_report_false_violations(self):
        self.s.adaptive_long_prefill_threshold = True
        self.s.scheduler_config.long_prefill_token_threshold_adaptive = True
        self.s.scheduler_config.long_prefill_token_threshold = 256
        self.setup_wave(0)
        m = self.wave((1377, 0, 1024), (1377, 0, 1024))
        self.assertEqual(m["peak_contended_prefill_tokens"], 1024)
        self.assertEqual(m["prefill_limit_hits"], 2)
        self.assertEqual(m["limit_violations"], 0)

    def test_prefill_metadata_loss_is_visible_without_breaking_inference(self):
        output = NS(total_num_scheduled_tokens=512, num_scheduled_tokens={"lost": 512})
        self.s.schedule = lambda: output
        self.core.pause_generation("wait")
        self.assertTrue(self.call("apply", long_prefill_token_threshold=512)["ok"])
        self.core.resume_scheduler()
        self.assertIs(self.s.schedule(), output)
        del output.num_scheduled_tokens
        self.assertIs(self.s.schedule(), output)
        self.assertEqual(self.call()["metrics"]["observation_errors"], 2)

    def test_prefill_settings_and_reference_drift_are_fatal(self):
        for field in ("value", "controller", "scheduler"):
            with self.subTest(field=field):
                engine = type(self.core)()
                engine.rsi_scheduler({"action": "status"})
                cfg = engine.scheduler.scheduler_config
                if field == "value":
                    cfg.long_prefill_token_threshold = False  # False == 0 is not a valid setting.
                elif field == "controller":
                    engine.vllm_config.scheduler_config = NS(**vars(cfg))
                else:
                    engine.scheduler.scheduler_config = NS(**vars(cfg))
                self.assertEqual(engine.rsi_scheduler({"action": "status"})["code"], "QUARANTINED")

    def test_partial_prefill_write_is_reverted(self):
        self.core.pause_generation("wait")
        initial = self.call()
        state = self.core._rsi_live_limits
        original = state._write

        def fail(target):
            original(target)
            if target[2] == 512:
                raise RuntimeError("readback failed")

        with patch.object(state, "_write", fail):
            self.assertEqual(self.call("apply", long_prefill_token_threshold=512)["code"], "WRITE_REJECTED")
        self.assertEqual(self.call(), initial)
        self.assertEqual(self.s.scheduler_config.long_prefill_token_threshold, 0)

    def test_full_stack_never_evicts_the_original_limits(self):
        self.core.pause_generation("wait")
        for epoch in range(32):
            self.assertTrue(self.call("apply", epoch, max_num_active_reqs=1 + epoch % 2)["ok"])
        self.assertEqual(self.call("apply", 32, max_num_active_reqs=3)["code"], "HISTORY_FULL")
        for epoch in range(32, 64):
            self.assertTrue(self.call("rollback", epoch)["ok"])
        self.assertEqual(self.call()["depth"], 0)
        self.assertEqual(live._limits(self.s), (8, 2048))

    def test_limits_do_not_exceed_explicit_startup_caps(self):
        self.s.max_num_active_reqs = self.s.scheduler_config.max_num_active_seqs = 4
        self.s.max_num_scheduled_tokens = self.s.scheduler_config.max_num_scheduled_tokens = 1024
        self.assertEqual(self.call("plan", max_num_scheduled_tokens=1152)["code"], "CAPACITY")
        self.assertEqual(self.call("plan", max_num_active_reqs=5)["code"], "CAPACITY")
        self.s.scheduler_config.enable_chunked_prefill = False
        self.assertEqual(self.call("plan", max_num_scheduled_tokens=512)["code"], "TOKEN_BUDGET")
        self.s.scheduler_config.enable_chunked_prefill = True
        self.s.need_mamba_block_aligned_split = True
        self.assertEqual(self.call("plan", max_num_scheduled_tokens=512)["code"], "MAMBA_ALIGNMENT")
        self.s.need_mamba_block_aligned_split = False
        self.s.scheduler_config.disable_chunked_mm_input = True
        self.core.vllm_config.model_config.multimodal_config = NS(language_model_only=False)
        self.assertEqual(self.call("plan", max_num_scheduled_tokens=512)["code"], "UNSPLITTABLE_MEDIA")
        self.assertTrue(self.call("plan", max_num_active_reqs=2)["ok"])

    def test_unsupported_topologies_and_connectors(self):
        parallel = self.core.vllm_config.parallel_config
        for owner, field, value in (
            (parallel, "data_parallel_size", 2),
            (parallel, "pipeline_parallel_size", 2),
            (parallel, "nnodes", 2),
            (self.core.vllm_config, "speculative_config", object()),
            (self.s, "connector", object()),
            (self.s, "ec_connector", object()),
        ):
            with patch.object(owner, field, value):
                self.assertEqual(self.call()["code"], "UNSUPPORTED_ENGINE")
        self.assertNotIn("schedule", vars(self.s))

    def test_unsolicited_change_is_not_adopted(self):
        self.call()
        self.s.max_num_active_reqs = 7
        self.assertEqual(self.call()["code"], "QUARANTINED")
        self.s.max_num_active_reqs = 8
        self.assertEqual(self.call()["code"], "QUARANTINED")

    def test_partial_write_is_reverted_or_quarantined(self):
        self.core.pause_generation("wait")
        self.call()
        state = self.core._rsi_live_limits
        write = state._write

        def fail_second(target):
            self.s.max_num_active_reqs = target[0]
            if target[1] == 512:
                raise RuntimeError("second field rejected")
            write(target)

        params = {"max_num_active_reqs": 2, "max_num_scheduled_tokens": 512}
        with patch.object(state, "_write", fail_second):
            self.assertEqual(self.call("apply", **params)["code"], "WRITE_REJECTED")
        self.assertEqual(self.call()["epoch"], 0)
        self.assertEqual(live._limits(self.s), (8, 2048))
        with patch.object(state, "_write", side_effect=RuntimeError):
            self.assertEqual(self.call("apply", **params)["code"], "QUARANTINED")
        self.assertFalse(self.call()["ok"])

    def test_observer_detects_bad_output_without_perturbing_it(self):
        value = NS(total_num_scheduled_tokens=2100)
        self.s.schedule = lambda: value
        self.call()
        self.assertIs(self.s.schedule(), value)
        del value.total_num_scheduled_tokens
        self.assertIs(self.s.schedule(), value)
        metrics = self.call()["metrics"]
        self.assertEqual(metrics["limit_violations"], 1)
        self.assertEqual(metrics["observation_errors"], 1)


if __name__ == "__main__":
    unittest.main()

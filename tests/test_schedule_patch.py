"""Exercise the real EngineCore utility, signing and single-step dispatch on CPU."""

import json
import linecache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests.test_live_kv_quota import Engine
from vllm_ascend_hotreload.live import approved, packages
from vllm_ascend_hotreload.live.schedule_patch import SITE


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "live" / "schedule.py"


class SchedulePatch(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.script = root / "candidate.py"
        self.scope = dict(store=root / "store", key=root / "key", profile="cpu", kind="python", site=SITE)
        public = approved.keygen(self.scope["key"])
        for context in (
            patch.dict(os.environ, RSI_LIVE_STORE=str(self.scope["store"]), RSI_LIVE_PROFILE="cpu",
                       RSI_LIVE_PUBKEY_HEX=public, VLLM_SERVER_DEV_MODE="0"),
            patch.object(packages, "_sources", type(packages._sources)()),
            patch.dict(linecache.cache),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.core = Engine()
        self.s = self.core.scheduler
        self.outputs = []
        self.failure = None

        def schedule(throttle_prefills=False):
            result = NS(total_num_scheduled_tokens=3, num_scheduled_tokens={"r": 3}, throttle=throttle_prefills)
            self.outputs.append(result)
            if self.failure:
                raise self.failure
            return result

        self.s.schedule = self.original = schedule
        self.assertTrue(self.status()["ok"])
        self.observer = self.s.schedule
        self.state = self.core._rsi_live_limits

    def pause(self):
        self.core.pause_generation("wait", clear_cache=False)

    def status(self):
        return json.loads(json.dumps(self.core.rsi_scheduler({"action": "status"})))

    def request(self, action, variant="observe", generation=0, **kwargs):
        return self.core.rsi_scheduler(dict(action="schedule_" + action, variant=variant,
                                            generation=generation, **kwargs))

    def publish(self, body=None, *, prefix="", **changes):
        path = EXAMPLE
        if body:
            path = self.script
            text = prefix + "def replace(original, *a, **kw):\n" + indent(body, "    ")
            path.write_text(text, encoding="utf-8")
        return approved.publish(file=path, **{**self.scope, **changes})

    def apply(self, variant="observe", generation=0):
        self.pause()
        result = self.request("apply", variant, generation)
        self.assertEqual(result["code"], "COMMITTED", result)
        self.core.resume_scheduler()
        return result["schedule_patch"]

    def step(self, *args, **kwargs):
        n = len(self.outputs)
        self.s.requests["r"] = NS(num_prompt_tokens=3, num_computed_tokens=3)
        try:
            output = self.s.schedule(*args, **kwargs)
            self.assertEqual(len(self.outputs), n + 1)
            self.assertIs(output, self.outputs[-1])
            return output
        finally:
            self.s.requests.clear()

    def stats(self):
        return self.status()["schedule_patch"]["stats"]

    def test_observe_roundtrip_does_not_replace_outer_observer_or_edit_budget(self):
        initial = self.status()
        self.assertEqual(initial["schedule_generation"], 0)
        self.assertIsNone(initial["schedule_patch"])
        self.assertEqual(self.request("plan")["code"], "PLANNED")
        self.assertEqual(self.status(), initial)
        binding = self.apply()
        self.assertEqual((binding["site"], binding["variant"]), (SITE, "observe"))
        self.assertRegex(binding["digest"], "^[0-9a-f]{64}$")
        self.assertTrue(binding["stats"]["installed"] and binding["stats"]["current"])
        trial = self.state.dispatch
        self.assertIsNot(trial, self.original)
        self.assertTrue(self.step(True).throttle)
        self.assertFalse(self.step(throttle_prefills=False).throttle)
        self.assertEqual(self.stats()["calls"], 2)
        self.assertEqual(self.stats()["original_calls"], 2)
        self.assertEqual(self.stats()["errors"], 0)
        self.assertEqual(self.request("restore", generation=1)["code"], "NOT_DRAINED")
        self.pause()
        result = self.request("restore", generation=1)
        self.assertEqual(result["code"], "ROLLED_BACK")
        self.assertEqual(result["schedule_generation"], 2)
        self.assertIsNone(result["schedule_patch"])
        self.assertEqual((result["epoch"], result["depth"]), (0, 0))
        self.assertEqual(result["metrics"]["steps"], 2)
        self.assertIs(self.s.schedule, self.observer)
        self.assertIs(self.state.dispatch, self.original)
        with self.assertRaisesRegex(RuntimeError, "INVALID_DISPATCH"):
            trial()
        self.assertEqual(len(self.outputs), 2)
        self.core.resume_scheduler()
        self.step()
        self.assertEqual(self.status()["metrics"]["steps"], 3)

    def test_generation_and_drain_guards(self):
        for variant in ("missing", ["observe"], None, "A" * 64):
            self.assertEqual(self.request("plan", variant)["code"], "INVALID_VARIANT")
        for value in (False, 0.0, 1, "0", None):
            self.assertEqual(self.request("plan", generation=value)["code"], "STALE")
        self.assertEqual(self.request("plan", site=SITE)["code"], "INVALID_FIELDS")
        self.assertEqual(self.core.rsi_scheduler({"action": "schedule_apply"})["code"], "INVALID_FIELDS")
        self.assertEqual(self.request("apply")["code"], "NOT_DRAINED")
        self.core.pause_generation("abort")
        self.assertEqual(self.request("apply")["code"], "NOT_DRAINED")
        self.pause()
        self.core.deferred_step = object()
        self.assertEqual(self.request("apply")["code"], "NOT_DRAINED")
        self.core.deferred_step = None
        self.assertEqual(self.request("restore")["code"], "NOT_INSTALLED")
        self.apply()
        self.pause()
        self.assertEqual(self.request("apply")["code"], "STALE")
        self.assertEqual(self.request("apply", generation=1)["code"], "ALREADY_INSTALLED")
        self.assertEqual(self.request("restore", "a" * 64, 1)["code"], "NOT_INSTALLED")
        self.assertEqual(self.status()["schedule_generation"], 1)
        self.assertTrue(self.request("restore", generation=1)["ok"])
        self.assertEqual(self.request("plan")["code"], "STALE")

    def test_reject_unsupported_scheduler_and_preserve_drift(self):
        cfg = self.s.scheduler_config
        for name, value in (("async_scheduling", True), ("scheduler_cls", "third_party.Schedule")):
            with patch.object(cfg, name, value, create=True):
                self.assertEqual(self.request("plan")["code"], "UNSUPPORTED_SCHEDULER")
        self.apply()
        self.pause()
        self.state.dispatch = self.original
        result = self.request("restore", generation=1)
        self.assertEqual(result["code"], "QUARANTINED")
        self.assertFalse(result["schedule_patch"]["stats"]["current"])
        self.state.dispatch = self.state.schedule_patch
        self.assertEqual(self.status()["code"], "QUARANTINED")

    def test_revocation_between_plan_and_apply_and_after_apply(self):
        wrong = self.publish(site="runner.sample")
        self.assertEqual(self.request("plan", wrong)["code"], "INVALID_CANDIDATE")
        digest = self.publish()
        with patch.object(packages, "_module") as execute:
            self.assertTrue(self.request("plan", digest)["ok"])
            approved.revoke(variant=digest, **self.scope)
            self.pause()
            self.assertEqual(self.request("apply", digest)["code"], "INVALID_CANDIDATE")
            execute.assert_not_called()
        self.assertEqual(self.status()["schedule_generation"], 0)
        digest = self.publish("return original(*a, **kw)")
        self.assertEqual(self.apply(digest)["digest"], digest)
        self.step(False)
        self.assertEqual(self.stats()["errors"], 0)
        approved.revoke(variant=digest, **self.scope)
        self.pause()
        self.assertTrue(self.request("restore", digest, 1)["ok"])
        self.assertEqual(self.request("apply", digest, 2)["code"], "INVALID_CANDIDATE")

    def test_unexpected_code_change_on_bound_function_is_quarantined(self):
        variant = self.publish()
        self.apply(variant)
        self.pause()
        self.state.dispatch.replace.__code__ = (lambda *a, **kw: None).__code__
        self.assertEqual(self.request("restore", variant, 1)["code"], "QUARANTINED")
        self.assertFalse(self.stats()["current"])

    def test_foreign_dispatch_marker_is_never_called_during_status(self):
        self.apply()
        self.state.dispatch = self.state.schedule_patch = object()
        status = self.status()
        self.assertEqual(status["code"], "QUARANTINED")
        self.assertIsNone(status["schedule_patch"])

    def test_unknown_mutable_arguments_never_reach_signed_wrapper(self):
        self.apply(self.publish("a[0].clear()\nreturn original(*a, **kw)"))
        future_argument = [1, 2]
        self.assertIs(self.step(future_argument).throttle, future_argument)
        self.assertEqual(future_argument, [1, 2])
        self.assertTrue(self.stats()["disabled"])
        self.assertEqual(self.stats()["last_error"], "UNSUPPORTED_ARGUMENTS")

    def test_reject_module_initializers_generator_and_async_wrapper_before_execution(self):
        for digest in (self.publish("yield original(*a, **kw)"),
                       self.publish("return 0", prefix="raise RuntimeError('no import')\n"),
                       self.publish("return 0", prefix="async def bad(): pass\n")):
            with patch.object(packages, "_module") as execute:
                self.assertEqual(self.request("plan", digest)["code"], "INVALID_CANDIDATE")
                self.pause()
                self.assertEqual(self.request("apply", digest)["code"], "INVALID_CANDIDATE")
                execute.assert_not_called()
        self.assertIs(self.state.dispatch, self.original)

    def test_bad_wrapper_never_loses_or_repeats_real_schedule(self):
        cases = (
            ("return None", "MISSING_CALL"),
            ("return original(False)", "CHANGED_ARGUMENTS"),
            ("return original(throttle_prefills=True)", "CHANGED_ARGUMENTS"),
            ("return original(1)", "CHANGED_ARGUMENTS"),
            ("v=original(*a, **kw)\noriginal(*a, **kw)\nreturn v", "DUPLICATE_CALL"),
            ("v=original(*a, **kw)\ntry: original(*a, **kw)\nexcept RuntimeError: pass\nreturn v", "DUPLICATE_CALL"),
            ("return original(*a, **kw)._replace()", "CHANGED_RESULT"),
            ("v=original(*a, **kw)\nv.total_num_scheduled_tokens=0\nreturn v", "WRAPPER_EXCEPTION"),
            ("raise KeyError()", "WRAPPER_EXCEPTION"),
            ("original(*a, **kw)\nraise KeyError()", "WRAPPER_EXCEPTION"),
            ("import asyncio\nraise asyncio.CancelledError()", "WRAPPER_EXCEPTION"),
            ("import asyncio\nreturn asyncio.sleep(0)", "ASYNC_RESULT"),
            ("from concurrent.futures import ThreadPoolExecutor\nwith ThreadPoolExecutor(1) as p:\n"
             "    return p.submit(original,*a,**kw).result()", "EXPIRED_CALL"),
        )
        for index, (body, error) in enumerate(cases):
            with self.subTest(body=body):
                variant = self.publish(body)
                self.apply(variant, 2 * index)
                self.assertTrue(self.step(True).throttle)
                self.assertFalse(self.step(False).throttle)
                stats = self.stats()
                self.assertEqual(stats["last_error"], error)
                self.assertEqual((stats["calls"], stats["original_calls"], stats["errors"]), (1, 2, 1))
                self.assertEqual((stats["bypassed"], stats["fallbacks"]), (1, 1))
                self.assertEqual(stats["blocked_calls"], int(error in (
                    "DUPLICATE_CALL", "CHANGED_ARGUMENTS", "EXPIRED_CALL")))
                self.pause()
                self.assertTrue(self.request("restore", variant, 2 * index + 1)["ok"])

    def test_retained_callback_is_expired_and_does_not_advance(self):
        variant = self.publish("global saved\nsaved = original\nreturn original(*a, **kw)")
        self.apply(variant)
        self.step(throttle_prefills=True)
        saved = self.state.dispatch.replace.__globals__["saved"]
        with self.assertRaisesRegex(RuntimeError, "EXPIRED_CALL"):
            saved(throttle_prefills=True)
        self.assertEqual(self.stats()["blocked_calls"], 1)
        self.pause()
        self.assertTrue(self.request("restore", variant, 1)["ok"])
        with self.assertRaisesRegex(RuntimeError, "EXPIRED_CALL"):
            saved()
        self.assertEqual(len(self.outputs), 1)

    def test_real_scheduler_failure_is_never_swallowed_or_retried(self):
        self.failure = RuntimeError("scheduler failed after allocation")
        self.apply(self.publish("try: return original(*a, **kw)\nexcept RuntimeError: return None"))
        with self.assertRaises(RuntimeError) as raised:
            self.step()
        self.assertIs(raised.exception, self.failure)
        self.assertEqual(self.stats()["original_calls"], 1)
        self.assertEqual(self.stats()["original_errors"], 1)
        self.assertEqual(len(self.outputs), 1)

    def test_signed_step_preserves_budget_epoch_and_kv_observer(self):
        self.pause()
        self.assertTrue(self.core.rsi_scheduler(dict(action="apply", expected_epoch=0, max_num_active_reqs=2))["ok"])
        self.assertTrue(self.core.rsi_scheduler(dict(action="kv_set", previous=100, limit=80))["ok"])
        allocate = self.core.pool.get_new_blocks
        variant = self.publish()
        self.apply(variant)
        blocks = allocate(5)
        self.step(throttle_prefills=False)
        self.core.pool.free_blocks(blocks)
        self.assertEqual(self.stats()["errors"], 0)
        self.pause()
        state = self.request("restore", variant, 1)
        self.assertTrue(state["ok"])
        self.assertIs(self.core.pool.get_new_blocks, allocate)
        self.assertEqual((state["epoch"], state["depth"], state["max_num_active_reqs"]), (1, 1, 2))
        self.assertEqual((state["metrics"]["steps"], state["metrics"]["observation_errors"]), (1, 0))
        info = self.core.rsi_scheduler(dict(action="kv_status"))["value"]
        self.assertEqual((info["held_blocks"], info["metrics"]["issued_blocks"]), (20, 5))
        self.assertTrue(self.core.rsi_scheduler(dict(action="kv_set", previous=80, limit=100))["ok"])
        self.assertTrue(self.core.rsi_scheduler(dict(action="rollback", expected_epoch=1))["ok"])

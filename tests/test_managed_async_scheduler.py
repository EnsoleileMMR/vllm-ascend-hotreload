"""An asynchronous execution pipeline may still have a synchronous scheduler step."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import schedule_patch


class AsyncStep(unittest.TestCase):
    def setUp(self):
        class Scheduler:
            def schedule(self, throttle_prefills=False):
                return NS(total_num_scheduled_tokens=1, throttle=throttle_prefills)

        Scheduler.__module__ = "vllm.v1.core.sched.scheduler"
        Scheduler.__qualname__ = "Scheduler"

        class AsyncScheduler(Scheduler):
            pass

        self.base = Scheduler
        self.cls = AsyncScheduler
        self.obj = AsyncScheduler()
        self.module = NS(Scheduler=Scheduler, AsyncScheduler=AsyncScheduler)
        context = patch.dict(sys.modules, {schedule_patch._ASYNC: self.module})
        context.start()
        self.addCleanup(context.stop)
        self.obj.schedule = observer = object()
        self.state = NS(config=NS(async_scheduling=True), scheduler=self.obj, schedule_generation=0, schedule_patch=None,
                        observer=observer, original_schedule=Scheduler.schedule.__get__(self.obj))
        self.plan = {"action": "schedule_plan", "variant": "observe", "generation": 0}

    def test_upstream_and_ascend_base(self):
        for module, name in (("vllm.v1.core.sched.scheduler", "Scheduler"),
                             ("vllm_ascend.patch.platform.patch_balance_schedule", "BalanceScheduler")):
            self.base.__module__, self.base.__qualname__ = module, name
            self.assertEqual(schedule_patch.change(self.state, self.plan, False), ("PLANNED", True))
        payload = dict(self.plan, action="schedule_apply")
        self.assertEqual(schedule_patch.change(self.state, payload, False), ("NOT_DRAINED", False))
        self.assertEqual(schedule_patch.change(self.state, payload, True), ("COMMITTED", True))
        self.assertTrue(self.state.dispatch(throttle_prefills=True).throttle)
        self.assertEqual(self.state.dispatch.calls, 1)
        self.assertEqual(self.state.dispatch.original_calls, 1)
        restore = dict(self.plan, action="schedule_restore", generation=1)
        self.assertEqual(schedule_patch.change(self.state, restore, True), ("ROLLED_BACK", True))
        self.assertIs(self.state.dispatch, self.state.original_schedule)

    def test_refuse_unsupported_owners(self):
        def reject():
            self.assertEqual(schedule_patch.change(self.state, self.plan, True), ("UNSUPPORTED_SCHEDULER", False))

        with patch.object(self.obj, "_balance_enabled", True, create=True):
            reject()
        with patch.object(self.state.config, "scheduler_cls", "external.Different", create=True):
            reject()
        with patch.object(self.cls, "schedule", lambda self: None):
            reject()
        with patch.object(self.module, "Scheduler", type("Unrelated", (), {})):
            reject()
        with patch.object(self.state, "original_schedule", self.cls().schedule):
            reject()
        with patch.object(self.module, "AsyncScheduler", None):
            reject()
        with patch.object(self.base, "__module__", "other"):
            reject()

    def test_refuse_coroutines_and_generators(self):
        async def async_step(self):
            return None

        def generator(self):
            yield 1

        for method in (async_step, generator):
            with patch.object(self.base, "schedule", method):
                self.state.original_schedule = method.__get__(self.obj)
                self.assertEqual(schedule_patch.change(self.state, self.plan, True),
                                 ("UNSUPPORTED_SCHEDULER", False))

"""The lifetime of a trial checkpoint is longer than either code transaction."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
import unittest

import numpy as np
import torch

from vllm_ascend_hotreload.live import trial_buffers, trial_state, transaction
from vllm_ascend_hotreload.live.trial_storage import Buffer, LIMIT, Slot
from vllm_ascend_hotreload.managed.trial_effects import trial_effects


class Effects(unittest.TestCase):
    def effects(self, a, b):
        def body(code):
            return "class State:\n    def step(self, i):\n        " + code.replace("\n", "\n        ")
        snap = NS(files=[NS(path="state.py", before=body(a), after=body(b))])
        member = dict(path="state.py", kind="python", qualname="State.step",
                      role="worker", receivers=["runner.step"])
        return trial_effects(snap, [member])

    def test_control_and_alias(self):
        code = "values = self.request.ids\n"
        write = "values[i] = 0"
        self.assertEqual(self.effects(code + write, code + "if i > 0:\n    " + write),
                         [("runner.step", "array", "request.ids")])
        self.assertEqual(self.effects("np.add(x, 1, out=self.left)", "np.add(x, 1, out=self.right)"),
                         [("runner.step", "array", "left"), ("runner.step", "array", "right")])

    def test_random_draw_and_zero_length(self):
        self.assertEqual(self.effects("seed = np.random.randint(1, 10)",
                                      "seed = 0 if greedy else np.random.randint(1, 10)"),
                         [("runner.step", "process_rng", "np.random.randint")])
        self.assertEqual(self.effects("self.x[i].zero_()", "if n:\n    self.x[i].zero_()"),
                         [("runner.step", "zero", "x")])

    def test_only_skip_proven_redundant_zero_in_staging(self):
        store = "self.count.np[i] = 0"
        guard = "if self.count.np[i] != 0:\n    " + store
        self.assertEqual(self.effects(store, guard), [("runner.step", "staged_zero", "count.np")])
        for changed in (guard.replace("!= 0", "!= 1"), guard.replace("!= 0", "== 0"),
                        guard.replace(" = 0", " = 9"), guard + "\nsubmit()"):
            self.assertEqual(self.effects(store, changed), [("runner.step", "array", "count.np")])

    def test_changed_scheduler_container_guard_is_not_a_worker_checkpoint(self):
        from vllm_ascend_hotreload.live.plan import classify
        effects = self.effects("self.previous.clear()", "if not self.v2:\n    self.previous.clear()")
        self.assertEqual(effects, [("runner.step", "container", "previous")])
        target = "engine.scheduler.step"
        plan = classify("python", "definitions.x", "trial", in_model=False, graphs=False)
        plan = plan.definitions((target,), {}, engine=True, effects=[(target, "container", "previous")])
        self.assertIn("unsupported_trial_state", plan.actions)
        self.assertNotIn("check_trial_state", plan.actions)

    def test_early_exit_controls_a_later_effect(self):
        draw = "seed = np.random.randint(1, 10)"
        for exit_stmt in ("return", "raise RuntimeError()"):
            with self.subTest(exit_stmt=exit_stmt):
                self.assertEqual(self.effects(draw, "if i:\n    " + exit_stmt + "\n" + draw),
                                 [("runner.step", "process_rng", "np.random.randint")])
        for control in ("continue", "break"):
            a = f"for j in xs:\n    if j:\n        {control}\n    self.x[j] = 0"
            self.assertEqual(self.effects(a, a.replace("if j:", "if i:")),
                             [("runner.step", "array", "x")])

    def test_only_the_exit_path_affects_later_writes(self):
        code = "if i:\n    if active:\n        return i + i\nself.x[i] = 1"
        self.assertEqual(self.effects(code, code.replace("i + i", "2 * i")), [])
        self.assertEqual(self.effects(code, code.replace("active", "ready")),
                         [("runner.step", "array", "x")])
        helper = "def local():\n    return i\n"
        self.assertEqual(self.effects("self.x[i] = 1", helper + "self.x[i] = 1"), [])

    def test_unmodified_writes(self):
        code = "self.x[i] = 1\ny = np.random.randint(0, 10)\n"
        self.assertEqual(self.effects(code + "return 2 * y", code + "return y + y"), [])

    def test_upstream_value_selects_only_affected_fields(self):
        code = ("n = params.logprobs\nif n is None:\n    n = 0\nelif n == -1:\n    n = self.vocab_size\n"
                "k = self.vocab_size\nself.num_logprobs[i] = n\nself.top_k.np[i] = k")
        value = code.replace("n = self.vocab_size", "n = self.vocab_size - 1")
        both = value.replace("k = self.vocab_size", "k = self.vocab_size - 1")
        self.assertEqual(self.effects(code, value), [("runner.step", "array", "num_logprobs")])
        self.assertEqual(self.effects(code, both), [("runner.step", "array", name)
                                                   for name in ("num_logprobs", "top_k.np")])

    def test_inputs_reach_indices_guards_and_early_exits(self):
        for write in ("self.x[j] = 0", "if j:\n    self.x[i] = 0",
                      "if j:\n    return\nself.x[i] = 0", "np.add(j, 1, out=self.x)",
                      "self.x[i] = j", "np.copyto(self.x, j)"):
            with self.subTest(write=write):
                code = "n: int = i\nj = 1\nif flag:\n    j += n\n" + write
                self.assertEqual(self.effects(code, code.replace("int = i", "int = i + 1")),
                                 [("runner.step", "array", "x")])

    def test_literal_guards_dead_values_and_unrelated_edits(self):
        write = "self.x[i] = n"
        self.assertEqual(self.effects(write, "if True:\n    " + write), [])
        self.assertEqual(self.effects(write, "if False:\n    self.y[i] = 9\nelse:\n    " + write), [])
        for code in ("n = unused\nn = i\n", "unused = 0\n", "n = unused\nif i:\n    n = 0\nelse:\n    n = 1\n"):
            self.assertEqual(self.effects(code + write, code.replace("unused", "other") + write), [])
        self.assertEqual(self.effects(write + "\nn = 2", write + "\nn = 3"), [])

    def test_dynamic_and_indirect_mutations_require_a_known_target(self):
        for stmt in ("getattr(self, key)[i] = 0", "write(self.ids, i, 0)", "self.ids = other",
                     "self.ids.resize_(n)", "setattr(self, key, value)"):
            with self.subTest(stmt=stmt):
                effects = self.effects(stmt, "if i:\n    " + stmt)
                self.assertEqual([kind for _, kind, _ in effects], ["unresolved"])
                self.assertEqual(self.effects(stmt, stmt), [])
        for expr in ("getattr(self, 'ids')", "buf"):
            initial = "view = self.ids\nbuf = view\n"
            stmt = expr + "[i] = 0"
            self.assertEqual(self.effects(initial + stmt, initial + "if i:\n    " + stmt),
                             [("runner.step", "array", "ids")])
        self.assertEqual(self.effects("n = 1\nhelper(self.x, n)", "n = 2\nhelper(self.x, n)"), [])


class Storage(unittest.TestCase):
    def setUp(self):
        self.t = torch.arange(4, dtype=torch.int32)
        self.owner = NS(inner=NS(ids=self.t.numpy(), tensor=self.t))

    def buffer(self):
        return Buffer(Slot.bind(self.owner, "inner.ids"), Slot.bind(self.owner, "inner.tensor"))

    def test_in_place_and_version(self):
        version = self.t._version
        buf = self.buffer()
        saved = buf.capture()
        buf.begin()
        self.assertEqual(self.owner.inner.tensor.data_ptr(), self.t.data_ptr())
        with torch.inference_mode():
            self.owner.inner.tensor.add_(100)
        self.assertTrue(buf.restore(False)["changed"])
        self.owner.inner.ids[:] = 99
        self.assertEqual(buf.restore(True)["post"], saved["saved"])
        self.assertIs(self.t, self.owner.inner.tensor)
        self.assertEqual(self.t.tolist(), [0, 1, 2, 3])
        self.assertEqual(self.t._version, version)

    def test_binding_and_version_drift(self):
        buf = self.buffer()
        buf.capture()
        self.t.add_(1)
        with self.assertRaisesRegex(ValueError, "version"):
            buf.restore(True)
        buf = self.buffer()
        buf.capture()
        self.owner.inner = NS(**vars(self.owner.inner))
        with self.assertRaisesRegex(ValueError, "binding"):
            buf.restore(True)

    def test_refuse_strides_shared_views_and_excess(self):
        for a in (np.zeros(4, np.uint32), np.zeros(4, np.int32)[::2],
                  np.zeros(4, np.int32)[:], np.zeros(LIMIT // 4 + 1, np.int32)):
            with self.subTest(dtype=a.dtype, n=a.size), self.assertRaises(ValueError):
                Buffer(Slot.bind(NS(x=a), "x"), None)
        self.owner.inner.ids = self.owner.inner.ids.copy()
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.buffer()

    def test_unchanged_bytes_skip_copy_but_still_verify(self):
        buf = self.buffer()
        saved = buf.capture()
        buf.begin()
        with patch.object(np, "copyto") as copy:
            self.assertEqual(buf.restore(False)["post"], saved["saved"])
            copy.assert_not_called()
            self.owner.inner.ids[0] += 1
            with self.assertRaisesRegex(ValueError, "restore failed"):
                buf.restore(False)
            copy.assert_called_once()
        buf.restore(True)

    def test_numpy_flags_are_restored_byte_for_byte(self):
        owner = NS(flags=np.array([False, True], dtype=bool))
        buf = Buffer(Slot.bind(owner, "flags"), None)
        before = buf.capture()
        self.assertEqual(before["bytes"], 2)
        owner.flags.view(np.uint8)[1] = 3
        self.assertTrue(buf.restore(True)["changed"])
        self.assertEqual(owner.flags.view(np.uint8).tolist(), [0, 1])


def make_worker(*effects):
    cfg = NS(model_config=NS(enforce_eager=True), scheduler_config=NS(async_scheduling=False),
             cache_config=NS(enable_prefix_caching=False), speculative_config=None,
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1))
    root = NS(vllm_config=cfg, ids=np.arange(3, dtype=np.int32))
    sites = {"runner.step": NS(owner=root, in_model=False)}

    def classify(spec, *, trial):
        trial.update(sites=sites, recipe={}, effects=[("runner.step", k, p) for k, p in effects])
        return NS(recapture=False, levels=("L0",))

    return NS(epoch=0, tx=None, trial_buffers=None, runner=root, _classify=classify)


def capture(worker):
    return trial_buffers.handle(worker, dict(token="t", seq=0, stage="capture", epoch=0, spec={}))


def finish(worker, **overrides):
    return trial_buffers.handle(worker, {**dict(token="t", seq=1, stage="final", finish=True), **overrides})


class Receiver(unittest.TestCase):
    def test_preflight_has_no_mutation(self):
        for effect in (("process_rng", "randint"), ("zero", "ids"), ("array", "missing")):
            w = make_worker(effect)
            a = w.runner.ids
            self.assertIn("refused", capture(w))
            self.assertIsNone(w.trial_buffers)
            self.assertIs(w.runner.ids, a)
        w = make_worker(("array", "ids"))
        w.runner.extra = w.runner.ids[1:]
        self.assertIn("alias", capture(w)["refused"])
        del w.runner.extra
        w.runner.vllm_config.scheduler_config.async_scheduling = True
        self.assertIn("refused", capture(w))

    def test_private_reverse_alias_and_release(self):
        worker = make_worker()
        t = torch.arange(3, dtype=torch.int32)
        worker.runner.req_states = NS(ids_np=t.numpy(), ids_cpu=t)

        def classify(spec, *, trial):
            method = dict(callers=["State.step"], receivers=["runner._inside"],
                          views=[dict(tensor="req_states.ids_cpu", array=None)])
            trial.update(sites={"runner.step": NS(owner=worker.runner, in_model=False)},
                         recipe=dict(private_methods={"State._inside": method}),
                         effects=[("runner.step", "array", "req_states.ids_np")])
            return NS(recapture=False, levels=("L0",))

        worker._classify = classify
        # The mirror and the direct write cover the same two slots. Charge
        # exactly 12 trial bytes and 12 prepare bytes, not 12 or 36.
        with patch.object(trial_buffers, "LIMIT", 23):
            self.assertIn("oversized", capture(worker)["refused"])
        self.assertIsNone(worker.trial_buffers)
        self.assertIs(worker.runner.req_states.ids_cpu, t)
        with patch.object(trial_buffers, "LIMIT", 24):
            fields = capture(worker)["fields"]
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0]["bytes"], 12)
        self.assertTrue(fields[0]["also_captured_at_prepare"])
        worker.runner.req_states.ids_np[1] = 42
        self.assertTrue(finish(worker)["fields"][0]["changed"])
        self.assertIs(worker.runner.req_states.ids_cpu, t)
        self.assertEqual(t.tolist(), [0, 1, 2])

    def test_mixed_unsafe_field_refuses_before_activation(self):
        w = make_worker(("array", "ids"), ("array", "top_k.np"))
        t = w.runner.ids = torch.arange(3, dtype=torch.int32)
        w.runner.top_k = NS(np=np.ones(3, np.int32))
        self.assertIn("staging", capture(w)["refused"])
        self.assertIs(w.runner.ids, t)
        self.assertIsNone(w.trial_buffers)
        w = make_worker(("array", "seeds.np"), ("process_rng", "np.random.randint"))
        self.assertIn("random", capture(w)["refused"])

    def test_distinct_paths_cannot_claim_the_same_storage(self):
        w = make_worker(("array", "ids"), ("array", "other"))
        t = w.runner.ids = torch.arange(4, dtype=torch.int32)
        w.runner.other = t.detach()
        self.assertIn("overlapping", capture(w)["refused"])
        self.assertIs(w.runner.ids, t)
        self.assertIsNone(w.trial_buffers)

    def test_alias_through_containers_and_cycles(self):
        w = make_worker(("array", "ids"))
        extra = w.runner.extra = []
        extra.append(extra)
        extra.append({"refs": (memoryview(w.runner.ids),)})
        self.assertIn("alias", capture(w)["refused"])
        extra.pop()
        self.assertIn("fields", capture(w))
        extra.append([w.runner.ids[1:]])
        with self.assertRaisesRegex(ValueError, "alias"):
            finish(w)
        self.assertIsNotNone(w.trial_buffers)
        w = make_worker(("zero", "tokens"))
        t = w.runner.tokens = torch.empty(0, dtype=torch.int32)
        w.runner.extra = [t]
        self.assertIn("alias", capture(w)["refused"])
        self.assertIs(w.runner.tokens, t)

    def test_alias_budget_is_a_refusal_not_an_incomplete_check(self):
        w = make_worker(("array", "ids"))
        w.runner.extra = [None] * 20000
        self.assertIn("budget", capture(w)["refused"])
        self.assertIsNone(w.trial_buffers)

    def test_stale_and_duplicate_messages(self):
        w = make_worker(("array", "ids"))
        self.assertIn("fields", capture(w))
        for kw in [dict(token="old"), dict(seq=2)]:
            with self.assertRaisesRegex(ValueError, "stale"):
                finish(w, **kw)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            capture(w)
        w.runner.ids[1] += 1
        self.assertTrue(finish(w)["released"])
        self.assertEqual(w.runner.ids.tolist(), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "stale"):
            finish(w)

    def test_owner_drift_never_writes_through_new_binding(self):
        w = make_worker(("array", "ids"))
        capture(w)
        w.runner.ids = np.full(3, 9, np.int32)
        with self.assertRaisesRegex(ValueError, "binding"):
            finish(w)
        self.assertEqual(w.runner.ids.tolist(), [9, 9, 9])

    def test_zero_storage_preserves_identity_and_version(self):
        w = make_worker(("zero", "tokens"))
        t = w.runner.tokens = torch.empty(2, 0, dtype=torch.int32)
        version = t._version
        self.assertEqual(capture(w)["fields"][0]["bytes"], 0)
        self.assertIsNot(w.runner.tokens, t)
        with torch.inference_mode():
            w.runner.tokens.zero_()
        finish(w)
        self.assertIs(w.runner.tokens, t)
        self.assertEqual(t._version, version)


class Controller(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = make_worker(("array", "ids"))
        self.c = NS(gate=NS(open=False), gate_closed_ns=transaction.tx_metrics.clock(),
                    history=[], tp=1, code_epoch=0)
        self.out = dict(plan=dict(levels=["L0"], actions=["check_trial_state"]))
        self.spec = dict(kind="python", site="definitions.x")

        async def ranks(c, action, data=None):
            self.assertFalse(c.gate.open)
            if action == "status":
                return []
            self.assertEqual(action, "trial_buffers")
            return [trial_buffers.handle(self.worker, data)]

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(transaction, "_confirm_drain", AsyncMock()))
        self.rpc = stack.enter_context(patch.object(transaction, "ranks", side_effect=ranks))

    async def test_checkpoint_survives_both_installs(self):
        await trial_state.begin(self.c, self.spec, self.out)
        for phase in ("before_install", "candidate", "restored", "final"):
            self.worker.runner.ids[:] = -1
            await trial_state.reset(self.c, phase, finish=phase == "final")
            self.assertEqual(self.worker.runner.ids.tolist(), [0, 1, 2])
        self.assertTrue(self.out["trial_buffers"]["verified"])
        from vllm_ascend_hotreload.managed.quick import compact
        summary = compact({"code": "TRIAL_RESTORED", "evidence": self.out})
        self.assertEqual(summary["trial_buffers"], {"fields": ["ids"], "bytes": 12, "verified": True})
        self.assertIsNone(self.worker.trial_buffers)
        self.assertIsNone(self.c._trial_buffers)

    async def test_stale_worker_or_incomplete_ack(self):
        await trial_state.begin(self.c, self.spec, self.out)
        self.rpc.side_effect = None
        previous = self.out["trial_buffers"]["events"][0]
        for fault in [dict(token="old"), dict(seq=0), dict(pid=previous["pid"] + 1),
                      dict(fields=[]), dict(released=False), dict(stage="abort_final"),
                      dict(fields=[dict(field="ids", post="bad", version=None)]),
                      dict(fields=[dict(field="ids", post=previous["fields"][0]["saved"], version=1)])]:
            reply = dict(previous, fields=[dict(field="ids", post=previous["fields"][0]["saved"], version=None)],
                         stage="final", seq=len(self.out["trial_buffers"]["events"]), released=True)
            reply.update(fault)
            self.rpc.return_value = [reply]
            with self.assertRaises(transaction.Uncertain):
                await trial_state.reset(self.c, "final", finish=True)
            self.assertFalse(self.out["trial_buffers"]["verified"])

    async def test_light_restarts_each_wave_from_the_same_bytes(self):
        import time
        from vllm_ascend_hotreload.verifier import light
        from vllm_ascend_hotreload.verifier.workloads import Wave

        await trial_state.begin(self.c, self.spec, self.out)
        run = light.Run.__new__(light.Run)
        run.c, run.dp, run.undo = self.c, 1, False
        run.budget = NS(seconds=60, recovery_seconds=60)
        run.started = run.recovery_started = time.monotonic()
        run.detail = {"waves": []}
        waves = [Wave(((n,),), 1) for n in (10, 20)]
        ids = self.worker.runner.ids

        async def batch(c, prompts, count, **kwargs):
            self.assertEqual(ids.tolist(), [0, 1, 2])
            ids[:] = prompts[0][0]
            return [tuple(prompts[0])]

        with patch.object(transaction, "resume", AsyncMock()), patch.object(transaction, "pause", AsyncMock()), \
             patch.object(transaction, "_batch", batch), patch.object(light.progress, "mark"):
            for phase in ("baseline", "candidate", "supplementary", "unwrapped", "parent", "recovery"):
                self.assertEqual(await run.infer(waves, phase), (((10,),), ((20,),)))
                events = self.out["trial_buffers"]["events"]
                self.assertEqual([item["stage"] for item in events[-2:]], ["light_" + phase] * 2)
        await trial_state.reset(self.c, "final", finish=True)
        self.assertEqual(ids.tolist(), [0, 1, 2])

    async def test_light_parent_cache_follows_initial_bytes_not_trial_id(self):
        from vllm_ascend_hotreload.verifier import baseline

        self.c.instance, self.c.epoch = "test", 0
        cache = baseline.References()
        with patch.object(baseline, "model_key", return_value="model"):
            unprotected = baseline.stamp(self.c, {}, {})
            await trial_state.begin(self.c, self.spec, self.out)
            key = baseline.stamp(self.c, {}, {})
            self.assertNotEqual(key, unprotected)
            cache.verified("wave", key, (7,))
            await trial_state.reset(self.c, "final", finish=True)
            for value, expected in [(0, "hit"), (1, "state_changed")]:
                self.worker.runner.ids[0] = value
                await trial_state.begin(self.c, self.spec, self.out)
                self.assertEqual(cache.lookup("wave", baseline.stamp(self.c, {}, {}))[1], expected)
                await trial_state.reset(self.c, "final", finish=True)
            self.assertEqual(baseline.stamp(self.c, {}, {}), unprotected)

    async def test_no_fence_or_unsupported_effect(self):
        self.c.gate.open = True
        with self.assertRaises(transaction.Uncertain):
            await trial_state.begin(self.c, self.spec, self.out)
        self.rpc.assert_not_called()
        self.c.gate.open = False
        self.worker = make_worker(("process_rng", "np.random.randint"))
        with self.assertRaisesRegex(transaction.Refused, "random"):
            await trial_state.begin(self.c, self.spec, self.out)
        self.assertIsNone(self.worker.trial_buffers)

    async def run_trial(self, *, drift=False, reject=False):
        from unittest.mock import Mock
        import time

        self.c.managed, self.c.epoch, self.c.journal = True, 0, Mock()
        self.out.update(request_id="trial", timings={}, _start=time.perf_counter())
        self.c.client = NS(vllm_config=self.worker.runner.vllm_config)
        self.release = AsyncMock()
        runner = self.worker.runner

        async def sample(c, stage, *args):
            self.assertFalse(c.gate.open)
            self.assertEqual(runner.ids.tolist(), [0, 1, 2])
            runner.ids[:] = 42
            if stage == "candidate" and reject:
                raise transaction.Refused("output differs")
            if stage == "restored" and drift:
                runner.ids = runner.ids.copy()

        async def transition(c, *args, **kwargs):
            self.assertFalse(c.gate.open)
            await trial_state.reset(c, "transition")
            self.assertEqual(runner.ids.tolist(), [0, 1, 2])
            runner.ids[:] = 99

        with patch.object(transaction, "_drain", AsyncMock()), patch.object(transaction, "sched", AsyncMock()), \
             patch.object(transaction, "_transition", transition), patch.object(transaction, "_healthy"), \
             patch.object(transaction, "_release", self.release), patch.object(transaction.progress, "mark"), \
             patch.object(transaction.progress, "remember_error"):
            await transaction._change(self.c, self.spec, False, None, self.out, trial=True, work=NS(sample=sample))

    async def test_last_restored_workload_cannot_leave_dirty_data(self):
        await self.run_trial()
        self.assertTrue(self.c.gate.open and self.out["baseline_restored"])
        self.assertEqual(self.worker.runner.ids.tolist(), [0, 1, 2])
        self.release.assert_awaited_once()

    async def test_candidate_failure_also_cleans_after_last_sample(self):
        with self.assertRaisesRegex(transaction.Refused, "output differs"):
            await self.run_trial(reject=True)
        self.assertTrue(self.c.gate.open and self.out["baseline_restored"])
        self.assertEqual(self.worker.runner.ids.tolist(), [0, 1, 2])

    async def test_no_release_on_rebind_after_last_sample(self):
        with self.assertRaisesRegex(ValueError, "binding"):
            await self.run_trial(drift=True)
        self.assertFalse(self.c.gate.open)
        self.assertNotIn("baseline_restored", self.out)
        self.release.assert_not_awaited()

    async def test_unsupported_state_never_starts_baseline(self):
        self.out["plan"]["actions"] = ["unsupported_trial_state"]
        with self.assertRaisesRegex(transaction.Refused, "mutable containers"):
            await trial_state.begin(self.c, self.spec, self.out)
        self.rpc.assert_not_called()

    async def test_other_changes_do_not_dispatch(self):
        await trial_state.begin(self.c, self.spec, dict(plan=dict(actions=["drain"])))
        await trial_state.begin(self.c, dict(kind="batch"), dict(plan=dict(actions=[dict(actions=["drain"])])))
        with self.assertRaisesRegex(transaction.Refused, "standalone"):
            await trial_state.begin(self.c, dict(kind="batch"), dict(plan=dict(actions=[self.out["plan"]])))
        await trial_state.reset(self.c, "final", finish=True)
        self.rpc.assert_not_called()

"""A missing path may expand an experiment, never waive execution checks."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.live import activation, transaction as tx
from vllm_ascend_hotreload.managed.quick import compact
from vllm_ascend_hotreload.managed.restart_reference import _verified_rows


def absent(name):
    joint = {"helpers": {"f": 3}, "launches": {name: 0}}
    return {"active": {"stats": {"joint": joint}}, "graph": {"ready": True}}


class Activation(unittest.TestCase):
    def test_only_a_live_packing_abi_selects_a_custom_probability_wave(self):
        from vllm_ascend_hotreload.live.plan import Plan
        from vllm_ascend_hotreload.managed.restart_reference import _branch_checks

        def packing(sampled_token_ids, *, num_per_req_token_ids, per_req_token_ids):
            return sampled_token_ids

        def ordinary(x):
            sampled_token_ids = num_per_req_token_ids = per_req_token_ids = x
            return sampled_token_ids, num_per_req_token_ids, per_req_token_ids

        plan = Plan("python", "s", "v", ("L0",), (), False)
        item = NS(method=packing, in_model=False)
        bundle = {"jit": True}
        def proposal():
            return plan.definitions(("x",), {"x": item}, bundle).to_dict()
        proof = {"rows": [3], "custom_logprobs": True, **dict.fromkeys(["before", "after", "unwrapped"], "a"*64)}
        result = {"branches": proof, "plan": proposal()}
        self.assertEqual(result["plan"]["probe_rows"], [3])
        self.assertTrue(_branch_checks(result, [3], custom_logprobs=True))
        self.assertFalse(_branch_checks(result, [3]))
        del proof["custom_logprobs"]
        self.assertFalse(_branch_checks(result, [3], custom_logprobs=True))
        item.method = ordinary
        self.assertNotIn("custom_logprobs", proposal())

    def test_sampling_request_rejects_silently_ignored_ids(self):
        import sys

        class Client:
            async def generate(self, prompt, params, name):
                group = {k: NS(rank=1, logprob=-1.) for k in self.tokens}
                yield NS(finished=True, outputs=[NS(token_ids=[9], logprobs=[group])])

        c = NS(client=Client())
        with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}):
            c.client.tokens = [101, 103, 109]
            self.assertTrue(asyncio.run(tx._batch(c, [[101]], 1, token_ids=(101, 103, 109))))
            c.client.tokens = [101, 103, 110]
            with self.assertRaisesRegex(tx.Refused, "requested token"):
                asyncio.run(tx._batch(c, [[101]], 1, token_ids=(101, 103, 109)))

    def test_penalty_wave_requires_one_live_abi_and_survives_combined_edits(self):
        from vllm_ascend_hotreload.live.plan import Plan

        class Launcher:
            def run(self, logits, repetition_penalty, frequency_penalty, *, presence_penalty):
                pass

        def incomplete(logits, repetition_penalty, frequency_penalty):
            presence_penalty = 0.1
            return presence_penalty

        def other(presence_penalty):
            pass

        def pack(sampled_token_ids, num_per_req_token_ids, per_req_token_ids):
            pass

        plan = Plan("python", "s", "v", ("L0",), (), False)
        live = {k: NS(method=fn, in_model=False) for k, fn in
                (("a", incomplete), ("b", other), ("c", Launcher().run), ("d", pack))}
        ordinary = plan.definitions(("a", "b"), live, {"jit": True}).to_dict()
        self.assertNotIn("probe_rows", ordinary)
        self.assertNotIn("sampling_penalties", ordinary)
        for bundle in (None, {"jit": True}):
            alone = plan.definitions(("c",), live, bundle).to_dict()
            self.assertTrue(alone["sampling_penalties"])
            self.assertNotIn("custom_logprobs", alone)
            self.assertEqual(alone["probe_rows"], [3])
        joint = plan.definitions(("d", "c"), live, {"jit": True}, thresholds=(6,)).to_dict()
        self.assertTrue(joint["sampling_penalties"])
        self.assertTrue(joint["custom_logprobs"])
        self.assertEqual(joint["probe_rows"], [3, 5, 6])

    def test_penalties_add_one_request_and_bind_all_verification_phases(self):
        import sys
        from vllm_ascend_hotreload.managed.restart_reference import _branch_checks, _same_branch_checks

        seen = []

        class Client:
            vllm_config = NS(model_config=NS(max_model_len=256))
            invalid = drift = False

            async def generate(self, prompt, params, name):
                seen.append(params)
                penalty = hasattr(params, "frequency_penalty")
                keys = (4, *getattr(params, "logprob_token_ids", ()))
                if penalty and self.invalid:
                    keys = [5]
                score = -0.3 if penalty and self.drift else -0.2
                group = {k: NS(rank=1, logprob=score) for k in keys}
                yield NS(finished=True, outputs=[NS(token_ids=[4] * 3, logprobs=[group] * 3)])

        flags = dict(custom_logprobs=True, sampling_penalties=True)
        proof = {"rows": [3], **flags}
        result = {"branches": proof, "plan": dict(probe_rows=[3], **flags)}
        c = NS(client=Client())
        fake = NS(SamplingParams=NS)
        with (patch.dict(sys.modules, {"vllm": fake}), patch.object(tx, "pause", AsyncMock()),
              patch.object(tx, "resume", AsyncMock()), patch.object(tx, "ranks", AsyncMock(return_value=[{"scores": ["s"]}]))):
            for stage in ("before", "after", "unwrapped", "restored"):
                asyncio.run(tx._branch_probe(c, proof, stage))
            self.assertEqual(len(seen), 12)
            for i in range(0, 12, 3):
                normal, custom, penalties = seen[i:i + 3]
                self.assertFalse(hasattr(normal, "logprob_token_ids") or hasattr(normal, "frequency_penalty"))
                self.assertEqual(custom.logprob_token_ids, [101, 103, 109])
                self.assertFalse(hasattr(custom, "frequency_penalty") or hasattr(penalties, "logprob_token_ids"))
                self.assertEqual((penalties.repetition_penalty, penalties.frequency_penalty,
                                  penalties.presence_penalty), (1.125, 0.25, 0.125))
            self.assertTrue(_branch_checks(result, [3], **flags))
            self.assertFalse(_branch_checks({}, [], sampling_penalties=True))
            self.assertTrue(compact({"code": "COMMITTED", "evidence": result})["branch_probes"]["sampling_penalties"])
            self.assertFalse(_same_branch_checks(proof, dict(proof, sampling_penalties=False)))
            for key in ("plan", "branches"):
                with patch.dict(result[key], sampling_penalties=1):
                    self.assertFalse(_branch_checks(result, [3], **flags))
            c.client.drift = True
            with self.assertRaisesRegex(tx.Refused, "branch canary differs"):
                asyncio.run(tx._branch_probe(c, deepcopy(proof), "after"))
            c.client.invalid = True
            with self.assertRaisesRegex(tx.Refused, "missing sampled"):
                asyncio.run(tx._branch_probe(c, deepcopy(proof), "restored"))
            fake.SamplingParams = lambda **kwargs: NS()
            with self.assertRaisesRegex(tx.Refused, "discarded requested penalties"):
                asyncio.run(tx._batch(c, [[101]], 3, sampling_penalties=True))

    def test_reuse_inputs_only_for_same_plan_and_parent(self):
        plan = dict(site="abc", variant="v", targets=["r"], probe_rows=[9])
        trial = dict(code="TRIAL_RESTORED", baseline_restored=True, retries=[{}],
                     plan={**plan, "probe_rows": [9, 10]}, workers=[{"lineage": ["x", "v"]}])
        cache = {"first": ("hash", 200, trial)}
        hint = activation.learned(cache, plan, ["x"], 15)
        self.assertEqual(hint, dict(request_id="first", probe_rows=[9, 10]))
        self.assertIsNone(activation.learned(cache, plan, [], 15))
        self.assertIsNone(activation.learned(cache, plan, ["x"], 9))
        self.assertIsNone(activation.learned(cache, {**plan, "variant": "b"}, ["x"], 15))
        self.assertIsNone(activation.learned(cache, {**plan, "sampling_penalties": True}, ["x"], 15))
        with patch.dict(trial, baseline_restored=False):
            self.assertIsNone(activation.learned(cache, plan, ["x"], 15))
        engine = dict(reused_inputs=hint, workers=trial["workers"], plan=trial["plan"],
                      before={"output": "1", "logits": ["2"]})
        pub = dict(source={}, runtime=plan)
        self.assertEqual(_verified_rows(engine, pub, "apply"), [9, 10])
        hint["probe_rows"].remove(9)
        with self.assertRaises(ValueError):
            _verified_rows(engine, pub, "apply")

    def test_loaded_code_is_only_an_input_hint(self):
        def old(rows):
            return rows in (1, 2)

        def new(rows):
            return rows in (1, 2, 9, 11, 2049)

        item = NS(joint=object(), changes={old: (old.__code__, new.__code__)})
        self.assertEqual(activation.hints(item), [9, 11])
        item.joint = None
        self.assertFalse(activation.hints(item))

    def test_small_runtime_intervals_are_exercised_before_install(self):
        rows = [8, 9, 10, 12, 13, 14]
        self.assertEqual(activation.first_wave([9, 13]), rows)
        self.assertEqual(activation.first_wave([8, 9, 13]), [7, *rows])
        self.assertEqual(activation.first_wave([9, 12, 15]), [9, 10, 12, 13, 15])
        self.assertEqual(activation.first_wave([8, 9, 13, 21, 25]), [8, 9, 11, 13, 17, 21, 23, 25])
        self.assertEqual(activation.first_wave([4, 20, 23, 30, 66, 70]), [4, 20, 21, 23, 30, 66, 68, 70])
        for values in ([], [True], [1024], [1, 2, 3], [9, 9], [13, 9], list(range(2, 11))):
            self.assertFalse(activation.first_wave(values))
        engine = dict(first_wave=[9, 13], workers=[{}], plan={"probe_rows": rows},
                      before={"output": "1", "logits": ["2"]}, restoration={"plan": {"probe_rows": rows}})
        plan = dict(source={}, runtime={})
        self.assertEqual(_verified_rows(engine, plan, "trial"), rows)
        with patch.dict(engine, first_wave=[9]):
            with self.assertRaises(ValueError):
                _verified_rows(engine, plan, "trial")
        with patch.dict(engine, reused_inputs={"request_id": "other", "probe_rows": rows}):
            with self.assertRaises(ValueError):
                _verified_rows(engine, plan, "trial")

    def test_agent_sees_competing_path_on_a_miss_only(self):
        from vllm_ascend_hotreload.live.branch_calls import summary
        first = {"rows": {"9": {"a": 1, "b": 1}, "131": {"a": 1}}}
        other = {"rows": {"9": {"a": 1}, "131": {"a": 1}, "11": {"b": 1}}}
        evidence = {"after": [first, other]}
        key = "observed_on_all_ranks"
        self.assertNotIn(key, summary(evidence))
        self.assertEqual(summary(evidence, missed=True)[key], {"a": [9, 131]})
        first["unresolved"] = 1
        self.assertNotIn(key, summary(evidence, missed=True))

    def test_exact_then_adjacent_never_silently_drop_an_input(self):
        w = [absent("kernel"), absent("kernel")]
        prepared = [{"probe_candidates": [9, 13]}] * 2

        def expand(rows):
            return activation.expansion(w, prepared, rows, 13)

        self.assertEqual(expand([5]), (["kernel"], [5, 9, 13]))
        self.assertEqual(expand([5, 9, 13]), (["kernel"], [5, 8, 9, 10, 12, 13]))
        self.assertIsNone(expand([5, 8, 9, 10, 12, 13]))
        self.assertEqual(expand(list(range(1, 9))), (["kernel"], [*range(1, 10), 13]))
        self.assertIsNone(expand(list(range(1, 17))))
        w[1]["active"]["stats"]["joint"]["launches"]["kernel"] = 1
        self.assertIsNone(expand([]))
        for error in ("unidentified", "retired_calls", "parameter_misses"):
            w[1] = absent("kernel")
            w[1]["active"]["stats"]["joint"][error] = 1
            self.assertIsNone(expand([]))
        w[1] = absent("kernel")
        prepared[1] = {"probe_candidates": [9]}
        self.assertIsNone(expand([]))

    def test_trip_then_commit_and_check_original_processes(self):
        before = {"output": "e" * 64, "logits": ["a" * 64]}
        participant = dict(rank=0, epoch=5, stage="clean", pid=366, lineage=[])
        out = {"request_id": "trial", "timings": {}}
        calls = []

        async def apply(c, spec, undo, reject, stage, **kwargs):
            rows = kwargs["probe_rows"]
            calls.append(rows)
            stage["before"] = before
            if len(calls) < 3:
                stage.update(aborted={"worker": [participant]}, restored=before)
                raise tx._Unexercised("not reached", ["n"], [9] if rows is None else [8, 9, 10])
            stage.update(plan={"probe_rows": rows}, workers=[{**participant, "epoch": 6}])

        with patch.object(tx, "_change_code", apply), patch.object(tx, "_confirm_drain", AsyncMock()) as drain:
            asyncio.run(tx._activate(NS(), {}, False, None, out, None, None))
        self.assertEqual(calls, [None, [9], [8, 9, 10]])
        self.assertNotIn("aborted", out)
        self.assertEqual(drain.await_count, 2)
        plan = {"source": {}, "runtime": {}}
        self.assertEqual(_verified_rows(out, plan, "apply"), calls[-1])
        undo = {"plan": deepcopy(out["plan"])}
        self.assertEqual(_verified_rows(undo, plan, "rollback", {"engine": out}), calls[-1])
        out["restoration"] = undo
        self.assertEqual(_verified_rows(out, plan, "trial"), calls[-1])
        simple = compact({"code": "TRIAL_RESTORED", "evidence": out})
        self.assertEqual(simple["attempts"], 3)
        self.assertTrue(all(r["baseline_restored"] for r in simple["retries"]))
        for bad in ({"attempt": 3}, {"restored": {}}, {"missing": []}, {"probe_rows": [9]},
                    {"probe_rows": [8, 10]}, {"probe_rows": [9, 3000]}, {"outcome": "ACCURACY_FAILED"},
                    {"aborted": {"worker": [{**participant, "pid": 367}]}}):
            with patch.dict(out["retries"][1], bad), self.assertRaises(ValueError):
                _verified_rows(out, plan, "trial")
        undo["plan"]["probe_rows"] = [9]
        with self.assertRaises(ValueError):
            _verified_rows(out, plan, "trial")

    def test_never_repeat_bad_output_or_unproven_restore(self):
        for exc in (tx.Refused("wrong", outcome="ACCURACY_FAILED"), tx.Uncertain("no ack"),
                    tx._Unexercised("absent", ["k"], [9])):
            fn = AsyncMock(side_effect=exc)
            with patch.object(tx, "_change_code", fn), self.assertRaises(type(exc)):
                asyncio.run(tx._activate(NS(), {}, False, None, {"request_id": "x", "timings": {}}, None, None))
            self.assertEqual(fn.await_count, 1)

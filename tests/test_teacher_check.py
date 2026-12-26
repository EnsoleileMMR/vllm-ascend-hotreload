"""A toy HTTP scorer changes its own predictions without changing subsequent forced prefixes."""

import copy
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from benchmarks import live_load, teacher_check


URL = "http://127.0.0.1:9012"


def _transport(callback):
    def serve(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/completions"
        assert body["temperature"] == 0 and body["logprobs"] == 2
        assert "allowed_token_ids" not in body and "logit_bias" not in body
        inputs = body["prompt"]
        if type(inputs[0]) is int:
            inputs = [inputs]
        choices = []
        for i, ids in enumerate(inputs):
            sampled, top = callback(i, ids, body["max_tokens"])
            tokens = [f"token_id:{t}" for t in sampled]
            scores = dict(tokens=tokens, token_logprobs=[row[t] for row, t in zip(top, sampled)],
                          top_logprobs=[{f"token_id:{k}": v for k, v in row.items()} for row in top])
            choices.append(dict(index=i, token_ids=sampled, logprobs=scores, finish_reason="length",
                                prompt_token_ids=ids))
        return httpx.Response(200, json=dict(
            choices=choices, model=body["model"],
            usage=dict(prompt_tokens=sum(map(len, inputs)), completion_tokens=len(inputs) * body["max_tokens"])))

    return httpx.MockTransport(serve)


def _reference(**kwargs):
    def greedy(i, prompt, steps):
        ids = [10 * (i + 1) + n for n in range(steps)]
        return ids, [{t: -1.0, 66: -1.5} for t in ids]
    return live_load.run(URL, "demo", max_tokens=3, top_k=2, lengths=(2,), transport=_transport(greedy), **kwargs)


def _fixed(i, prompt, steps):
    assert steps == 1
    target = 10 * (i + 1) + len(prompt) - 2
    return [target], [{target: -1.125, 66: -1.5}]


class TeacherScores(unittest.TestCase):
    def setUp(self):
        self.reference = _reference()
        self.baseline = teacher_check.run(URL, self.reference, transport=_transport(_fixed))

    def test_candidate_token_never_enters_next_prefix(self):
        observed = []

        def diverge(i, prompt, steps):
            observed.append(prompt)
            # Score the reference continuation even if another token is now greedy.
            return [99], [{99: -0.75, 10 + len(observed) - 1: -1.125}]

        result = teacher_check.run(URL, self.reference, baseline=self.baseline, transport=_transport(diverge))
        self.assertEqual(observed, [observed[0], observed[0] + [10], observed[0] + [10, 11]])
        self.assertTrue(result["ok"])
        self.assertEqual(result["summary"]["greedy_id_changes"], 3)
        self.assertEqual(result["summary"]["vs_baseline"]["max_abs_logprob"], 0)
        self.assertEqual(result["summary"]["vs_autoregressive"]["max_abs_logprob"], 0.125)

    def test_measure_real_probability_without_top_k_normalization(self):
        def shift(i, prompt, steps):
            target = 10 + len(prompt) - 2
            return [target], [{target: -1.25, 66: -1.75}]

        result = teacher_check.run(URL, self.reference, baseline=self.baseline, transport=_transport(shift))
        self.assertFalse(result["ok"])
        gap = result["summary"]["vs_baseline"]
        self.assertEqual(gap["outside_logprob_atol"], 3)
        self.assertAlmostEqual(gap["mean_abs_probability"], math.exp(-1.125) - math.exp(-1.25))
        self.assertTrue(teacher_check.run(URL, self.reference, baseline=self.baseline,
                                          transport=_transport(shift), atol=0.125)["ok"])

    def test_missing_or_clipped_reference_logprobs_do_not_pass(self):
        for score in (None, -9999):
            def unavailable(i, prompt, steps):
                second = {99: -0.72, 66: -1.4} if score is None else {99: -0.72, 11: score}
                return ([99], [second]) if len(prompt) == 3 else _fixed(i, prompt, steps)

            result = teacher_check.run(URL, self.reference, baseline=self.baseline, transport=_transport(unavailable))
            self.assertFalse(result["ok"])
            self.assertEqual(result["summary"]["scored_tokens"], 2)
            self.assertEqual(result["summary"]["vs_baseline"]["n"], 2)
            self.assertIn("error", result["records"][1])
            self.assertNotIn("logprob", result["records"][1])
            with self.assertRaises(ValueError):
                teacher_check.run(URL, self.reference, baseline=result, transport=_transport(_fixed))

    def test_http_failure_does_not_score_as_zero_error(self):
        broken = httpx.MockTransport(lambda request: httpx.Response(503))
        result = teacher_check.run(URL, self.reference, baseline=self.baseline, transport=broken)
        self.assertFalse(result["ok"])
        self.assertEqual(result["summary"]["error_counts"], {"HTTP 503": 3})
        self.assertEqual(result["summary"]["vs_baseline"], {"n": 0})

    def test_batch_repeats_and_explicit_prompt_digest(self):
        prompts = [[101, 102], [104, 105]]
        ref = _reference(batch_size=2, repeats=2, prompts=prompts)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            teacher_check.run(URL, ref, transport=_transport(_fixed))
        result = teacher_check.run(URL, ref, prompts=prompts, transport=_transport(_fixed))
        self.assertTrue(result["ok"])
        self.assertEqual(result["summary"]["expected_tokens"], 12)
        self.assertEqual([r["token_id"] for r in result["records"]], [10, 20, 11, 21, 12, 22] * 2)

    def test_truncated_reordered_or_unrelated_baseline_rejected(self):
        for corrupt in (lambda x: x["records"].pop(), lambda x: x["records"].reverse(),
                        lambda x: x["records"][0].update(logprob=float("nan")),
                        lambda x: x["profile"].update(model="other")):
            bad = copy.deepcopy(self.baseline)
            corrupt(bad)
            with self.assertRaises(ValueError):
                teacher_check.run(URL, self.reference, baseline=bad, transport=_transport(_fixed))
        with self.assertRaises(ValueError):
            teacher_check.run(URL, _reference(seed=123), baseline=self.baseline, transport=_transport(_fixed))

    def test_cli_records_and_checks(self):
        original = live_load.run
        with tempfile.TemporaryDirectory() as d, patch("sys.stdout", new_callable=StringIO):
            reference, a, b = [Path(d) / file for file in ("greedy.json", "fixed_a.json", "fixed_b.json")]
            reference.write_text(json.dumps(self.reference), encoding="utf-8")
            flags = ["--reference", str(reference), "--base-url", URL]
            with patch.object(live_load, "run", side_effect=lambda *args, **kwargs:
                              original(*args, **{**kwargs, "transport": _transport(_fixed)})):
                self.assertEqual(teacher_check.main([*flags, "--output", str(a)]), 0)
                self.assertEqual(teacher_check.main([*flags, "--baseline", str(a), "--output", str(b)]), 0)
            self.assertEqual(json.loads(a.read_text(encoding="utf-8"))["mode"], "record")
            self.assertEqual(json.loads(b.read_text(encoding="utf-8"))["mode"], "compare")

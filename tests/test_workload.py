import unittest
from types import SimpleNamespace as NS

from vllm_ascend_hotreload.managed import workload
from vllm_ascend_hotreload.managed.planner import Rejected


class Workload(unittest.TestCase):
    def test_rejects_unknown_features_ambiguous_scores_and_unbounded_waves(self):
        valid = {"prompts": [[1, 2]], "max_tokens": 3}
        for extra in ({"run": "foo"}, {"prompts": []}, {"prompts": [[]]}, {"prompts": [[True]]},
                      {"prompts": [[1]] * 17}, {"max_tokens": -1}, {"max_tokens": 257},
                      {"prompts": [[1]] * 16, "max_tokens": 65}, {"logprobs": -1},
                      {"logprob_token_ids": []}, {"logprob_token_ids": [3, 3]},
                      {"logprobs": 1, "logprob_token_ids": [3]}):
            with self.subTest(extra=extra), self.assertRaises(Rejected):
                workload.validate({**valid, **extra})
        workload.validate(dict(valid, logprobs=0))
        workload.validate(dict(valid, logprob_token_ids=[3, 4]))

    def test_answer_includes_selected_ids_and_requires_finite_matching_probabilities(self):
        score = NS(rank=1, logprob=-3.0)
        item = NS(outputs=[NS(token_ids=[7], logprobs=[{7: score, 8: score}])])
        self.assertEqual(workload.answer(item, {}), [7])
        wanted = {"logprob_token_ids": [8]}
        self.assertEqual(workload.answer(item, wanted), ([7], [[(7, -3., 1), (8, -3., 1)]]))
        with self.assertRaises(ValueError):
            workload.answer(item, {"logprob_token_ids": [9]})
        score.logprob = float("inf")
        with self.assertRaises(ValueError):
            workload.answer(item, wanted)

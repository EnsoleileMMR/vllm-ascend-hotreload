import unittest
from vllm_ascend_hotreload.managed.evaluator import evaluate, _summary
from vllm_ascend_hotreload.managed.cli import parse, message


def run(speed, delta=1, output="stable"):
    return {"summary": {"tokens_s": _summary([speed-delta, speed, speed+delta])},
            "stable_output": True, "output_digest": output}


class Evaluator(unittest.TestCase):
    def test_accepts_only_separated_ranges(self):
        for speed, verdict in [(99, "INCONCLUSIVE"), (100, "INCONCLUSIVE"), (104, "IMPROVEMENT"),
                               (90, "REGRESSION")]:
            result = evaluate(run(100), run(speed), run(101))
            self.assertTrue(result["output_match"])
            self.assertEqual(result["verdict"], verdict)
        self.assertEqual(evaluate(run(100), run(131), run(110))["verdict"], "INCONCLUSIVE")

    def test_a_small_disjoint_win_requires_more_samples_than_the_default_screen(self):
        def phase(value, n):
            return dict(run(value, .01), samples=[{}] * n)
        def verdict(n, recovery):
            return evaluate(phase(100., n), phase(100.68, n), phase(recovery, n))
        self.assertEqual(verdict(3, 100.02)["verdict"], "INCONCLUSIVE")
        self.assertEqual(verdict(3, 100.02)["min_effect_pct"], 1.0)
        self.assertEqual(verdict(9, 100.02)["verdict"], "IMPROVEMENT")
        self.assertEqual(verdict(9, 100.6)["verdict"], "INCONCLUSIVE")

    def test_numeric_mismatch_overrides_speed(self):
        self.assertFalse(evaluate(run(5), run(100, output="bad"), run(5))["output_match"])
        self.assertFalse(evaluate(run(5), run(6), run(5, output="drift"))["recovery_match"])
        self.assertIsNone(_summary([0.2, None]))

    def test_benchmark_arguments(self):
        a = parse(["--target", "dev", "trial", "--plan", "abc", "--benchmark"])
        self.assertEqual(message(a)["benchmark"], 5)
        a = parse(["--target", "dev", "apply", "--trial", "t1", "--require-gain"])
        self.assertTrue(message(a)["require_gain"])

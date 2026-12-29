from pathlib import Path
from unittest import TestCase

from vllm_ascend_hotreload.verifier.full.compare import performance
from vllm_ascend_hotreload.verifier.full.runner import configuration
from vllm_ascend_hotreload.verifier.model import PASS, FAIL, INCONCLUSIVE

CONFIG = Path(__file__).resolve().parents[1]/"benchmarks/acceptance/a5.json"


class Perf(TestCase):
    def setUp(self):
        self.limits = configuration(CONFIG)[0]["performance"]
        self.base = {"qps":20., "token_s":160., "ttft_ms":100., "tpot_ms":50., "latency_p99_ms":600.,
                     "ttft_p99_ms":150., "tpot_p99_ms":100., "success":120, "failed":0, "requests":120,
                     "concurrency":4, "input_tokens":1200, "output_tokens":960}

    def compare(self, **changes):
        return performance([self.base]*3, [{**self.base, **changes}]*3, self.limits)

    def test_inclusive_threshold_and_one_bad_metric(self):
        self.assertEqual(self.compare(qps=19, tpot_ms=55, ttft_ms=110, tpot_p99_ms=120)["status"], PASS)
        for name, value in (("qps",18.999), ("tpot_ms",55.01), ("latency_p99_ms",721), ("token_s",140)):
            result = self.compare(**{name:value})
            self.assertEqual(result["status"], FAIL)
            self.assertEqual(result["metrics"][name]["status"], FAIL)
        self.limits["thresholds"]["qps"] = .1
        self.assertEqual(self.compare(qps=19)["status"], PASS)

    def test_reject_failed_or_malformed_samples(self):
        self.assertEqual(self.compare(success=119,failed=1)["status"], FAIL)
        for changes in [{"success":99,"requests":99}, {"input_tokens":1100}, {"concurrency":1},
                        {"qps":0.0}, {"ttft_ms":float("inf")}, {"output_tokens":900}]:
            self.assertEqual(self.compare(**changes)["status"], INCONCLUSIVE)
        self.assertEqual(performance([self.base]*2,[self.base]*2,self.limits)["status"], INCONCLUSIVE)

    def test_no_stable_performance_verdict_under_reference_drift(self):
        result = performance([self.base]*2+[{**self.base,"qps":25}],[self.base]*3,self.limits)
        self.assertEqual(result["status"], INCONCLUSIVE)
        self.assertGreater(result["metrics"]["qps"]["drift"],.1)
        self.limits["thresholds"].pop("ttft_ms")
        with self.assertRaises(ValueError):
            self.compare()

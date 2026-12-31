"""Experiment checks do not infer a passing safety verdict from latency alone."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch
import unittest

from benchmarks.accept_light import decision, gate_config, judge, main
from benchmarks.compare_light import aggregate, block_interval


class Gate(unittest.TestCase):
    def setUp(self):
        self.cfg = gate_config()
        self.summary = {"groups": {}, "comparisons": {}}
        self.good = dict(mean_saving_ms=1, p95_saving_ms=2, paired={"n":100}, n=100, block_ci=[.3, 2.4])
        for mode, case, arm in product(self.cfg["modes"], self.cfg["cases"], self.cfg["arms"]):
            key = "/".join([mode,case,arm])
            self.summary["groups"][key] = {
                "samples": 100, "blocks":Counter({i:20 for i in range(5)}),
                "gate_ms":{"n":100}, "loop_ms":{"n":100},
            }
            if arm != "B1":
                self.summary["comparisons"][key+"-B1"] = {metric:deepcopy(self.good) for metric in self.cfg["metrics"]}

    def test_all_primary_cases_and_both_metrics(self):
        self.assertEqual(judge(self.summary,self.cfg)["status"], "PASS")
        checks = self.summary["comparisons"]
        checks["eager/sample/A0-B1"]["gate_ms"]["mean_saving_ms"] = -1
        self.assertEqual(judge(self.summary,self.cfg)["status"], "PASS")
        for field, value in (("mean_saving_ms",0), ("p95_saving_ms",-1), ("block_ci",[0,1])):
            with self.subTest(field=field):
                check = checks["graph/model/A1-B1"]
                check["loop_ms"] = {**self.good, field:value}
                report = judge(self.summary, self.cfg)
                self.assertEqual(report["status"], "FAIL")
                self.assertEqual(report["failures"], ["graph/model/A1-B1/loop_ms"])
        self.summary["groups"]["eager/rank/B0"]["samples"] -= 1
        with self.assertRaises(ValueError):
            judge(self.summary,self.cfg)

    def test_nearest_rank_does_not_average_tail_percentiles(self):
        self.assertEqual(aggregate(range(1,101))["p95"], 95)
        self.assertIsNone(aggregate([None]))
        self.assertIsNone(block_interval([(1,1),(2,2)]))
        self.assertEqual(block_interval([(i,2) for i in range(5)]),[2,2])

    def test_qwen_decision_requires_one_model_token_and_previous_feedback(self):
        start = dict(index=-1, arm="B1", case="hc", block=1, warmup=True, planner_ns=1,
                     agent=dict(policy="qwen", choice=1, options=[0,1], token_ids=[16], feedback="none",
                                tokens=dict(completion_tokens=1, prompt_tokens=10), prompt_sha256="a"*64),
                     decision="validation_passed")
        history = {}
        decision(start,history,self.cfg)
        next_row = dict(start,index=0,warmup=False,actual_index=21)
        with self.assertRaises(ValueError):
            decision(next_row,history,self.cfg)
        feedback = "candidate=BLOCK_SIZE=256 verified=True restored=True verdict=validation_passed"
        next_row["agent"] = dict(start["agent"], feedback=feedback)
        decision(next_row,history,self.cfg)
        with self.assertRaises(ValueError):
            decision(dict(next_row,index=1),history,self.cfg)

    def test_missing_or_replayed_input_cannot_pass(self):
        with patch.object(Path, "mkdir"), patch.object(Path, "write_text") as write, patch("builtins.print"):
            self.assertEqual(main(["missing-light-evidence", "incomplete", "--output", "audit"]), 2)
            self.assertEqual(json.loads(write.call_args.args[0])["status"], "INCONCLUSIVE")

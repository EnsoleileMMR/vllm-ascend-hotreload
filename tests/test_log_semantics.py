"""Display the existing V3 projection, including its sparse per-participant fields."""
from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.tools import log_semantics as rules, render_log
from vllm_ascend_hotreload.verifier.v3 import answers
from vllm_ascend_hotreload.verifier.v3.log import observation
from . import test_select_python as python_fixture
from .test_log_render import experiment, proof


def projected(facts, ranks=(0, 1)):
    items = answers.aggregate(facts, ranks=ranks)
    return observation(dict(code="OBSERVED", answers=items, requested=answers.coverage(items, "selection")))


def points(rank, hits, total=2, omitted=0):
    return dict(check="python.coverage", object="Model.run", rank=rank, entry="HIT", mapped=total,
                hit_points=hits, missed_points=total-hits, omitted=omitted,
                result="INCOMPLETE" if omitted else "HIT" if hits else "NOT_HIT")


def logs(v):
    row = proof()
    row["verification"] = v
    original = deepcopy(row)
    results = [render_log(row, style=s) for s in ("brief", "human")]
    if row != original:
        raise AssertionError("rendering mutated a receipt")
    return results


class EvidenceTests(unittest.TestCase):
    def test_called_function_can_miss_all_changes(self):
        facts = [dict(check="python.execution", rank=i, object="Model.run", result="HIT", count=1) for i in (0, 1)]
        for t in logs(projected(facts + [points(0, 0), points(1, 0)])):
            self.assertIn("都调用了目标函数 run", t)
            self.assertIn("2 个进程都未执行这 2 处修改", t)
            self.assertNotIn("未能确认", t)
            self.assertNotIn("缺少证据", t)

    def test_per_rank_common_and_different_results_are_factored(self):
        for n in (0, 1):
            v = projected([points(0, 2), points(1, n)])
            self.assertEqual(v["answers"][0]["mapped"], 2)
            self.assertNotIn("mapped", v["answers"][0]["by_rank"][0])
            for t in logs(v):
                self.assertIn("进程 0 执行了全部 2 处修改", t)
                self.assertIn("进程 1 " + ("执行了 2 处修改中的 1 处" if n else "未执行这 2 处修改"), t)
                self.assertNotIn("已记录修改点", t)

    def test_equal_counts_are_not_a_union_of_executed_lines(self):
        for t in logs(projected([points(0, 1), points(1, 1)])):
            self.assertIn("2 个进程各执行了 2 处修改中的 1 处", t)
            self.assertNotIn("全部", t)

    def test_unmapped_and_unavailable_are_not_zero_hits(self):
        for t in logs(projected([points(0, 1, 1, 1), points(1, 0, 0, 2)])):
            self.assertIn("另有 1 处无法跟踪", t)
            self.assertIn("另有 2 处无法跟踪", t)
            self.assertNotIn("未执行", t)
            self.assertNotIn("执行了全部", t)
        for t in logs(projected([dict(points(0, 0), hit_points=None, result="NOT_OBSERVED")], ranks=[0])):
            self.assertIn("无法确认", t)
            self.assertNotIn("未执行", t)

    def test_missing_duplicate_and_truncated_participants(self):
        for facts, phrase in [([points(0, 1)], "进程 1 缺少记录"),
                              ([points(0, 1), points(1, 1), points(1, 2)], "进程 1 存在重复记录")]:
            for t in logs(projected(facts)):
                self.assertIn(phrase, t)
                self.assertIn("进程 0 执行了", t)
        for t in logs(projected([points(i, i % 2) for i in range(18)], ranks=range(18))):
            self.assertIn("进程明细不全", t)
            self.assertNotIn("进程 17 执行了", t)

    def test_inconsistent_record_is_not_a_positive_claim(self):
        for t in logs(projected([dict(points(0, 2), entry="NOT_HIT")], ranks=[0])):
            self.assertIn("无法确认", t)
            self.assertNotIn("全部", t)

    def test_triton_different_values_keep_reference_and_source(self):
        p = dict(check="parameters", field="BLOCK_SIZE", source="direct", reference=256, against="installation")
        facts = [dict(p, rank=0, actual=256, result="MATCH"),
                 dict(p, rank=1, actual=128, result="PARAMETER_MISMATCH")]
        for t in logs(projected(facts)):
            self.assertIn("进程 0 实测 BLOCK_SIZE 为 256", t)
            self.assertIn("进程 1 BLOCK_SIZE 实测为 128，预期为 256", t)
            self.assertNotIn("进程 0 BLOCK_SIZE 与预期不符", t)

    def test_replay_only_on_one_rank_does_not_certify_dispatch(self):
        facts = [dict(check="graph.replay", descriptor="4", rank=i, result=code,
                      actual_descriptors=["1"] if i else ["4"])
                 for i, code in enumerate(("HIT", "NOT_HIT"))]
        for t in logs(projected(facts)):
            self.assertIn("进程 0 回放了计算图（规格 4）", t)
            self.assertIn("进程 1 没有回放计算图（规格 4）", t)
            self.assertIn("实际回放的规格为 1", t)
            self.assertNotIn("下发", t)
            self.assertNotIn("包含目标实现", t)

    def test_per_rank_difference_cannot_be_masked_by_output_summary(self):
        facts = [dict(check="output.tokens", rank=i, result=code, against="baseline")
                 for i, code in enumerate(("MATCH", "OUTPUT_MISMATCH"))]
        for t in logs(dict(projected(facts), baseline_id="ref", output=dict(tokens="MATCH"))):
            self.assertIn("进程 1 生成结果与预期不符", t)
            self.assertIn("生成结果不一致", t)
            self.assertNotIn("与基线一致", t)

    def test_selected_scope_and_observed_counts(self):
        facts = [dict(check="triton.launch", rank=i, count=i+1, result="HIT") for i in [2, 5]]
        for t in logs(projected(facts, [2, 5])):
            self.assertIn("进程 2 向设备下发了算子（3 次）", t)
            self.assertIn("进程 5 向设备下发了算子（6 次）", t)
            self.assertNotIn("设备完成", t)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local CPython events")
    def test_live_python_changes_through_v3_projection(self):
        fixture = python_fixture.PythonEvidence()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.install(python_fixture.candidate("> 1", 2))
        reports = fixture.observe(lambda: (fixture.a.run(4, True), fixture.b.run(-1, False)))
        # Two independent receivers stand in for ranks; counts come from actual Python events.
        facts = [dict(rank=i, object="Model.run", check="python.execution", result="HIT", count=1,
                      coverage=reports[key]["coverage"]) for i, key in enumerate(("a", "b"))]
        raw = dict(code="OBSERVED", answers=answers.project(facts, dict(execution="coverage"), ranks=[0, 1]))
        text = render_log(raw)
        self.assertIn("进程 0 执行了全部 2 处修改", text)
        self.assertIn("进程 1 未执行这 2 处修改", text)
        self.assertNotIn("已发布", text)


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(rules._RULES))
        self.enterContext(patch.dict(rules._METRICS))

    def test_declarative_extension_and_duplicate_rejection(self):
        rules.register("config.effective", semantic="comparison", name="缓存大小")
        for t in logs(dict(answers=[dict(check="config.effective", result="MATCH", actual=128)])):
            self.assertIn("实测缓存大小为 128", t)
        for key in ("config.effective", "python.execution"):
            with self.assertRaises(ValueError):
                rules.register(key, semantic="execution", name="覆盖已有逻辑")
        with self.assertRaises(ValueError):
            rules.register("bad", semantic="invalid", name="错误")

    def test_custom_callback_is_isolated_and_sanitized(self):
        @rules.register("extra.check")
        def describe(row):
            row["ranks"].append(5)
            return "额外检查\n状态正常\x1b"

        for t in logs(dict(answers=[dict(check="extra.check", result="OBSERVED", ranks=[0])])):
            self.assertIn("额外检查 状态正常", t)
            self.assertNotIn("\x1b", t)

    def test_unknown_and_failed_handlers_report_facts_only(self):
        @rules.register("broken")
        def broken(row):
            raise ValueError("secret")

        for t in logs(dict(answers=[dict(check="broken", result="NOT_HIT"),
                                    dict(check="new.check", result="OBSERVED", extra="secret")])):
            self.assertIn("broken 未触发", t)
            self.assertIn("new.check 已记录", t)
            self.assertNotIn("secret", t)

    def test_custom_metric_uses_the_same_baseline_rules(self):
        rules.register_metric("cache_hit_rate", "缓存命中率", "%")
        row = experiment()
        row["metrics"] = dict(trial=dict(cache_hit_rate=60), baseline=dict(cache_hit_rate=50),
                              delta_pct=dict(cache_hit_rate=20))
        self.assertIn("缓存命中率从 50 变为 60%，增加 20.00%", render_log(row))
        self.assertIn("缓存命中率增加 20.00%", render_log(row, style="brief"))
        with self.assertRaises(ValueError):
            rules.register_metric("cache_hit_rate", "缓存命中率")

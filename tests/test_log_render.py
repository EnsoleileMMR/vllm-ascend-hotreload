"""Text is an optional view of a single existing result, never an acceptance decision."""
import copy
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from vllm_ascend_hotreload.tools import log_cli, render_log


def proof(*answers):
    return dict(code="LOG", kind="verifier", request_id="op", operation=dict(
        state="RELEASED", code="COMMITTED", tx_id="abcd1234extra", resident="candidate",
        revision=2, cleanup_confirmed=True, ranks=[{}, {}], gate_open=True),
        link="CANDIDATE", verification=dict(code="OBSERVED", request_id="obs", scope=dict(complete=True),
        baseline_id="ref", answers=list(answers), cost=dict(requests=1, generated_tokens=3)))


def experiment():
    return dict(kind="optimization", code="LOG", log_id="results", operation=dict(tx_id="abcd1234extra"),
                case=dict(name="sse", mode="Eager", input_tokens=128, output_tokens=32, concurrency=1,
                          requests=8, warmup=2, tool="http"), metrics=dict(baseline=dict(ttft_ms=10, qps=0),
                trial=dict(ttft_ms=9, qps=2), delta_pct=dict(ttft_ms=-10, qps=None)),
                decision="keep", artifacts=dict(trial=dict(samples=8, failures=1)))


class RenderTests(unittest.TestCase):
    def test_named_launch_and_partial_graph_coverage(self):
        row = proof(dict(check="triton.launch", hit="HIT", hits=2, expected_count=2),
                    dict(check="parameters", source="capture", field="BLOCK_SIZE", result="MATCH", actual=256),
                    dict(check="graph.provenance", descriptor="1", hit="HIT", hits=2, expected_count=2),
                    dict(check="output.tokens", comparison="MATCH", result="MATCH"))
        row["verification"]["graph"] = dict(complete=True, rebuilt=dict(covered=2, expected=8))
        original = copy.deepcopy(row)
        for style in ("human", "brief"):
            text = render_log(row, style=style, round_id="G6")
            for part in ["G6", "都向设备下发了算子", "录制计算图时，实测 BLOCK_SIZE 为 256",
                         "重建的 8 张计算图中，本次检查覆盖了 2 张", "3 个 Token 与基线一致"]:
                self.assertIn(part, text)
            for internal in ("设备完成", "COMMITTED", "Rank", "主机发射", "HIT", "CANDIDATE", "｜"):
                self.assertNotIn(internal, text)
            if style == "human":
                self.assertIn("abcd1234", text)
                self.assertIn("回放了包含目标实现的计算图", text)
            else:
                self.assertIn("已回放目标计算图", text)
            self.assertEqual("\n" in text, style == "human")
        self.assertEqual(original, row)

    def test_complete_does_not_mean_matching_or_executing(self):
        row = proof(dict(check="python.execution", hit="NOT_HIT", hits=0, expected_count=2),
                    dict(check="parameters", field="BLOCK_SIZE", result="PARAMETER_MISMATCH",
                         comparison="DIFFERENT", actual=128, reference=256))
        row["verification"]["output"] = dict(tokens="OUTPUT_MISMATCH", first_diff_index=0)
        text = render_log(row, style="brief")
        for part in ["已发布", "没有调用目标函数", "实测为 128，预期为 256", "生成结果不一致", "第 1 个 Token"]:
            self.assertIn(part, text)
        row["verification"].update(scope=dict(complete=False), cleanup=dict(confirmed=False))
        self.assertIn("尚未确认临时探针已清理", render_log(row, style="brief"))
        self.assertIn("部分检查缺少证据", render_log(row))

    def test_raw_collect_no_secrets_and_no_phantom_comparison(self):
        row = dict(code="OBSERVED", action="collect", complete=True, input="secret",
                   observations=[dict(check="output.tokens", actual=[5555], result="OBSERVED"),
                                 dict(check="parameters", field="arg.text", actual="secret", result="OBSERVED"),
                                 dict(check="python.execution", result="HIT", rank=0)])
        text = render_log(row)
        self.assertIn("没有基线", text)
        self.assertIn("调用了目标函数", text)
        for part in ["secret", "5555", "已发布"]:
            self.assertNotIn(part, text)
        row.update(code="BASELINE_RECORDED", action="baseline", baseline_id="id")
        self.assertIn("已记录基线", render_log(row))
        self.assertNotIn("与基线一致", render_log(row))

    def test_grid_or_artifact_alone_remain_visible(self):
        for field, value, expected in [("grid", [8, 1, 1], "执行网格为 8×1×1"),
                                       ("artifact", "a1b2c3d4ef", "编译产物的编号为 a1b2c3d4")]:
            row = proof(dict(check="parameters", field=field, actual=value, result="OBSERVED"))
            self.assertIn(expected, render_log(row, style="brief"))

    def test_binding_install_and_isolation(self):
        row = proof(dict(check="binding", result="MATCH"))
        row["operation"].update(code="CANDIDATE_INSTALLED", state="INSTALLED", gate_open=False)
        text = render_log(row, style="brief")
        self.assertIn("未发布", text)
        self.assertIn("未验证实际执行", text)
        row["operation"].update(state="UNCONFIRMED", code="COMMIT_UNKNOWN", isolated=True)
        self.assertIn("已隔离", render_log(row))
        self.assertNotIn("已发布", render_log(row))
        self.assertNotIn("已发布", render_log(dict(code="COMMITTED")))

    def test_recovery_status_is_distinct_from_replay_and_rollback(self):
        row = proof()
        del row["verification"]
        row.update(kind="rollback", rollback=dict(restoration="CONFIRMED",
                   impact=dict(publication_id="original-tx"), checks=dict(graph="OBSERVED")))
        row["operation"].update(code="ROLLED_BACK", resident="base")
        text = render_log(row)
        for part in ["original", "已回滚到初始版本", "没有恢复后的推理测试记录", "未验证实际回放"]:
            self.assertIn(part, text)
        row["operation"]["code"] = "RESTORED_AFTER_ERROR"
        self.assertNotIn("已回滚", render_log(row))
        self.assertIn("操作失败", render_log(row))
        row["rollback"]["restoration"] = "UNCONFIRMED"
        self.assertIn("恢复未确认", render_log(row))

    def test_partial_hit_and_graph_only(self):
        row = proof(dict(check="graph.replay", hit="PARTIAL_HIT", hits=1, expected_count=2, descriptor="4"))
        text = render_log(row)
        self.assertIn("在 2 个受测进程中，只有 1 个回放了计算图（规格 4）", text)
        self.assertNotIn("向设备下发", text)
        self.assertNotIn("包含目标实现", text)

    def test_only_suppress_duplicate_graph_facts_in_the_same_scope(self):
        row = proof(dict(check="graph.provenance", hit="HIT", ranks=[0, 1], descriptor="1"),
                    dict(check="graph.replay", hit="HIT", ranks=[0, 1], descriptor="4"),
                    dict(check="graph.replay", hit="NOT_HIT", ranks=[2], descriptor="1"),
                    dict(check="parameters", field="BLOCK_SIZE", actual=128, source="capture", result="MATCH"),
                    dict(check="parameters", field="BLOCK_SIZE", actual=256, source="direct", result="MATCH"))
        text = render_log(row, style="brief")
        for label in ("回放了计算图（规格 4）", "没有回放计算图（规格 1）",
                      "录制计算图时，实测 BLOCK_SIZE 为 128", "实测 BLOCK_SIZE 为 256"):
            self.assertIn(label, text)

    def test_optimization_units_zero_denominator_and_unsafe_text(self):
        row = experiment()
        row.update(change="x\nfake\x1b[2J", decision="hello\rworld\u202e")
        text = render_log(row)
        for part in ["首个 Token 的等待时间从 10 变为 9 毫秒，缩短 10.00%", "从 0 变为 2 次/秒，无法计算变化率",
                     "预热 2 次", "本轮有 8 条样本", "本轮有 1 次请求失败", "数据由调用方提供", "x fake"]:
            self.assertIn(part, text)
        self.assertFalse(any(c in text for c in ("\x1b", "\r", "\u202e", "\nfake")))
        row["metrics"].pop("baseline")
        text = render_log(row, style="brief")
        self.assertIn("未提供性能基线", text)
        self.assertIn("首个 Token 的等待时间为 9 毫秒", text)
        self.assertNotIn("%", text)
        self.assertIn("1 次请求失败", text)
        self.assertNotIn("Agent 记录", text)

    def test_real_words_without_inventing_an_optimization_decision(self):
        row = experiment()
        row["case"]["mode"] = "FULL_DECODE_ONLY"
        row["metrics"] = dict(baseline=dict(output_tok_s=50, tpot_ms=12, qps=1),
                              trial=dict(output_tok_s=45, tpot_ms=12, qps=1.02),
                              delta_pct=dict(output_tok_s=-10, tpot_ms=0, qps=2))
        row["decision"] = "已回滚"
        for style in ("human", "brief"):
            text = render_log(row, style=style, round_id="G7")
            for fact in ("解码图模式", "1 路并发", "实测 8 次", "降低 10.00%", "没有变化", "提高 2.00%"):
                self.assertIn(fact, text)
            for label in ("已回滚", "稳定提速", "FULL_DECODE_ONLY", "TPOT", "QPS", "abcd1234extra"):
                self.assertNotIn(label, text)

    def test_review_receipt_does_not_assert_inference_or_replay(self):
        row = proof(dict(check="graph.binding", result="OBSERVED"))
        row["verification"]["graph"] = dict(complete=True, rebuilt=dict(covered=2, expected=2))
        row["operation"]["admission_closed_ns"] = 4264055960
        text = render_log(row)
        self.assertIn("暂停接单 4.26 秒后，服务已恢复接单", text)
        self.assertIn("检查覆盖了全部 2 张重建的计算图", text)
        self.assertIn("未检查计算图是否实际回放", text)
        self.assertNotIn("已回放", text)
        self.assertNotIn("与基线一致", text)

    def test_restored_declaration_and_observation_are_separate(self):
        row = proof(dict(check="parameters", field="BLOCK_SIZE", source="direct", result="PARAMETER_MISMATCH",
                         actual=512, reference=1024))
        row["operation"].update(code="ROLLED_BACK", resident="base")
        row.update(kind="rollback", link="SAME_REVISION", rollback=dict(restoration="CONFIRMED",
                   impact=dict(parameter_changes=[dict(comparable=True, field="BLOCK_SIZE", installed=256,
                                                        parent=1024)])))
        for style in ("brief", "human"):
            text = render_log(row, style=style)
            self.assertIn("配置中的 BLOCK_SIZE 从 256 恢复为 1024", text)
            self.assertIn("实测为 512，预期为 1024", text)
            self.assertNotIn("实测 BLOCK_SIZE 为 1024", text)

    def test_missing_evidence_does_not_become_a_match_or_an_execution(self):
        row = proof(dict(check="triton.launch", hit="UNKNOWN", hits=1, expected_count=2, gap_count=1),
                    dict(check="output.tokens", result="MATCH", gap_count=1))
        text = render_log(row, style="brief")
        self.assertIn("无法确认是否向设备下发", text)
        self.assertNotIn("与基线一致", text)
        self.assertNotIn("都向设备下发", text)

    def test_cli_flags_and_default_json(self):
        for kind, cls, method, row in [("verifier", log_cli.Verifier, "log", proof()),
                                       ("rollback", log_cli.Rollback, "log", dict(code="NO_LOG")),
                                       ("optimization", log_cli.OptimizationLog, "read", experiment())]:
            for style in (None, "human", "brief"):
                args = [kind, "--target", "dev", "--last"]
                if style:
                    args += ["--"+style, "--round-id", "E2"]
                with patch.object(cls, method, return_value=row) as read, redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(log_cli.main(args), int(row["code"] == "NO_LOG"))
                read.assert_awaited_once()
                if style:
                    self.assertEqual(out.getvalue(), render_log(row, style=style, round_id="E2") + "\n")
                else:
                    self.assertEqual(json.loads(out.getvalue()), row)

    def test_bad_flags_fail_before_any_append(self):
        with patch.object(log_cli.OptimizationLog, "record") as record, redirect_stderr(io.StringIO()):
            for flags in [["--brief", "--human"], ["--round-id", "id"], ["--brief", "--round-id", "a\nb"]]:
                with self.assertRaises(SystemExit) as ex:
                    log_cli.main(["optimization", "--target", "dev", "--file", "-", *flags])
                self.assertEqual(ex.exception.code, 2)
            record.assert_not_called()
        for kwargs in [dict(style="unknown"), dict(round_id="bad\nid")]:
            with self.assertRaises(ValueError):
                render_log(proof(), **kwargs)

    def test_cli_record_once_no_followup_read(self):
        with patch.object(log_cli.OptimizationLog, "record", return_value=dict(experiment(), code="LOG_RECORDED")) as write, \
             patch.object(log_cli.OptimizationLog, "read", side_effect=AssertionError), \
             patch.object(log_cli, "_input", return_value={}), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(log_cli.main(["optimization", "--target", "dev", "--file", "-", "--brief"]), 0)
        write.assert_awaited_once()
        self.assertIn("首个 Token 的等待时间缩短 10.00%", out.getvalue())

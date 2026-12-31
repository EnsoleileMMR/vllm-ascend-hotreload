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
            for part in ["G6", "abcd1234", "主机发射 2/2 Rank", "捕图 BLOCK_SIZE=256", "捕获并回放",
                         "覆盖重建图 2/8", "3 Token 与基线一致"]:
                self.assertIn(part, text)
            self.assertNotIn("设备完成", text)
            self.assertEqual("\n" in text, style == "human")
        self.assertEqual(original, row)

    def test_complete_does_not_mean_matching_or_executing(self):
        row = proof(dict(check="python.execution", hit="NOT_HIT", hits=0, expected_count=2),
                    dict(check="parameters", field="BLOCK_SIZE", result="PARAMETER_MISMATCH",
                         comparison="DIFFERENT", actual=128, reference=256))
        row["verification"]["output"] = dict(tokens="OUTPUT_MISMATCH", first_diff_index=0)
        text = render_log(row, style="brief")
        for part in ["已发布", "未命中", "参数不符", "参考 256", "Token 不一致", "首差下标 0"]:
            self.assertIn(part, text)
        row["verification"].update(scope=dict(complete=False), cleanup=dict(confirmed=False))
        self.assertIn("清理未确认", render_log(row, style="brief"))
        self.assertIn("所选证据不全", render_log(row))

    def test_raw_collect_no_secrets_and_no_phantom_comparison(self):
        row = dict(code="OBSERVED", action="collect", complete=True, input="secret",
                   observations=[dict(check="output.tokens", actual=[5555], result="OBSERVED"),
                                 dict(check="parameters", field="arg.text", actual="secret", result="OBSERVED"),
                                 dict(check="python.execution", result="HIT", rank=0)])
        text = render_log(row)
        self.assertIn("无基线对比", text)
        self.assertIn("Python 入口", text)
        for part in ["secret", "5555", "已发布"]:
            self.assertNotIn(part, text)
        row.update(code="BASELINE_RECORDED", action="baseline", baseline_id="id")
        self.assertIn("基线已记录", render_log(row))
        self.assertNotIn("与基线一致", render_log(row))

    def test_grid_or_artifact_alone_remain_visible(self):
        for field, value, expected in [("grid", [8, 1, 1], "grid=8×1×1"), ("artifact", "a1b2c3d4ef", "编译产物 a1b2c3d4")]:
            row = proof(dict(check="parameters", field=field, actual=value, result="OBSERVED"))
            self.assertIn(expected, render_log(row, style="brief"))

    def test_binding_install_and_isolation(self):
        row = proof(dict(check="binding", result="MATCH"))
        row["operation"].update(code="CANDIDATE_INSTALLED", state="INSTALLED", gate_open=False)
        text = render_log(row, style="brief")
        self.assertIn("未发布", text)
        self.assertIn("未查执行", text)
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
        for part in ["original", "已回滚 base", "未附恢复后推理证据", "未附图回放证据"]:
            self.assertIn(part, text)
        row["operation"]["code"] = "RESTORED_AFTER_ERROR"
        self.assertNotIn("已回滚", render_log(row))
        self.assertIn("操作失败", render_log(row))
        row["rollback"]["restoration"] = "UNCONFIRMED"
        self.assertIn("恢复未确认", render_log(row))

    def test_partial_hit_and_graph_only(self):
        row = proof(dict(check="graph.replay", hit="PARTIAL_HIT", hits=1, expected_count=2, descriptor="4"))
        text = render_log(row)
        self.assertIn("图规格 4 回放部分命中 1/2 Rank", text)
        self.assertNotIn("主机发射", text)
        self.assertNotIn("捕获并回放", text)

    def test_only_suppress_duplicate_graph_facts_in_the_same_scope(self):
        row = proof(dict(check="graph.provenance", hit="HIT", ranks=[0, 1], descriptor="1"),
                    dict(check="graph.replay", hit="HIT", ranks=[0, 1], descriptor="4"),
                    dict(check="graph.replay", hit="NOT_HIT", ranks=[2], descriptor="1"),
                    dict(check="parameters", field="BLOCK_SIZE", actual=128, source="capture", result="MATCH"),
                    dict(check="parameters", field="BLOCK_SIZE", actual=256, source="direct", result="MATCH"))
        text = render_log(row, style="brief")
        for label in ("图规格 4 回放", "图规格 1 回放未命中", "捕图 BLOCK_SIZE=128", "实测 BLOCK_SIZE=256"):
            self.assertIn(label, text)

    def test_optimization_units_zero_denominator_and_unsafe_text(self):
        row = experiment()
        row.update(change="x\nfake\x1b[2J", decision="hello\rworld\u202e")
        text = render_log(row)
        for part in ["TTFT(ms) 10→9（-10.00%）", "QPS 0→2（变化率不可用）", "预热2", "候选样本8，失败1",
                     "调用方提供测量值", "Agent 记录 hello world"]:
            self.assertIn(part, text)
        self.assertFalse(any(c in text for c in ("\x1b", "\r", "\u202e", "\nfake")))
        row["metrics"].pop("baseline")
        text = render_log(row, style="brief")
        self.assertIn("未提供性能基线", text)
        self.assertIn("TTFT(ms) 9", text)
        self.assertNotIn("%", text)
        self.assertIn("失败1", text)
        self.assertNotIn("Agent 记录", text)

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
        self.assertIn("TTFT -10.00%", out.getvalue())

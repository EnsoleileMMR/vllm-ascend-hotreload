"""Structured local log interfaces. The caller owns text and interpretation."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.tools import log_cli
from vllm_ascend_hotreload.tools.log_views import compact
from vllm_ascend_hotreload.verifier.v3.log import observation


class ViewTests(unittest.TestCase):
    def test_cli_rejects_old_flags_and_conflicts_before_write(self):
        with patch.object(log_cli.OptimizationLog, "record") as write:
            for flags in (["--brief"], ["--human"], ["--round-id", "r"], ["--compact", "--detail"]):
                with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as ex:
                    log_cli.main(["optimization", "--target", "dev", "--file", "-", *flags])
                self.assertEqual(ex.exception.code, 2)
                self.assertEqual(json.loads(error.getvalue())["code"], "INVALID_ARGUMENTS")
            write.assert_not_called()

    def test_one_write_json_no_follow_up_read(self):
        response = dict(kind="optimization", code="LOG_RECORDED", log_id="id")
        with patch.object(log_cli.OptimizationLog, "record", return_value=response) as write, \
             patch.object(log_cli.OptimizationLog, "read", side_effect=AssertionError), \
             patch.object(log_cli, "_input", return_value={}), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(log_cli.main(["optimization", "--target", "dev", "--file", "-", "--compact"]), 0)
        write.assert_awaited_once_with(compact=True, detail=False)
        self.assertEqual(json.loads(out.getvalue()), response)

    def test_failed_read_preserves_exit_and_json(self):
        error = dict(code="EVIDENCE_MISMATCH", reason="wrong receipt")
        with patch.object(log_cli.Rollback, "log", return_value=error), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(log_cli.main(["rollback", "--target", "dev", "--last", "--detail"]), 1)
        self.assertEqual(json.loads(out.getvalue()), error)
        self.assertEqual(compact(error), error)

    def test_compact_retains_differences_and_declares_omissions(self):
        items = [dict(check="binding", object=str(i), result="MATCH") for i in range(20)]
        items.append(dict(check="output.tokens", result="OUTPUT_MISMATCH", comparison="DIFFERENT"))
        row = dict(code="LOG", kind="verifier", verification=dict(answers=items, scope=dict(complete=True)))
        view = compact(row)["verification"]
        self.assertEqual(view["answers"][0]["result"], "OUTPUT_MISMATCH")
        self.assertTrue(view["scope"]["complete"])
        self.assertEqual((view["omitted_answers"], view["omitted_exceptions"]), (5, 0))
        items.extend([items[-1]] * 16)
        self.assertEqual(compact(row)["verification"]["omitted_exceptions"], 1)
        self.assertEqual(len(items), 37)

    def test_detail_keeps_coverage_and_redacts_output_vectors(self):
        row = dict(code="OBSERVED", requested=dict(complete=True), raw=["secret"],
                   observations=[dict(check="output.tokens", result="OUTPUT_MISMATCH", expected=[9], actual=[8])],
                   summary=dict(output=dict(actual=[8], tokens="OUTPUT_MISMATCH", first_diff_index=0),
                                graph=dict(selected=dict(covered=2, expected=2),
                                           rebuilt=dict(covered=2, expected=8), complete=True)))
        detail = observation(row, detail=True)
        self.assertTrue(detail["evidence"]["events_retained"])
        for key in ('"actual"', '"expected":[9]', "secret"):
            self.assertNotIn(key, json.dumps(detail, separators=(",", ":")))
        view = compact(dict(code="LOG", kind="verifier", verification=detail))["verification"]
        self.assertNotIn("evidence", view)
        self.assertEqual(view["output"]["first_diff_index"], 0)
        self.assertEqual(view["graph"]["rebuilt"], dict(covered=2, expected=8))
        self.assertEqual(view["graph"]["selected"], dict(covered=2, expected=2))

    def test_failure_is_not_a_successful_observation(self):
        raw = dict(code="QUARANTINED", reason="close", progress=dict(stage="failed"),
                   cleanup=dict(confirmed=False, open_windows=1))
        row = compact(dict(code="LOG", kind="verifier", verification=observation(raw)))["verification"]
        self.assertEqual(row["code"], raw["code"])
        self.assertEqual(row["reason"], "close")
        self.assertEqual(row["progress"], raw["progress"])
        self.assertFalse(row["cleanup"]["confirmed"])

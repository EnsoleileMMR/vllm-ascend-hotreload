"""The agent-facing CLI must not guess a target, a launch or a change."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from vllm_ascend_hotreload.managed import quick


class Quick(unittest.TestCase):
    def run_cli(self, args, request, expected=0):
        stdout = StringIO()
        with patch.object(quick, "request", request), redirect_stdout(stdout):
            self.assertEqual(quick.main(args.split()), expected, stdout.getvalue())
        result = json.loads(stdout.getvalue())
        self.assertIn("seconds", result)
        return result

    def test_launch_passes_native_argv_unmodified(self):
        native = ["vllm", "serve", "/model with spaces", "--data-parallel-size", "2",
                  "--some-future-option", "yes", "--"]
        with patch("vllm_ascend_hotreload.managed.serve.serve", new_callable=AsyncMock, return_value=17) as start:
            self.assertEqual(quick.main(["serve", "--", *native]), 17)
            start.assert_awaited_once_with("dev", native, None, auto_workspace=True)

    def test_no_implicit_choice(self):
        request = AsyncMock()
        with patch.object(quick, "_candidates", return_value=[]):
            self.assertEqual(self.run_cli("try", request, 1)["code"], "NO_TARGET")
        with patch.object(quick, "_candidates", return_value=[Path("a/control"), Path("b/control")]):
            self.assertEqual(self.run_cli("rollback", request, 1)["targets"], ["a", "b"])
        request.assert_not_awaited()

    def test_empty_invocation_is_read_only_discovery(self):
        deployments = {"code": "DEPLOYMENTS", "deployments": [{"target": "dev", "workspace": "/src"}]}
        request = AsyncMock()
        with patch.object(quick, "discover", new_callable=AsyncMock, return_value=deployments):
            reply = self.run_cli("", request)
        self.assertEqual(reply["deployments"], deployments["deployments"])
        request.assert_not_awaited()

    def test_spec_plan_is_independent_of_workspace_and_never_writes(self):
        request = AsyncMock(side_effect=[{"session": "s"},
                                         {"code": "PLANNED", "modify": ["engine"], "runtime": {"levels": ["L0"]},
                                          "invalidate_prefix_cache": False}])
        desired = {"settings": {"max_num_seqs": 8}}
        with patch.object(quick, "read_spec", return_value=desired):
            reply = self.run_cli("reload --target dev --dry-run --spec -", request)
        request.assert_awaited_with("dev", "plan", session="s", desired=desired)
        self.assertEqual(reply["affected"], 1)
        self.assertNotIn("request_id", reply)

    def test_trial_and_undo_commands_are_pinned(self):
        request = AsyncMock(side_effect=[{"session": "s"}, {"code": "TRIAL_RESTORED", "trial_id": "id",
                                                              "revision": 3, "baseline_restored": True}])
        with patch.object(quick, "read_spec", return_value={"settings": {}}):
            reply = self.run_cli("try --target dev --spec -", request)
        self.assertEqual(reply["apply"], ["hr", "reload", "--trial", "id", "--target", "dev",
                                          "--session", "s", "--expected-revision", "3"])
        request = AsyncMock(side_effect=[{"session": "s", "revision": 6},
                                         {"code": "COMMITTED", "revision": 4, "replayed": True}])
        reply = self.run_cli("reload --target dev --trial id", request)
        self.assertEqual(reply["current_revision"], 6)
        self.assertNotIn("undo", reply)

    def test_trial_uses_registered_checkout(self):
        status = {"code": "READY", "session": "s", "workspace": "/real/edit"}
        done = {"code": "TRIAL_RESTORED", "trial_id": "test", "baseline_restored": True,
                "plan": {"runtime": {"levels": ["L0"]}, "source": {"definitions": [
                    {"module": "vllm.layer", "qualname": "Helper.method"}]}},
                "evidence": {"engine": {"validation": {"basis": "unchanged_baseline"}}}}
        request = AsyncMock(side_effect=[status, done])
        reply = self.run_cli("try --target dev --request-id test --expected-revision 4", request)
        request.assert_awaited_with("dev", "trial", session="s", request_id="test", on_busy="refuse",
                                    restart_equivalent=True, worktree="/real/edit", expected_revision=4, benchmark=3)
        self.assertEqual(reply["changed"], ["vllm.layer.Helper.method"])
        self.assertEqual(reply["validation"], "unchanged_baseline")
        self.assertEqual(reply["levels"], ["L0"])
        self.assertNotIn("evidence", reply)

    def test_pinned_session_and_missing_checkout(self):
        request = AsyncMock(return_value={"session": "new"})
        stale = self.run_cli("reload --target dev --session old", request, 1)
        self.assertEqual(stale["code"], "STALE_SESSION")
        self.assertEqual(self.run_cli("reload --target dev", request, 1)["code"], "WORKSPACE_NOT_ENROLLED")
        self.assertTrue(all(call.args == ("dev", "status") for call in request.await_args_list))

    def test_failed_rpc_prints_retry_id_and_failure_code(self):
        request = AsyncMock(side_effect=[{"session": "s"}, asyncio.TimeoutError()])
        reply = self.run_cli("rollback --request-id undo --target dev", request, 1)
        self.assertEqual((reply["code"], reply["request_id"]), ("UNAVAILABLE", "undo"))

    def test_no_partial_change_or_invalid_arguments(self):
        reply = {"code": "COLD_START_REQUIRED", "source": {
            "blockers": [{"code": "INITIALIZER_DEPENDENCY"}], "next_action": "serve --boot-worktree DIR"}}
        request = AsyncMock(side_effect=[{"session": "s", "workspace": "/edit"}, reply])
        self.assertEqual(self.run_cli("reload --target dev", request, 1)["blockers"], reply["source"]["blockers"])
        for args in ("try --benchmark 2", "reload --require-gain", "serve", "rollback -- bad",
                     "reload --trial x --spec -", "reload --trial x --dry-run", "reload --trial=",
                     "rollback --target=", "try --session=", "reload --request-id x --dry-run"):
            with self.subTest(args=args), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                quick.parse(args.split())
            self.assertEqual(json.loads(err.getvalue())["code"], "INVALID_ARGUMENTS")

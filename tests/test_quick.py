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

    def test_inspect_main_is_read_only_even_on_transport_failure(self):
        for reply, expected in (({"code": "OK"}, 0), (OSError("offline"), 1)):
            request = AsyncMock(side_effect=[{"session": "s"}, reply])
            result = self.run_cli("inspect --target dev --prefix model. --resources", request, expected)
            self.assertEqual(result["code"], "OK" if not expected else "UNAVAILABLE")
            self.assertNotIn("request_id", result)
            self.assertEqual(request.await_count, 2)
            request.assert_awaited_with("dev", "sites", session="s",
                                        selector={"prefix": "model.", "after": "", "resources": True})

    def test_distinguishes_score_drift_from_changed_tokens_or_logits(self):
        sample = {"tokens": "t", "sample_scores": "s", "logits": ["a", "b"]}
        out = quick.compact({"code": "REJECTED", "evidence": {
            "before": sample, "after": dict(sample, sample_scores="new"), "outcome": "ACCURACY_FAILED"}})
        self.assertEqual(out["matches_before"], {"tokens": True, "sample_scores": False, "logits": True})
        self.assertNotIn("reused_unwrapped", out)

    def test_custom_prompt_plan_and_input_errors(self):
        from tempfile import TemporaryDirectory
        request = AsyncMock(side_effect=[{"session": "s", "workspace": "here", "auto_resolve": True},
                                         {"code": "PLANNED", "modify": [], "invalidate_prefix_cache": True}])
        with TemporaryDirectory(dir=".") as d:
            path = Path(d) / "w.json"
            workload = dict(prompts=[[1, 2]], max_tokens=8)
            path.write_text(json.dumps(workload))
            self.run_cli(f"reload --target t --dry-run --workload {path}", request)
            self.assertEqual(request.await_args.kwargs["workload"], workload)
        with redirect_stderr(StringIO()):
            for args in ("reload --trial t --workload x", "try --spec - --workload -",
                         "try --workload - --logprob-ref -", "rollback --logprob-ref x"):
                with self.assertRaises(SystemExit):
                    quick.parse(args.split())

    def test_phase_coverage_is_an_explicit_workload_trial_option(self):
        request = AsyncMock(side_effect=[dict(session="s", workspace="here", auto_resolve=True),
                                         dict(code="TRIAL_RESTORED")])
        with patch.object(quick, "read_spec", return_value=dict(prompts=[[1]], max_tokens=1)):
            self.run_cli("try --target t --coverage phases --workload batch.json", request)
        self.assertEqual(request.await_args.kwargs["coverage"], "phases")
        with redirect_stderr(StringIO()):
            for args in ("try --coverage phases", "reload --coverage phases --workload w",
                         "try --coverage invalid --workload w"):
                with self.assertRaises(SystemExit):
                    quick.parse(args.split())

    def test_launch_passes_native_argv_unmodified(self):
        native = ["vllm", "serve", "/model with spaces", "--data-parallel-size", "2",
                  "--some-future-option", "yes", "--"]
        with patch("vllm_ascend_hotreload.managed.serve.serve", new_callable=AsyncMock, return_value=17) as start:
            self.assertEqual(quick.main(["serve", "--", *native]), 17)
            start.assert_awaited_once()
            self.assertEqual(start.await_args.args[:3], ("dev", native, None))
            self.assertTrue(start.await_args.kwargs["auto_workspace"])

    def test_serve_preserves_peer_and_cold_options(self):
        native = ["vllm", "serve", "/model", "--config", "unchanged.yaml"]
        with patch("vllm_ascend_hotreload.managed.serve.serve", new_callable=AsyncMock, return_value=0) as start:
            self.assertEqual(quick.main(["serve", "--pd-peer", "decode", "--", *native]), 0)
            self.assertEqual(start.await_args.args[1], native)
            self.assertEqual(start.await_args.kwargs["pd_peer"], "decode")
            self.assertEqual(quick.main(["serve", "--boot-worktree", "/new", "--restart-profile", "p",
                                         "--", *native]), 0)
            self.assertFalse(start.await_args.kwargs["auto_workspace"])
            self.assertEqual(start.await_args.kwargs["boot_worktree"], "/new")

    def test_verification_only_when_the_default_benchmark_cannot_run(self):
        for policies in ({"restart": {"mode": "cold_directory"}},
                         {"frontends": [{"features": {"kv_transfer": True}}]}):
            for flags, expected in (("", 0), (" --benchmark 5", 5)):
                request = AsyncMock(side_effect=[{"session": "s", "workspace": "/src", **policies},
                                                 {"code": "NOOP", "revision": 0}])
                self.run_cli("try --target dev" + flags, request)
                self.assertEqual(request.await_args.kwargs["benchmark"], expected)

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
                                    restart_equivalent=True, worktree="/real/edit", expected_revision=4, benchmark=0)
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
        self.assertEqual(reply["receipt"], ["ascend-hotreload", "--target", "dev", "--session", "s",
                                            "receipt", "--request-id", "undo", "--json"])
        self.assertEqual(request.await_count, 2)

    def test_blocked_second_revision_has_pinned_undo_and_compact_diagnostics(self):
        refusals = [{"symbol": "foo", "processes": ["private"]}] * 12
        request = AsyncMock(side_effect=[{"session": "s", "workspace": "/edit", "revision": 5, "auto_resolve": True},
                                         {"code": "ACTIVE_REVISION", "source": {"blockers": refusals}}])
        reply = self.run_cli("reload --target dev", request, 1)
        self.assertEqual(reply["undo"], ["hr", "rollback", "--target", "dev", "--session", "s",
                                         "--expected-revision", "5"])
        self.assertEqual(reply["blocker_count"], 12)
        self.assertNotIn("processes", reply["blockers"][0])
        self.assertTrue(request.await_args.kwargs["auto_resolve"])
        self.assertNotIn("restart_equivalent", request.await_args.kwargs)

    def test_uncertain_commit_cannot_display_a_passing_release(self):
        original = {"status":"PASS", "clean":True, "active_version":"v2", "recovery":"PASS"}
        reply = quick.compact({"code":"RECOVERY_REQUIRED", "evidence":{"verification":original}})
        self.assertEqual(reply["verification"]["status"], "INCONCLUSIVE")
        self.assertEqual(reply["verification"]["recovery"], "INCONCLUSIVE")
        self.assertIsNone(reply["verification"]["active_version"])
        self.assertFalse(reply["verification"]["clean"])
        self.assertEqual(original["status"], "PASS")

    def test_aborted_schedule_is_separate_from_unknown_recovery(self):
        difference = {"code": "TOKENS_CHANGED", "compared_requests": 8, "changed_token_sequences": 1}
        evidence = {"matches_reference": False, "limit_difference": difference, "baseline_restored": True}
        result = quick.compact({"code": "REJECTED", "evidence": {"engine": evidence}})
        self.assertEqual(result["limit_difference"], difference)
        self.assertFalse(result["matches_reference"])
        self.assertTrue(result["baseline_restored"])
        blocked = quick.compact({"code": "RECOVERY_REQUIRED", "evidence": evidence})
        self.assertNotIn("baseline_restored", blocked)
        self.assertEqual(blocked["next_action"], ["hr"])
        undo = quick.compact({"code": "ROLLED_BACK", "revision": 12, "restored_revision": 10,
                              "evidence": {"baseline_restored": False}})
        self.assertNotIn("baseline_restored", undo)
        self.assertEqual(undo["restored_revision"], 10)

    def test_cold_limit_approval_distinguishes_prior_and_target(self):
        def sample(*peaks):
            return {"per_core_metrics": [{"peak_active_reqs": n, "steps": 10} for n in peaks]}

        engine = {"policy": "approved-cold-target", "reference_pin": "a"*64, "matches_reference": False,
                  "reference_status": "APPROVED",
                  "limit_difference": {"code": "TOKENS_CHANGED"}, "before": sample(8),
                  "after": sample(7), "restoration": {"after": sample(8)}}
        info = quick.compact({"code": "TRIAL_RESTORED", "evidence": {"engine": engine}})
        self.assertTrue(info["canary_match"])
        self.assertFalse(info["matches_baseline"])
        self.assertNotIn("matches_reference", info)
        self.assertEqual(info["validation"], "cold_target")
        self.assertEqual(info["reference_pin"], "a"*64)
        self.assertEqual(info["reference_status"], "APPROVED")
        self.assertEqual(info["limit_difference"]["code"], "TOKENS_CHANGED")
        self.assertEqual(info["observed"], {k: {"peak_active_reqs": [n]}
                                            for k, n in (("before", 8), ("after", 7), ("restored", 8))})
        for code, pin in (("RECOVERY_REQUIRED", "a"*64), ("COMMITTED", "bad")):
            info = quick.compact({"code": code, "evidence": {**engine, "reference_pin": pin}})
            self.assertNotIn("canary_match", info)

    def test_limit_rejection_and_undo_name_the_actual_baseline(self):
        engine = {"policy": "unchanged", "matches_reference": False,
                  "after": {"per_core_metrics": [{"peak_scheduled_tokens": 111}, {"peak_scheduled_tokens": 114}]},
                  "restored": {"metrics": {"peak_scheduled_tokens": 128}}}
        info = quick.compact({"code": "REJECTED", "evidence": engine})
        self.assertFalse(info["canary_match"])
        self.assertEqual(info["validation"], "unchanged_baseline")
        self.assertEqual(info["observed"]["after"]["peak_scheduled_tokens"], [111, 114])
        self.assertEqual(info["observed"]["restored"]["peak_scheduled_tokens"], [128])
        info = quick.compact({"code": "ROLLED_BACK", "evidence": {
            "engine": {"policy": "restore-startup", "matches_reference": True}}})
        self.assertEqual(info["validation"], "startup")
        self.assertTrue(info["canary_match"])

    def test_triton_coverage_excludes_sibling_branches(self):
        plan = {"spec": {"kind": "triton"}, "modify": ["worker:0", "worker:1"],
                "runtime": {"kind": "triton", "levels": ["L1", "L2"], "recapture": True}}
        workers = [{"active": {"stats": {"calls": n, "recorded_launches": {"sibling": 42},
                                         "capture_calls": n, "rebuilt_chain": ["inner", "kernel"]}}}
                   for n in (4, 0)]
        info = quick.compact({"code": "REJECTED", "plan": plan, "evidence": {"workers": workers}})
        self.assertEqual(info["coverage"], {"workers": 2, "hit_workers": 1, "calls": 4, "capture_calls": 4})
        self.assertEqual(info["rebuilt_chain"], ["inner", "kernel"])

    def test_compact_counts_distinct_graph_programs_and_rebound_worker_slots(self):
        plan = {"spec": {"kind": "python"}, "modify": ["worker:0", "worker:1"],
                "source": {"executor_sites": ["model.forward"], "artifacts": {"ops.add": {"sha256": "a" * 64}}},
                "runtime": {"kind": "python", "levels": ["L0", "L1", "L2", "L3"], "recapture": True,
                            "capture_owners": ["target"]}}
        workers = [{"graph": {"descriptors": {"4-main": {}, "4-draft": {}},
                              "replays": {"4-main": 8, "4-draft": n, "unexpected": 7}},
                    "memory": {"extension_slots_free": 6 - n},
                    "active": {"stats": {"calls": 1, "joint": {"rebound_references": 2,
                                                              "helpers": {"model.forward@executor": n},
                                                              "compiled_programs": 4,
                                                              "invalidated_caches": n}}}}
                   for n in (0, 1)]
        info = quick.compact({"code": "REJECTED", "plan": plan, "evidence": {"workers": workers}})
        data = info["coverage"]
        self.assertEqual((data["graph_programs"], data["replayed_programs"]), (4, 3))
        self.assertEqual((data["rebound_references"], data["invalidated_caches"]), (4, 1))
        self.assertEqual(data["min_extension_slots_free"], 5)
        self.assertEqual(data["capture_owners"], ["target"])
        self.assertEqual(data["executor_calls"], {"model.forward": [0, 1]})
        self.assertEqual(data["compiled_programs"], 8)

    def test_recording_counts_distinct_expected_programs_across_workers(self):
        graph = {"shapes": [1, 4], "descriptors": {
            str(n): {"owner": "target", "kind": "full", "num_tokens": n, "fields": {"num_tokens": n}}
            for n in (1, 4)}}
        workers = [{"graph": graph}, {"graph": graph}]
        stats = [{"joint": {"in_graph": ["f"], "launches": {"f": 500},
                            "recordings": {"1": {"f": 80}, "4": {"f": hits}, "8": {"f": 12}}}}
                 for hits in (1, 0)]
        self.assertEqual(quick._recorded_programs(workers, stats, None), {"f": {"expected": 4, "hit": 3}})
        self.assertEqual(quick._recorded_programs(workers, stats, ["unknown"]), {})
        stats[1] = {}
        self.assertEqual(quick._recorded_programs(workers, stats, None), {"f": {"expected": 4, "hit": 2}})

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

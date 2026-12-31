"""Policy selection, planning handoff and local deployment process boundary."""
import asyncio
import sys
from unittest.mock import AsyncMock, Mock, patch

import pytest

from vllm_ascend_hotreload.managed import quick
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.restart import NeedsRebuild


def run(argv, policy="agent", reply=None):
    args = quick.parse([argv[0], "--target", "dev", *argv[1:]])
    args.request_id = "req"
    status = dict(policy=policy, session="s1", workspace="here", revision=3, native_pid=42, auto_resolve=True)
    request = AsyncMock(side_effect=[status, reply or {"code": "NOOP"}])
    with patch.object(quick, "request", request):
        result = asyncio.run(quick.execute(args))
    return result, request


def test_inspect_ambiguous_owner_is_pinned_and_read_only():
    reply = dict(code="AMBIGUOUS_OWNER", matches=["model.a", "model.b"], count=2)
    result, request = run(["try", "--file", "m.py"], reply=reply)
    assert request.await_count == 2
    args = quick.parse(result["inspect_all"][1:])
    assert args.dry_run and args.all_matches and args.session == "s1" and args.expected_revision == 3
    assert args.target == "dev" and args.file == ["m.py"]
    reply["count"] = 3
    assert "inspect_all" not in run(["try", "--file", "m.py"], reply=reply)[0]


def test_restored_trial_separates_execution_benchmark_and_cold_canary():
    engine = dict(validation=dict(basis="cold_target", matches_target=True))
    reply = dict(code="TRIAL_RESTORED", baseline_restored=True, evidence=dict(engine=engine))
    for args in (["try"], ["try", "--full"]):
        info = run(args, reply=reply)[0]["experiment"]
        assert info["restored"] and info["cold_canary"] == "MATCH"
        assert not info["benchmark_decisive"] and info["cold_equivalence"] == "UNVERIFIED"
    reply["performance"] = dict(verdict="REGRESSION", output_match=True, recovery_match=True)
    assert quick._experiment(reply)["benchmark_decisive"]
    for key, value in (("unexercised", ["f"]), ("operator_only", ["k"]),
                       ("native_observation", [{"host_calls": 0}]), ("outcome", "NOT_HIT")):
        engine[key] = value
        assert not quick._experiment(reply)["benchmark_decisive"]
        del engine[key]


def test_joint_is_agent_only_and_uses_complete_worktree():
    assert run(["try", "--joint"], "strict")[0]["code"] == "AGENT_POLICY_REQUIRED"
    _, request = run(["try", "--joint"])
    fields = request.await_args.kwargs
    assert fields["agent_directed"] and fields["auto_resolve"] and fields["joint"]
    assert fields["worktree"] == "here"
    reply = run(["try", "--file", "m.py"], reply={"code": "NO_LIVE_TARGET"})[0]
    inspect = quick.parse(reply["inspect_joint"][1:])
    assert inspect.dry_run and inspect.joint and inspect.expected_revision == 3 and inspect.session == "s1"
    for args in (["try", "--joint", "--file", "m.py"], ["try", "--keep-on-success"],
                 ["try", "--benchmark", "5", "--", "tool"]):
        with pytest.raises(SystemExit):
            quick.parse(args)


def test_inactive_receivers_never_establish_a_decisive_result():
    stats = {"member_recordings": {"inactive": {"model.1": "model.0"}}}
    engine = {"workers": [{"active": {"stats": stats}}], "resource_delta": {"fds": 0, "rss_kb": 9}}
    reply = dict(code="TRIAL_RESTORED", baseline_restored=True, evidence=dict(engine=engine),
                 performance=dict(verdict="IMPROVEMENT", output_match=True, recovery_match=True))
    for args in (["try"], ["try", "--full"]):
        result = run(args, reply=reply)[0]
        assert result["experiment"]["execution"] == "partial"
        assert not result["experiment"]["benchmark_decisive"]
        if "--full" in args:
            assert result["evidence"]["engine"]["resource_delta"]["fds"] == 0
        else:
            assert result["resource_delta"] == {"rss_kb": 9}
    engine["resource_budget"] = {"blocked": False, "pending": 1}
    assert run(["try"], reply=reply)[0]["resource_delta"] == engine["resource_delta"]


def test_preflight_details_and_options_are_scoped_to_the_decision():
    reply = {"code": "AGENT_DECISION_REQUIRED", "source": {
        "blockers": [{"symbol": "M.run", "diagnostics": [{"reason": "NO_LIVE_RECEIVER"}]}]}}
    view = run(["try"], reply=reply)[0]
    assert "live receiver" in view["hint"] and view["blockers"][0]["symbol"] == "M.run"
    assert "runtime" not in view["runtime_context"] and view["runtime_context"]["workspace"] == "here"
    assert "runtime" in run(["try", "--full"], reply=reply)[0]["runtime_context"]
    for code in ("RECOVERY_REQUIRED", "BUSY", "UNAVAILABLE", "STALE_REVISION"):
        result = run(["try"], reply={"code": code})[0]
        assert "agent_options" not in result and "apply" not in result
        assert "receipt" in result or result["next_action"] == ["hr"]


def test_policy_is_chosen_at_launch():
    for options, expected in (([], "strict"), (["--policy", "agent"], "agent")):
        with patch("vllm_ascend_hotreload.managed.serve.serve", new_callable=AsyncMock) as start:
            quick.main(["serve", *options, "--", "vllm", "serve", "model"])
            assert start.await_args.kwargs["policy"] == expected
            assert start.await_args.args[1] == ["vllm", "serve", "model"]


def test_directives_require_enrolled_agent_policy():
    for argv in (["try", "--site", "model.a"], ["reload", "--agent-action", "restart", "--", "never"]):
        result, request = run(argv, "strict")
        assert result["code"] == "AGENT_POLICY_REQUIRED"
        assert request.await_count == 1
    controller = object.__new__(Controller)
    controller.policy = "strict"
    assert asyncio.run(controller.handle({"action": "plan", "agent_directed": True})) == {
        "code": "AGENT_POLICY_REQUIRED"}


def test_agent_and_strict_use_same_default_resolver():
    assert run(["try"])[1].await_args == run(["try"], "strict")[1].await_args
    _, request = run(["try", "--file", "a.py", "--file", "b.py", "--all-matches"])
    fields = request.await_args.kwargs
    assert fields["files"] == ["a.py", "b.py"] and fields["all_matches"]
    assert fields["agent_directed"] and "auto_resolve" not in fields
    _, request = run(["reload", "--file", "c.py", "--site", "model.a", "--dry-run"])
    assert request.await_args.args == ("dev", "plan")
    assert request.await_args.kwargs["site"] == "model.a"
    with patch.object(quick, "read_spec", return_value={"site": "model.a"}):
        _, request = run(["try", "--runtime-spec", "-"])
        assert request.await_args.kwargs["spec"] == {"site": "model.a"}
        assert "worktree" not in request.await_args.kwargs


def test_blocked_plan_preserves_reason_without_restart():
    for policy, expected in (("strict", "PLAN_UNRESOLVED"), ("agent", "AGENT_DECISION_REQUIRED")):
        controller = object.__new__(Controller)
        controller.policy = policy
        controller.companion = controller.uncertain = None
        controller.lock = asyncio.Lock()
        snapshot = Mock()
        snapshot.report.return_value = {}
        controller._dispatch = AsyncMock(side_effect=NeedsRebuild(snapshot, [{"code": "NO_LAUNCHER"}]))
        reply = asyncio.run(controller.handle({"action": "plan"}))
        result, request = run(["reload", "--dry-run"], policy, reply)
        assert result["code"] == expected and result["blockers"][0]["code"] == "NO_LAUNCHER"
        assert ("agent_options" in result) == (policy == "agent")
        assert request.await_count == 2


def test_external_execution_is_local_and_does_not_claim_a_commit():
    probe = ("import json,os; c=json.loads(os.environ['HR_CONTEXT']); "
             "assert c['action']=='restart' and c['native_pid']==42 and c['session']=='s1'")
    cmd = ["reload", "--agent-action", "restart", "--", sys.executable, "-c", probe]
    result, request = run(cmd)
    assert result["code"] == "EXTERNAL_EXITED" and not result["verified"]
    assert request.await_count == 1
    assert run(["reload", "--expected-revision", "1", *cmd[1:]])[0]["code"] == "STALE_REVISION"
    assert run([*cmd[:-1], "raise SystemExit(9)"])[0]["exit_code"] == 9
    with pytest.raises(SystemExit):
        quick.parse(["reload", "--dry-run", *cmd[1:]])

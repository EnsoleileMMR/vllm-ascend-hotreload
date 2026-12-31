from unittest.mock import AsyncMock, patch

from tests.test_agent_policy import run
from vllm_ascend_hotreload.live.activation import dispatch_sample


def test_dormant_terminal_requires_full_dispatch_capture_and_selection_probe():
    from types import SimpleNamespace
    from vllm_ascend_hotreload.live.graph import _capture_only_dispatch
    c = SimpleNamespace(probes={"entry": SimpleNamespace(branch_reads={"k": 0})})
    paths = dict(warmup={"1": {}, "2": {}}, capture={"1": {}, "2": {}})
    rows, warm = {"1": [8], "2": [8]}, {"1": [0], "2": [0]}
    assert _capture_only_dispatch(c, rows, warm, {"k"}, paths)
    assert not _capture_only_dispatch(c, rows, warm, {"other"}, paths)
    assert not _capture_only_dispatch(c, {"1": [8], "2": [0]}, warm, {"k"}, paths)
    assert not _capture_only_dispatch(c, rows, {"1": [0]}, {"k"}, paths)
    paths["capture"]["1"]["k"] = {"variant": 1}
    assert not _capture_only_dispatch(c, rows, warm, {"k"}, paths)


def test_unselected_and_unobserved_are_distinct():
    joint = dict(launches={"fast": 8, "idle": 0, "unknown": 0},
                 branch_reads={"idle": 0}, captures={"fast": 2})
    workers = [{"rank": 0, "active": {"stats": {"calls": 8, "joint": joint}}}]
    sample, = dispatch_sample(workers)
    assert [(x["symbol"], x["selections"]) for x in sample["terminals"]] == [
        ("idle", 0), ("unknown", None), ("fast", None)]
    evidence = dict(outcome="NOT_HIT", dispatch_sample=[sample], baseline_restored=True,
                    failure_at={"first_error": {"step": "verify_candidate"}}, branches={"rows": [7, 8]})
    reply = dict(code="REJECTED", evidence=evidence, evaluation={"phase": "publishing"})
    for args in (["try"], ["try", "--full"]):
        view, _ = run(args, reply=reply)
        gap = view["coverage_gap"]
        assert gap["sample"] == [sample] and gap["tested_rows"] == [7, 8]
        assert gap["stage"] == "verify_candidate" and gap["action"] == "vary_workload"
        assert view["experiment"]["restored"] and view["experiment"]["execution"] == "not_hit"
        assert not view["experiment"]["benchmark_decisive"]
    assert "coverage_gap" not in run(["try"], "strict", reply=reply)[0]


def test_activation_is_independent_of_workload_and_output():
    evidence = {"unexercised": ["later"], "validation": {"matches_baseline": True}}
    for action, code in (("reload", "COMMITTED"), ("try", "TRIAL_RESTORED")):
        info = run([action], "strict", reply=dict(code=code, evidence=evidence))[0]["experiment"]
        assert info["execution"] == "partial" and info["runtime_update"] == "ACCEPTED"
        assert info["output_check"] == "MATCH" and not info["benchmark_decisive"]
    info = run(["try"], "strict", reply=dict(code="REJECTED", evidence=evidence))[0]["experiment"]
    assert info["runtime_update"] == "UNCONFIRMED" and info["output_check"] == "MATCH"


def test_partial_handoff_preserves_unknown_branches():
    report = {"code": "EVALUATED_RESTORED", "evaluation": {"candidate_revision": 3},
              "baseline_restored": True, "evidence": {"unexercised": ["inactive"]}}
    with patch("vllm_ascend_hotreload.managed.ipc.directory"), patch(
            "vllm_ascend_hotreload.managed.ipc.call", AsyncMock(return_value=report)):
        view, _ = run(["try", "--", "measure"])
    assert view["unexercised"] == ["inactive"]
    assert view["coverage_gap"]["unexercised"] == ["inactive"]
    assert view["experiment"]["execution"] == "partial"
    assert not view["experiment"]["benchmark_decisive"]

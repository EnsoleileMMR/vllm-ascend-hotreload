"""Evidence boundaries for non-promotable single-group trials."""
import pytest
from tests.test_agent_policy import run
from vllm_ascend_hotreload.managed import quick
from vllm_ascend_hotreload.managed.restart_reference import _branch_checks


def test_outer_recovery_overrides_stale_engine_evidence():
    inner = dict(code="COMMITTED", baseline_restored=True, validation=dict(matches_baseline=True))
    for flag in ([], ["--full"]):
        reply = dict(code="RECOVERY_REQUIRED", evidence={"engine": inner}, baseline_restored=False)
        r, _ = run(["try", *flag], reply=reply)
        assert not r["experiment"]["restored"]
        assert r["experiment"]["runtime_update"] == "UNCONFIRMED"
        assert not r["experiment"]["benchmark_decisive"]
        assert "apply" not in r


def test_comparison_is_explicit_and_non_promotable():
    assert run(["try", "--compare-only"], "strict")[0]["code"] == "AGENT_POLICY_REQUIRED"
    for opts in (["--benchmark", "3"], ["--", "measure"], ["--file", "mod.py"]):
        with pytest.raises(SystemExit):
            quick.parse(["try", "--compare-only", *opts])
    evidence = dict(code="TRIAL_RESTORED", branches=dict(before="a", after="b", rows=[1]),
                    validation={"matches_baseline": True})
    result, inv = run(["try", "--compare-only"], reply=dict(
        code="TRIAL_RESTORED", baseline_restored=True, compare_only=True, evidence=evidence, revision=3))
    assert inv.await_args.kwargs["benchmark"] == 0
    assert "apply" not in result and result["experiment"]["output_check"] == "MISMATCH"
    assert result["experiment"]["runtime_update"] == "ACCEPTED"


def test_candidate_and_restoration_must_match_their_own_digests():
    a, b = "a" * 64, "b" * 64
    obs = dict(rows=[8], before=a, after=b, unwrapped=b, compare_only=True)
    assert not _branch_checks({"branches": obs}, [8])
    assert _branch_checks({"branches": obs}, [8], compare_only=True)
    assert not _branch_checks({"branches": dict(obs, unwrapped=a)}, [8], compare_only=True)
    for start, end in ((b,a),(b,b),(a,b),(a,a)):
        undo = dict(rows=[8], before=start, after=end)
        assert _branch_checks({"branches": undo}, [8], undo=True, compare_only=True,
                              original=obs) == (start == b and end == a)

"""Report observed graph replays separately from candidate acceptance."""
from tests.test_agent_policy import run


def test_new_tensor_path_keeps_unchanged_local_launch_in_joint_scope():
    from tests.test_jit_scope import SOURCE
    from tests.test_restart_equivalence import NAME, snapshot
    from vllm_ascend_hotreload.managed.changes import analyze_group

    before = SOURCE.replace("    else:\n        second[(1,)](x)\n", "")
    after = before.replace("    if primary:", "    if len(x) <= 8:\n        return x[0]\n    if primary:")
    _, bundle = analyze_group(snapshot(before, after))
    assert bundle["launches"] == [NAME + ".first"]
    assert {c["symbol"]: c["operation"] for c in bundle["changes"]} == {
        NAME + ".launch": "modify", NAME + ".first": "rebuild"}


def test_replay_preserves_all_ranks_and_does_not_promote_a_miss():
    a, b = [{"1": 2}, {"1": 3}], [{"1": 4}, {"1": 5}]
    engine = dict(after=dict(replay=b), restoration=dict(after=dict(replay=a)), outcome="NOT_HIT")
    for flags in ([], ["--full"]):
        view, _ = run(["try", *flags], reply=dict(code="TRIAL_RESTORED", baseline_restored=True,
                                                  evidence={"engine": engine}))
        assert view["graph_replay"] == dict(candidate=b, restored=a)
        assert view["experiment"]["execution"] == "not_hit"


def test_replay_abort_eager_and_explicit_rollback():
    a = [{"8": 2}]
    view, _ = run(["try"], reply=dict(code="REJECTED", evidence=dict(restored=dict(replay=a))))
    assert view["graph_replay"] == dict(restored=a)
    for code in ("ROLLED_BACK", "RECOVERY_REQUIRED"):
        view, _ = run(["rollback"], reply=dict(code=code, evidence=dict(after=dict(replay=a))))
        assert view.get("graph_replay") == (dict(restored=a) if code == "ROLLED_BACK" else None)
    eager, _ = run(["try"], reply=dict(code="TRIAL_RESTORED", evidence=dict(after=dict(replay=[{}]))))
    assert "graph_replay" not in eager

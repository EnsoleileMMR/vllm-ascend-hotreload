from types import SimpleNamespace as NS
from unittest.mock import patch

from vllm_ascend_hotreload.live_scheduler import step_idle
from vllm_ascend_hotreload.managed import capabilities as cap


class Legacy:
    def step(self):
        self.update_from_output(self._wait_for_output(self.execute_model()))

    def step_with_batch_queue(self):
        deferred_scheduler_output = self.schedule()
        self.batch_queue.appendleft(self.sample_tokens(deferred_scheduler_output))
        self.update_from_output()


def test_idle_requires_known_execution_contract():
    core = Legacy()
    core.batch_queue = None
    assert not step_idle(core)
    core.step_fn = core.step
    assert step_idle(core)
    core.step_fn = Legacy().step
    assert not step_idle(core)
    core.batch_queue = []
    core.step_fn = core.step_with_batch_queue
    assert step_idle(core)
    core.batch_queue.append(object())
    assert not step_idle(core)
    core.batch_queue.clear()
    core.deferred_step = object()
    assert not step_idle(core)
    core.deferred_step = None
    assert step_idle(core)


def test_snapshot_is_advisory_and_scoped():
    c = NS()
    m = [dict(instance="i1", pid=42, startup_settings=dict(enforce_eager=True))]
    with patch.object(cap, "environment", return_value={"vllm": "custom"}) as probe:
        initial = cap.report(c, m, "READY", 0)
        assert initial["capabilities"]["python"] == "UNKNOWN"
        assert initial["capabilities"]["graph_recapture"] == "NOT_APPLICABLE"
        result = dict(code="TRIAL_RESTORED", request_id="abc", revision=0, baseline_restored=True,
                      plan={"runtime": {"kind":"python"}},
                      evidence={"workers":[dict(ok=True, active={"stats":{"calls":2}})]})
        cap.record(c, m, result)
        assert cap.report(c, m, "READY", 0)["trial_evidence"] == {"python":"abc"}
        assert cap.report(c, m, "READY", 1)["trial_evidence"] == {}
        assert cap.report(c, m, "BUSY", 0)["trial_evidence"] == {}
        assert cap.report(c, [dict(instance="other",pid=42)], "READY", 0)["trial_evidence"] == {}
        cap.record(c, m, dict(result, code="RECOVERY_REQUIRED"))
        assert not cap.report(c, m, "READY", 0)["trial_evidence"]
        probe.assert_called_once()


def test_unknown_receipt_shape_cannot_change_transaction():
    c = NS()
    cap.record(c, [], dict(code="TRIAL_RESTORED", baseline_restored=True,
                           evidence={"workers":[None]}))
    assert not c._observed

"""Coverage records are additional diagnostics, never partial evidence of a miss."""

from copy import deepcopy
import unittest

from vllm_ascend_hotreload.live.coverage import checked, collect, deltas, summary
from vllm_ascend_hotreload.managed.planner import digest


class TrialCoverage(unittest.TestCase):
    def setUp(self):
        spec = self.spec = dict(site="definitions.test", targets=["engine.scheduler.step", "model.a", "model.b"],
                                variant="candidate")
        self.plan = dict(spec=spec, source={"owner": "mixed"}, modify=["engine", "worker:0"], workload={"k": 1})
        self.out = dict(request_id="trial", code="REJECTED",
                        workload={"id": digest(self.plan["workload"]), "instrumented": {"matched": True}})

        def group(worker, engine):
            result = {}
            for role, counts in (("worker", worker), ("engine", engine)):
                stats = dict(member_calls=counts, strategy="swap_definition", calls=sum(counts), errors=0,
                             installed=True, current=True, sealed=False)
                active = dict(stats=stats, digest=spec["variant"], site=spec["site"], variant=spec["variant"])
                receivers = spec["targets"][:1] if role == "engine" else spec["targets"][1:]
                result[role] = [dict(role=role, rank=0, pid=10, epoch=1, stage="built",
                                     active=active, receivers=receivers)]
            return result

        self.windows = [group([4, 2], [0]), group([5, 2], [1]), group([5, 3], [2])]

    def test_distinct_roles_and_nonzero_start(self):
        raw = collect(self.out, self.spec, *self.windows)
        self.out["phase_coverage"] = raw
        counts = summary(checked(self.out, self.plan))
        by_receiver = counts.pop("by_receiver")
        self.assertEqual(counts, dict(status="COMPLETE", canary=2, workload=2))
        self.assertEqual(by_receiver["model.a"], dict(canary=1, workload=0))
        self.assertEqual(by_receiver["model.b"], dict(canary=0, workload=1))
        self.assertEqual(by_receiver["engine.scheduler.step"], dict(canary=1, workload=1))
        self.assertEqual(deltas(raw["rows"][0]["counts"], 2), ([1, 0], [0, 1]))
        raw["rows"].pop()
        self.assertEqual(checked(self.out, self.plan), {"status": "UNKNOWN"})

    def test_replayed_counts_require_the_same_request_workload_and_candidate(self):
        for field in ("request_id", "workload_id", "variant"):
            raw = collect(self.out, self.spec, *self.windows)
            raw[field] = "different"
            self.out["phase_coverage"] = raw
            self.assertEqual(checked(self.out, self.plan), {"status": "UNKNOWN"})
        self.out["phase_coverage"] = {"status": "NOT_RUN"}
        self.assertEqual(checked(self.out, self.plan), {"status": "NOT_RUN"})
        self.out["code"] = "TRIAL_RESTORED"
        self.assertEqual(checked(self.out, self.plan), {"status": "UNKNOWN"})

    def test_bad_diagnostic_copies_are_never_zero_hits(self):
        for key, value in (("pid", 91), ("epoch", 2), ("role", "engine"), ("rank", False),
                           ("receivers", ["model.b", "model.a"]), ("stage", "clean")):
            cuts = deepcopy(self.windows)
            cuts[1]["worker"][0][key] = value
            self.assertEqual(collect(self.out, self.spec, *cuts), {"status": "UNKNOWN"})
        for counts in ([False, 2], [1], [5, -1], [9, 3], [1, 1], [2**63, 2]):
            cuts = deepcopy(self.windows)
            stats = cuts[1]["worker"][0]["active"]["stats"]
            stats.update(member_calls=counts, calls=sum(counts))
            self.assertEqual(collect(self.out, self.spec, *cuts), {"status": "UNKNOWN"})

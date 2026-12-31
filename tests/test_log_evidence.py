"""Structured evidence for scoped observations; no text or policy layer."""
import sys
import unittest

from vllm_ascend_hotreload.verifier.v3 import answers
from vllm_ascend_hotreload.verifier.v3.log import observation
from vllm_ascend_hotreload.rollback.log import replay_summary
from vllm_ascend_hotreload.tools.log_views import compact
from . import test_select_python as python_fixture


def projected(facts, ranks=(0, 1)):
    items = answers.aggregate(facts, ranks=ranks)
    return observation(dict(code="OBSERVED", answers=items, requested=answers.coverage(items, "selection")))


def points(rank, hits, total=2, omitted=0):
    return dict(check="python.coverage", object="Model.run", rank=rank, entry="HIT", mapped=total,
                hit_points=hits, missed_points=total-hits, omitted=omitted,
                result="INCOMPLETE" if omitted else "HIT" if hits else "NOT_HIT")


class EvidenceTests(unittest.TestCase):
    def test_entry_and_changed_region_differ(self):
        facts = [dict(check="python.execution", rank=i, object="Model.run", result="HIT", count=1) for i in (0, 1)]
        entry, coverage = projected(facts + [points(0, 0), points(1, 2)])["answers"]
        self.assertEqual(entry["hits"], 2)
        self.assertEqual(coverage["mapped"], 2)
        self.assertEqual([a["hit_points"] for a in coverage["by_rank"]], [0, 2])
        self.assertNotIn("hit_points", coverage)

    def test_safe_scalar_null_and_unmapped_reason(self):
        def sample(rank, value):
            return dict(check="python.execution", object="Runner.call", rank=rank, result="HIT",
                        coverage=dict(omitted=[dict(reason="NO_PARENT_BODY")]),
                        arguments=dict(x=dict(result="OBSERVED", count=2, samples=[dict(count=2, value=value)])))
        def project(values):
            rows = [sample(i, x) for i, x in enumerate(values)]
            items = answers.project(rows, dict(execution="coverage", parameters=["arg.x"]))
            view = compact(dict(code="LOG", kind="verifier", verification=observation(
                dict(code="OBSERVED", answers=items))))
            entry, cov, arg = view["verification"]["answers"]
            self.assertEqual(cov["unmapped_reasons"], ["NO_PARENT_BODY"])
            self.assertEqual(cov["result"], "NOT_OBSERVED")
            return arg
        self.assertIsNone(project([None, None])["scalar"])
        self.assertNotIn("scalar", project(["sensitive", "sensitive"]))
        self.assertNotIn("scalar", project([{"shape": [10]}]))
        parts = project([False, 0])["by_rank"]
        self.assertIs(parts[0]["scalar"], False)
        self.assertIs(type(parts[1]["scalar"]), int)

    def test_missing_duplicate_and_truncated_participants(self):
        v = projected([points(1, 1), points(1, 2)])
        self.assertFalse(v["scope"]["complete"])
        self.assertEqual([a["reason"] for a in v["scope"]["missing"]], ["MISSING_RANK", "AMBIGUOUS"])
        large = projected([points(i, i % 2) for i in range(18)], ranks=range(18))
        answer = large["answers"][0]
        self.assertEqual((answer["expected_count"], len(answer["by_rank"])), (18, 16))
        self.assertTrue(answer["truncated"])

    def test_grid_and_reference_do_not_imply_device_completion(self):
        values = [dict(rank=i, check="parameters", field="grid", object="kernel", reference=[4],
                       result="OBSERVED", actual=[4+i], source="direct") for i in (0, 1)]
        obs = projected(values+[dict(check="triton.launch", rank=i, result="HIT") for i in (0, 1)])
        grid, launch = obs["answers"]
        self.assertEqual(grid["reference"], [4])
        self.assertEqual([a["actual"] for a in grid["by_rank"]], [[4], [5]])
        self.assertEqual(launch["attribution"], "HOST_DISPATCH")
        self.assertEqual(launch["device_completion"], "NOT_OBSERVED")

    def test_disjoint_replays_cannot_be_combined_into_proof(self):
        windows = [projected([dict(rank=i, check="graph.replay", result="HIT", descriptor="1")]) for i in (0, 1)]
        self.assertEqual(replay_summary(windows), "INCOMPLETE")
        self.assertEqual(replay_summary([projected([points(0, 1)])]), "NOT_OBSERVED")

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local CPython events")
    def test_live_python_changes_through_v3_projection(self):
        fixture = python_fixture.PythonEvidence()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.install(python_fixture.candidate("> 1", 2))
        reports = fixture.observe(lambda: (fixture.a.run(4, True), fixture.b.run(-1, False)))
        # Two independent receivers stand in for ranks; counts come from actual Python events.
        facts = [dict(rank=i, object="Model.run", check="python.execution", result="HIT", count=1,
                      coverage=reports[key]["coverage"]) for i, key in enumerate(("a", "b"))]
        raw = dict(code="OBSERVED", answers=answers.project(facts, dict(execution="coverage"), ranks=[0, 1]))
        coverage = observation(raw)["answers"][1]
        self.assertEqual([p["hit_points"] for p in coverage["by_rank"]], [2, 0])

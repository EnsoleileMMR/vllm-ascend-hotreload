"""Synthetic receipt regressions only. No historical PR or device is run here."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from unittest import TestCase, mock

from benchmarks import rsi_coverage as coverage
from vllm_ascend_hotreload.managed.evaluator import evaluate
from vllm_ascend_hotreload.managed.planner import Plan, digest


CASE = next(c for c in coverage.read(coverage.CASES / "vllm.json") if c["id"] == "vllm-45840")
LIMITS = dict(rss_kb=0, fds=0, allocated=0, reserved=0)


def historical(*args):
    # These fixtures predate Verifier and contain full-logit digests only.
    payload = Plan.inputs(*args)
    return {**payload, "plan_id": digest(payload)}


def trial(rid="r", count=1, speed=110):
    files = [dict(path=p, base="a"*64, target="b"*64) for p in CASE["files"]]
    snapshot = digest(dict(tree="tree", files=files))
    source = dict(base_tree="tree", files=files, snapshot=snapshot, scope="complete_worktree", definitions=[{}],
                  base_commit=CASE["base"], excluded_files=0, validation="unchanged_baseline")
    spec = dict(kind="python", site="definitions." + snapshot, variant="e"*64, targets=["runner.sample"])
    state = dict(instance="i", topology={"tp": count}, features={}, revision=0)
    plan = historical(state, spec, dict(**spec, levels=["L0"]), "L4", source)
    sample = dict(output="f"*64, logits=["0"*64]*count)
    stats = dict(member_calls=[1], calls=1, definitions=1, strategy="swap_definition",
                 installed=True, sealed=True, current=True, errors=0)
    active = dict(site=spec["site"], digest=spec["variant"], stats=stats)
    workers = [dict(rank=i, ok=True, stage="clean", active=deepcopy(active), lineage=[spec["variant"]])
               for i in range(count)]
    clean = [dict(rank=i, ok=True, stage="clean", active=None, lineage=[]) for i in range(count)]
    check = dict(snapshot=snapshot, matches_baseline=True, matches_target=None, pin=None)
    restore = dict(request_id=rid, before=sample, after=deepcopy(sample), workers=clean, resource_delta=LIMITS.copy(),
                   validation=dict(**check, basis="startup"))

    def phase(value):
        return dict(output_digest="4"*64, stable_output=True, samples=[{"tokens_s": value}]*3,
                    summary={"tokens_s": dict(median=value, min=value, max=value)})

    result = dict(request_id=rid, code="TRIAL_RESTORED", baseline_restored=True)
    engine = dict(**result, epoch=0, instance="i", before=sample, after=deepcopy(sample), unwrapped=sample,
                  restoration=restore, workers=workers, validation=dict(**check, basis="unchanged_baseline"),
                  benchmark=evaluate(phase(100), phase(speed), phase(100)), resource_delta=LIMITS.copy())
    return dict(**result, session="session", revision=0, base_revision=0, trial_id=rid, plan=plan, evidence=engine)


def record(receipt, **kwargs):
    return {"task_id": "demo", "device": "npu", "devices": 1, "nodes": 1, "device_seconds": 3600,
            "receipt": receipt, **kwargs}


class Coverage(TestCase):
    def test_catalog_is_unverified_and_separate_from_runtime_rates(self):
        result = coverage.report()
        cases = coverage.read(coverage.CASES / "vllm.json") + coverage.read(coverage.CASES / "ascend.json")
        inventory = result["historical_pr"]
        self.assertGreaterEqual(inventory["total"], 30)
        for case in cases:
            self.assertRegex(case["target_snapshot"], r"^[0-9a-f]{64}$")
        self.assertEqual(inventory["total"], len(cases))
        self.assertEqual(inventory["unverified"], sorted(c["id"] for c in cases))
        self.assertEqual(inventory["verified"], [])
        self.assertTrue(all(metric["rate"] is None for metric in result["overall"]["metrics"].values()))
        self.assertIsNone(result["overall"]["conclusions_per_npu_hour"])

    def test_plan_and_early_blocker_only_credit_observed_stages(self):
        plan = trial()["plan"]
        dry = dict(plan, session="s", target="dev", seconds=.2, code="PLANNED")
        source = dict(plan["source"], blockers=[dict(code="NO_COMPLETE_WORKER_SCOPE")])
        refused = dict(session="s", request_id="r", source=source, code="COLD_START_REQUIRED")
        result = coverage.report([dry, refused], {"device": "static"})
        metrics = result["overall"]["metrics"]
        self.assertEqual(metrics["recognized"]["passed"], 2)
        self.assertEqual(metrics["discovered"]["rate"], .5)
        self.assertEqual(metrics["planned"]["rate"], .5)
        self.assertIsNone(metrics["executed"]["rate"])
        self.assertIn("NO_COMPLETE_WORKER_SCOPE", result["by"]["reason"])

    def test_compact_claim_cannot_establish_execution_or_hardware(self):
        claim = dict(code="TRIAL_RESTORED", success=True, request_id="r", session="s",
                     canary_match=True, baseline_restored=True, performance={"verdict": "IMPROVEMENT"})
        result = coverage.report([claim])
        self.assertEqual(result["by"]["tier"]["unspecified"]["tasks"], 1)
        self.assertIsNone(result["tasks"]["s/r"]["executed"])
        self.assertEqual(result["overall"]["conclusions"], 0)

    def test_duplicate_retries_and_device_cost(self):
        first = record(trial())
        replay = record(dict(first["receipt"], replayed=True, seconds=.1))
        second = record(trial("another", speed=90))
        result = coverage.report([first, replay, second])
        self.assertEqual(result["overall"]["tasks"], 1)
        self.assertEqual(result["overall"]["npu_hours"], 2)
        self.assertEqual(result["overall"]["conclusions_per_npu_hour"], .5)
        self.assertEqual(result["tasks"]["demo"]["performance"], "REGRESSION")
        self.assertEqual(result["historical_pr"]["verified"], [])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            coverage.report([first, dict(replay, task_id="other")])
        with self.assertRaisesRegex(ValueError, "device_seconds"):
            coverage.report([dict(first, device_seconds=True)])
        self.assertIsNone(coverage.report([dict(first, device_seconds=None)])["overall"]["conclusions_per_npu_hour"])

    def test_group_receipt_and_nested_validation(self):
        item = trial(count=2)
        inner = item["evidence"]
        inner.update(instance="inner", epoch=9, cores=["a"])
        item["evidence"] = dict(engine=inner, code=item["code"], request_id="r", instance="i", epoch=0,
                                baseline_restored=True)
        plan = item["plan"]
        runtime = dict(plan["runtime"], scope="engine_group", cores=["a"], engine_revision=9)
        state = dict(plan, revision=0, topology={"api": 1, "tp": 2, "dp": 1})
        item["plan"] = historical(state, plan["spec"], runtime, "L4", plan["source"])
        event = record(item, devices=2, nodes=2, model="model", graph="eager", optimization="fusion")
        result = coverage.report([event])
        self.assertTrue(result["tasks"]["demo"]["validated"])
        self.assertEqual(result["by"]["tier"]["multi_node"]["metrics"]["hit"]["rate"], 1)
        self.assertEqual(coverage.report([dict(event, nodes=1)])["tasks"]["demo"]["tier"], "multi_device")
        self.assertIn("fusion", result["by"]["optimization"])
        self.assertIn("L0", result["by"]["levels"])
        inner["workers"].pop()
        self.assertIsNone(coverage.report([event])["tasks"]["demo"]["hit"])
        inner["request_id"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            coverage.report([event])

    def test_accuracy_hit_restoration_and_speed_are_distinct(self):
        item = trial(speed=100)
        engine = item["evidence"]
        row = coverage.report([record(item)])["tasks"]["demo"]
        self.assertEqual(row["performance"], "INCONCLUSIVE")
        self.assertTrue(row["validated"])
        engine["benchmark"]["verdict"] = "IMPROVEMENT"
        engine["restoration"]["after"]["output"] = "1"*64
        row = coverage.report([record(item)])["tasks"]["demo"]
        self.assertTrue(row["accuracy"])
        self.assertFalse(row["restored"])
        self.assertIsNone(row["performance"])
        engine["workers"][0]["active"]["stats"].update(member_calls=[0], calls=0)
        row = coverage.report([record(item)])["tasks"]["demo"]
        self.assertTrue(row["executed"])
        self.assertFalse(row["hit"])
        self.assertFalse(row["validated"])

    def test_failed_gate_and_unconfirmed_recovery(self):
        item = trial()
        item["code"] = item["evidence"]["code"] = "REJECTED"
        item["evidence"]["outcome"] = "ACCURACY_FAILED"
        row = coverage.report([record(item)])["tasks"]["demo"]
        self.assertFalse(row["accuracy"])
        self.assertTrue(row["restored"])
        self.assertIsNone(row["hit"])
        item["code"] = "RECOVERY_REQUIRED"
        self.assertIsNone(coverage.report([record(item)])["tasks"]["demo"]["restored"])

    def test_explicit_rollback_must_target_the_same_publication(self):
        item = trial()
        item.pop("trial_id")
        item.pop("baseline_restored")
        item.update(code="COMMITTED", revision=1)
        engine = item["evidence"]
        engine.update(code="COMMITTED", epoch=1)
        engine.pop("baseline_restored")
        engine.pop("benchmark")
        inner = engine.pop("restoration")
        inner.update(request_id="undo", code="ROLLED_BACK", instance="i", target_request_id="r", epoch=2)
        undo = dict(request_id="undo", code="ROLLED_BACK", revision=2, restored_revision=0,
                    base_revision=1, evidence=inner, session="session")
        self.assertIsNone(coverage.report([record(item)])["tasks"]["demo"]["restored"])
        self.assertTrue(coverage.report([record(item, rollback=undo)])["tasks"]["demo"]["restored"])
        inner["target_request_id"] = "other"
        with self.assertRaisesRegex(ValueError, "unrelated rollback"):
            coverage.report([record(item, rollback=undo)])

    def test_frontend_group_receipt_and_npu_cost_do_not_mix_with_cpu(self):
        item = trial()
        spec = dict(kind="python", site="api.input", variant="observe")
        state = dict(instance="i", topology={"tp": 1, "api": 2}, features={}, revision=0)
        runtime = dict(**spec, scope="frontend_group", levels=["L0"])
        item["plan"] = historical(state, spec, runtime, "L4")
        samples = [dict(code="OK", output="result", calls=1) for _ in range(2)]
        item["evidence"] = dict(instance="i", epoch=0, request_id="r", code="TRIAL_RESTORED", baseline_restored=True,
                                before=samples, after=samples, restoration=samples)
        result = coverage.report([record(item, device="cpu")])
        self.assertTrue(result["tasks"]["demo"]["validated"])
        self.assertEqual(result["overall"]["npu_hours"], 0)

    def test_scheduler_requires_an_observed_boundary_change_on_every_core(self):
        item = trial()
        spec = dict(kind="scheduler", limits={"max_num_active_reqs": 4})
        state = dict(instance="i", topology={"tp": 2}, features={}, revision=0)
        runtime = dict(kind="scheduler", site="scheduler.limits", levels=["L4"])
        item["plan"] = historical(state, spec, runtime, "L4")
        metrics = dict(steps=5, observation_errors=0, limit_violations=0)
        sample = dict(output="a"*64, logits=[])
        before = dict(sample, per_core_metrics=[dict(metrics, peak_active_reqs=8)])
        after = dict(sample, per_core_metrics=[dict(metrics, peak_active_reqs=4)])
        item["evidence"] = dict(instance="i", epoch=0, request_id="r", code="TRIAL_RESTORED", baseline_restored=True,
                                before=before, after=after, scheduler=spec["limits"], policy="unchanged",
                                matches_reference=True, restoration=dict(request_id="r", after=before))
        self.assertTrue(coverage.report([record(item, devices=2)])["tasks"]["demo"]["validated"])
        after["per_core_metrics"][0]["peak_active_reqs"] = 8
        self.assertIsNone(coverage.report([record(item, devices=2)])["tasks"]["demo"]["hit"])

    def test_full_pr_requires_physical_evidence_and_complete_provenance(self):
        item = trial()
        full = record(item, scope="full_pr", case_id=CASE["id"], base=CASE["base"], target=CASE["target"],
                      target_snapshot=item["plan"]["source"]["snapshot"])
        with self.assertRaisesRegex(ValueError, "provenance"):
            coverage.report([full])
        # The synthetic fixture may only match a separately pinned test inventory.
        synthetic = dict(CASE, target_snapshot=full["target_snapshot"])
        reader = mock.patch.object(coverage, "read", side_effect=lambda p: [synthetic] if p.stem == "vllm" else [])
        reader.start()
        self.addCleanup(reader.stop)
        with mock.patch.dict(synthetic, target_snapshot=None), self.assertRaisesRegex(ValueError, "provenance"):
            coverage.report([full])
        self.assertEqual(coverage.report([full])["historical_pr"]["verified"], [CASE["id"]])
        for change in (dict(scope="minimal"), dict(device="cpu"), dict(full_restart=True)):
            self.assertEqual(coverage.report([dict(full, **change)])["historical_pr"]["verified"], [])
        for key in ("target", "target_snapshot"):
            with self.assertRaisesRegex(ValueError, "provenance"):
                coverage.report([dict(full, **{key: "other"})])
        item["plan"]["modify"] = ["worker:42"]
        with self.assertRaisesRegex(ValueError, "invalid plan"):
            coverage.report([full])

    def test_pinned_historical_snapshot_cannot_be_replaced_by_matching_filenames(self):
        case = next(c for c in coverage.read(coverage.CASES / "ascend.json") if c["id"] == "ascend-26361")
        item = trial()
        prior = item["plan"]
        source = dict(prior["source"], base_commit=case["base"])
        source["files"] = [dict(path=p, base="a"*64, target="b"*64) for p in case["files"]]
        source["snapshot"] = digest(dict(tree=source["base_tree"], files=source["files"]))
        item["plan"] = historical({**prior, "revision": 0}, prior["spec"], prior["runtime"], "L4", source)
        for row in (item["evidence"], item["evidence"]["restoration"]):
            row["validation"]["snapshot"] = source["snapshot"]
        row = record(item, case_id=case["id"], scope="full_pr", base=case["base"], target=case["target"],
                     target_snapshot=source["snapshot"])
        with self.assertRaisesRegex(ValueError, "full PR provenance mismatch"):
            coverage.report([row])

    def test_compatible_patch_verifies_file_pairs_and_stays_separate_from_original_parent(self):
        case = next(c for c in coverage.read(coverage.CASES / "vllm.json") if c["id"] == "vllm-61640")
        compatible = case["compatible"]
        item = trial()
        row = record(item, case_id=case["id"], scope="compatible_patch", patch_sha256=compatible["patch_sha256"],
                     compatible_base=compatible["label"])
        with self.assertRaisesRegex(ValueError, "compatible patch provenance"):
            coverage.report([row])
        plan = item["plan"]
        source = plan["source"]
        source["files"] = compatible["files"]
        snapshot = digest(dict(tree=source["base_tree"], files=source["files"]))
        source["snapshot"] = snapshot
        site = plan["runtime"]["site"] = plan["spec"]["site"] = "definitions." + snapshot
        # Regenerate all versioned inputs when constructing an independent snapshot.
        item["plan"] = historical({**plan, "revision": 0}, plan["spec"], plan["runtime"], "L4", source)
        engine = item["evidence"]
        engine["workers"][0]["active"]["site"] = site
        engine["validation"]["snapshot"] = engine["restoration"]["validation"]["snapshot"] = snapshot
        report = coverage.report([row])["historical_pr"]
        self.assertEqual(report["compatible_patches"], [case["id"]])
        self.assertEqual(report["verified"], [])
        self.assertEqual(coverage.report([dict(row, device="cpu")])["historical_pr"]["compatible_patches"], [])
        with self.assertRaisesRegex(ValueError, "compatible patch provenance"):
            coverage.report([dict(row, patch_sha256="wrong")])

    def test_repeated_resource_evidence_is_explicit_and_deduplicated(self):
        rows = [record(trial(str(i)), stability_limits=LIMITS) for i in range(10)]
        one = coverage.report([rows[0]]*10)["tasks"]["demo"]["stability"]
        self.assertEqual(one["rounds"], 1)
        self.assertIsNone(one["within_limits"])
        self.assertTrue(coverage.report(rows)["tasks"]["demo"]["stability"]["within_limits"])
        rows[3]["receipt"]["evidence"]["restoration"]["resource_delta"]["fds"] = 1
        self.assertFalse(coverage.report(rows)["tasks"]["demo"]["stability"]["within_limits"])
        rows[3]["receipt"]["evidence"]["restoration"].pop("resource_delta")
        self.assertIsNone(coverage.report(rows)["tasks"]["demo"]["stability"]["within_limits"])

    def test_json_jsonl_cli_and_strict_decode(self):
        line = json.dumps(record(trial()))
        real_read = Path.read_text

        def inputs(path, **kw):
            if path.name in ("one.json", "two.jsonl"):
                return line if path.name == "one.json" else line + "\n" + line
            return real_read(path, **kw)

        out = StringIO()
        with mock.patch.object(Path, "read_text", inputs), redirect_stdout(out):
            coverage.main(["one.json", "two.jsonl"])
        self.assertEqual(json.loads(out.getvalue())["overall"]["tasks"], 1)
        with mock.patch.object(Path, "read_text", return_value='{"task_id":"x","task_id":"y"}'):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                coverage.read(Path("bad.json"))

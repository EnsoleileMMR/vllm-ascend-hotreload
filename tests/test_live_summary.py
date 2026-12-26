"""Exercise the real live_cycle writer and offline reader without a server or accelerator."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import live_cycle, live_summary as summary, teacher_check
from tests.test_teacher_check import URL, _fixed, _reference, _transport
from vllm_ascend_hotreload.live.plan import classify


GRAPH = {"kind": "triton", "site": "model.attention", "variant": "tile128"}
OUTSIDE = {"kind": "python", "site": "runner.sample", "variant": "observe"}
CORE = {"kind": "python", "site": "engine.scheduler.schedule", "variant": "observe"}
HOST = {"kind": "python", "site": "api.input_processor.process_inputs", "variant": "observe"}
SCHED = {"kind": "scheduler", "limits": {"max_num_active_reqs": 2, "max_num_scheduled_tokens": 128}}
KV = {"kind": "scheduler", "limits": {"kv_allocatable_blocks": 64}}
CAPACITY = {"max_num_active_reqs": 4, "max_num_scheduled_tokens": 512}


def _metrics(limits, threshold_trial=False):
    metrics = dict(steps=8, total_scheduled_tokens=781, observation_errors=0, limit_violations=0,
                   peak_active_reqs=limits["max_num_active_reqs"],
                   peak_scheduled_tokens=limits["max_num_scheduled_tokens"])
    if summary.PREFILL in limits:
        cap = limits[summary.PREFILL]
        metrics.update(prefill_limit_violations=0, prefill_limit_hits=int(bool(cap)),
                       peak_contended_prefill_tokens=cap or 512)
    if threshold_trial:
        metrics.update(total_scheduled_tokens=1034, peak_active_reqs=2)
    return metrics


def _quota(limit, served=False):
    # 96 physical blocks in the pool, including ID 0 reserved as null.
    held = 95 - limit
    extra = int(served and held > 0)
    return dict(supported=True, quarantined=False, physical_blocks=96, null_blocks=1,
                held_blocks=held, kv_allocatable_blocks=limit, minimum=32,
                free_blocks=limit, request_used_blocks=0, observing=held > 0,
                groups=[dict(index=0, block_size=128, manager="private-layout")],
                metrics=dict(allocations=3 + extra, issued_blocks=7 + extra * 3, peak_in_use=5,
                             min_free=limit - 5, max_block_id=85 + extra, violations=0, observation_errors=0))


def _pool_probe(limit):
    capacity = dict(kv_allocatable_blocks=limit, overflow_rejected=True, issued_blocks=limit,
                    free_before=limit, free_after=limit, held_blocks=95 - limit, max_block_id=95, disjoint=True)
    return dict(output="f" * 64, logits=["d" * 64, "4" * 64], replay=[{"1": 3, "2": 2}] * 2,
                capacity=capacity, quota=_quota(limit))


class Engine:
    epoch = code = schedule = captures = generation = 0
    target = active = quota = None

    def __init__(self, prefill=None):
        self.startup = CAPACITY.copy()
        if prefill is not None:
            self.startup[summary.PREFILL] = prefill

    def status(self, served):
        spec = self.active or {}
        scheduler = spec.get("kind") == "scheduler"
        quota = summary.QUOTA in spec.get("limits", {})
        graph = spec.get("site", "").startswith("model.")
        limits = self.startup if quota else {**self.startup, **spec.get("limits", {})}
        sched = dict(ok=True, code="OK", epoch=self.schedule, depth=int(scheduler and not quota), capacity=CAPACITY,
                     metrics=_metrics(limits), **limits)
        if served:
            sched["metrics"].update(steps=11, total_scheduled_tokens=1070)
        sched.update(schedule_generation=self.generation, schedule_patch=None)
        if spec == CORE:
            count = 2 + int(served)
            sched["schedule_patch"] = dict(site=CORE["site"], variant="observe", digest="8"*64,
                stats=dict(installed=True, current=True, original_calls=count, calls=count,
                           errors=0, blocked_calls=0, fallbacks=0, bypassed=0))
        host = None
        if spec == HOST:
            host = dict(site=HOST["site"], variant=HOST["variant"], digest="7" * 64,
                        stats=dict(installed=True, current=True, calls=1 + int(served)))
        workers = []
        for rank in range(2):
            mem = dict(rss_kb=1024 + rank * 64 + 3 * (self.epoch // 2), fds=8,
                       allocated=1024, reserved=2048, peak=1500)
            resources = dict(pid=942817 + rank, device=rank, group=10480 + rank, world=2,
                             weights=dict(count=5, hash="e" * 64), kv=dict(count=3, hash="c" * 64))
            active = None
            if spec and not scheduler and not host and spec != CORE:
                stats = dict(installed=True, current=True, errors=0, calls=3 + int(served and not graph),
                             capture_calls=2 if graph else 0)
                active = dict(site=spec["site"], variant=spec["variant"], digest="f" * 64, stats=stats)
            probes = {"1": 2 + int(served), "2": 2}
            workers.append(dict(rank=rank, ok=True, epoch=self.code, stage="clean", resources=resources,
                                memory=mem, active=active, capture_hits=2 if graph else 0,
                                graph=dict(ready=True, shapes=[1, 2], rebuilds=self.captures, replays=probes)))
        return dict(code="READY", instance="private-engine", epoch=self.epoch, code_epoch=self.code,
                    rollback_target=self.target, scheduler=sched, workers=workers, host=host,
                    quota=_quota(self.quota, served) if self.quota else None)

    def call(self, action, body=None):
        if action == "status":
            return 200, self.status(True)
        undo = action == "rollback"
        spec = self.active if undo else {k: body[k] for k in body
                                         if k not in ("request_id", "instance", "expected_epoch")}
        sched = spec["kind"] == "scheduler"
        quota = summary.QUOTA in spec.get("limits", {})
        graph = spec.get("site", "").startswith("model.")
        site = "scheduler.kv_quota" if quota else spec.get("site", "scheduler.limits")
        plan = classify(spec["kind"], site, spec.get("variant", "limits"),
                        in_model=graph, graphs=True).to_dict()
        self.epoch += 1
        self.code += int(not sched and spec not in (HOST, CORE))
        self.generation += int(spec == CORE)
        self.schedule += int(sched and not quota)
        if quota:
            previous = self.quota or 95
            self.quota = 95 if undo else spec["limits"][summary.QUOTA]
        self.captures += int(graph)
        self.active, self.target = (None, None) if undo else (spec, body["request_id"])
        state = self.status(False)
        cost = 0.01 * self.epoch
        phases = ("drain", "baseline", "prepare", "install", "rebuild", "verify", "commit")
        receipt = dict(body, code="ROLLED_BACK" if undo else "COMMITTED", plan=plan,
                       epoch=self.epoch, elapsed_s=cost, timings=dict.fromkeys(phases, 0.001))
        if quota:
            receipt.update(workers=state["workers"], quota=state["quota"], timings=dict(drain=0.001),
                           before=_pool_probe(previous), after=_pool_probe(self.quota))
        elif sched:
            receipt["scheduler"] = dict(state["scheduler"], code=receipt["code"], drained=True)
            receipt["timings"] = dict(drain=0.001)
            limits = {**self.startup, **spec["limits"]}
            states = (limits, self.startup) if undo else (self.startup, limits)
            for name, values in zip(("before", "after"), states):
                receipt[name] = dict(output="b" * 64, logits=[],
                                     metrics=_metrics(values, summary.PREFILL in spec["limits"]))
        else:
            receipt["workers"] = state["workers"]
            if spec == CORE:
                receipt["scheduler"] = dict(state["scheduler"], drained=True)
            if spec == HOST:
                receipt["host"] = state["host"]
                receipt["timings"] = dict(drain=0.001, baseline=0.001, verify=0.001)
            probe = dict(output="b" * 64, logits=["a" * 64, "9" * 64], replay=[{"1": 2, "2": 2}] * 2)
            receipt.update(before=probe, after=probe)
        return 200, receipt


class Summary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "private-run"
        self.log = self.root / "cycles.jsonl"

    def generate(self, rounds=3, specs=(GRAPH, OUTSIDE, SCHED), teacher=True, prefill=None):
        args = SimpleNamespace(url=URL, rounds=rounds, teacher=teacher, output=self.root)
        score = teacher_check.run
        with (patch.object(live_cycle, "_Client", return_value=Engine(prefill)),
              patch.object(live_cycle.Suite, "load", return_value=_reference()),
              patch.object(teacher_check, "run", lambda *a, **kw: score(*a, **kw, transport=_transport(_fixed))),
              patch.object(live_cycle.os, "fsync"), patch.object(live_cycle, "time") as clock,
              redirect_stdout(StringIO())):
            clock.monotonic.side_effect = range(1000)
            live_cycle.Suite(args).run(list(specs))
        self.events = [json.loads(line) for line in self.log.read_text().splitlines()]

    def write(self, events):
        self.log.write_text("".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")

    def test_mixed_cycle_summary_coverage_trends_and_privacy(self):
        self.generate(6)
        result = summary.summarize(self.root, rounds=6, warmup=1, require_teacher=True, require_serving=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["proof"], dict(
            full_logits_cycles=4, scheduler_probes=2, graph_cycles=2, stream_capture_cycles=2, per_bucket_recording_cycles=0,
            serving_snapshots=6, teacher_comparisons=3, raw_hot_cycles=3, raw_restored_cycles=3,
            accuracy_cycles=6, teacher_tokens=9, host_cycles=0, schedule_patch_cycles=0,
            kv_quota_cycles=0, kv_capacity_probes=0, kv_serving_blocks=0))
        self.assertEqual(result["ranks"][1]["graph_rebuilds"], 4)
        self.assertEqual(result["ranks"][1]["rss_kb"]["growth"], 15)
        self.assertEqual(result["ranks"][0]["rss_kb"]["slope"], 3)
        a, b, c = result["candidates"]
        self.assertEqual(a["apply_s"]["n"], 1)
        self.assertAlmostEqual(b["apply_s"]["p50"], 0.06)
        self.assertAlmostEqual(c["rollback_s"]["p50"], 0.09)
        self.assertIsNone(b["rollback_s"]["p95"])
        for fragment in ("private-", "demo", "942817", '"pid"', '"instance"', '"tokens"', "a" * 64, "f" * 64):
            self.assertNotIn(fragment, json.dumps(result))

    def test_p95_and_thresholds(self):
        self.generate(20, (OUTSIDE,), False)
        report = summary.summarize(self.root, max_rss_growth_kb=60, max_rss_slope_kb=3, max_fd_growth=0,
                                   max_reserved_growth_bytes=0, max_allocated_growth_bytes=0, max_rollback_s=0.4)
        self.assertTrue(report["ok"], report)
        self.assertAlmostEqual(report["candidates"][0]["apply_s"]["p95"], 0.37)
        fail = summary.summarize(self.root, max_rss_growth_kb=59, max_rss_slope_kb=2.9, max_apply_s=0.38)
        self.assertFalse(fail["ok"])
        self.assertEqual(len(fail["violations"]), 5)
        self.assertFalse(summary.summarize(self.root, warmup=20)["ok"])
        self.assertFalse(summary.summarize(self.root, rounds=21)["ok"])

    def test_memory_budgets_each_rank_and_warmup_boundary(self):
        self.generate(2, (OUTSIDE,), False)
        for cycle in self.events[2::3]:
            snapshot = cycle["restored_status"]["workers"][1]["memory"]
            snapshot.update(fds=9, allocated=1248, reserved=4096)
            cycle["memory"][1].update(snapshot)
        self.write(self.events)
        budgets = dict(max_fd_growth=0, max_allocated_growth_bytes=100, max_reserved_growth_bytes=1024)
        fail = summary.summarize(self.root, **budgets)
        self.assertEqual(fail["violations"], [{"threshold": key, "index": 1} for key in budgets])
        report = summary.summarize(self.root, warmup=1, **budgets)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["ranks"][1]["reserved"]["growth"], 0)

    def test_cli_publishes_aggregates_only(self):
        self.generate(1, (OUTSIDE,), False)
        report = self.root / "public.json"
        with redirect_stdout(StringIO()) as out:
            status = summary.main([str(self.root), "--rounds", "1", "--require-serving", "--output", str(report)])
        self.assertEqual(status, 0)
        self.assertEqual(report.read_text(), out.getvalue())
        self.assertTrue(json.loads(out.getvalue())["ok"])
        self.assertNotIn("private", out.getvalue())
        self.assertNotIn("token_id", out.getvalue())

    def test_synthetic_launch_is_not_live_branch_execution(self):
        self.generate(1, (GRAPH,), False)
        for reply in (self.events[0]["receipt"], self.events[2]["serving"]):
            for w in reply["workers"]:
                w["active"]["stats"].update(launches={"small": 3}, probe_launches={"small": 1, "big": 1},
                                              recorded_launches={"small": 2}, intact=True, bindings=["example"])
        self.write(self.events)
        coverage = summary.summarize(self.root)["candidates"][0]["kernels_by_rank"]
        self.assertEqual(coverage["0"]["big"]["observed"], 0)
        self.assertEqual(coverage["1"]["small"]["recorded"], 1)
        self.assertFalse(summary.summarize(self.root, require_branches=True)["ok"])
        for w in self.events[2]["serving"]["workers"]:
            w["active"]["stats"]["launches"]["big"] = 1
            w["active"]["stats"]["calls"] += 1
        self.write(self.events)
        self.assertTrue(summary.summarize(self.root, require_branches=True)["ok"])
        w["active"]["stats"]["recorded_launches"]["small"] = 1
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_engine_schedule_proof_requires_single_original_call_and_unrelated_state(self):
        self.generate(3, (CORE, OUTSIDE, GRAPH), False)
        report = summary.summarize(self.root)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["proof"]["schedule_patch_cycles"], 1)
        self.assertFalse(summary.summarize(self.root, require_recordings=True)["ok"])
        state = self.events[2]["serving"]["scheduler"]
        state["schedule_patch"]["stats"]["original_calls"] += 1
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])
        state["schedule_patch"]["stats"]["original_calls"] -= 1
        state["schedule_generation"] += 1
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_host_execution_does_not_advance_worker_epoch(self):
        self.generate(3, (HOST, OUTSIDE, GRAPH), False)
        report = summary.summarize(self.root)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["proof"]["host_cycles"], 1)
        self.assertEqual(report["candidates"][0]["levels"], ["L0"])
        self.events[2]["serving"]["host"]["stats"]["calls"] = 1
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])
        self.events[2]["serving"]["host"]["stats"]["calls"] = 2
        self.events[1]["receipt"]["host"] = self.events[0]["receipt"]["host"]
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_legacy_never_claims_missing_supplementary_checks(self):
        self.generate(1, (GRAPH,), False)
        (self.root / "run.json").unlink()
        for key in ("serving", "restored_status"):
            self.events[-1].pop(key)
        for worker in self.events[0]["receipt"]["workers"]:
            worker["active"]["stats"].pop("capture_calls")
        self.write(self.events)
        report = summary.summarize(self.root)
        self.assertTrue(report["ok"], report)
        for field in ("teacher_comparisons", "serving_snapshots", "stream_capture_cycles"):
            self.assertEqual(report["proof"][field], 0)
        self.assertFalse(summary.summarize(self.root, require_teacher=True)["ok"])
        self.assertFalse(summary.summarize(self.root, require_serving=True)["ok"])

    def test_reject_between_trial_drift_and_wrong_per_candidate_levels(self):
        native = dict(kind="native", site="model.layers.12.forward", variant="copy")
        module = dict(kind="python", site="model.layers.12.forward", variant="clone")
        self.generate(2, (native, module), False)
        result = summary.summarize(self.root)
        self.assertTrue(result["ok"], result)
        self.assertEqual([r["levels"] for r in result["candidates"]], [["L3", "L2"], ["L2"]])
        for row in self.events[3:5]:
            for phase in ("before", "after"):
                row["receipt"][phase]["logits"][0] = "0" * 64
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_l4_different_target_requires_a_reported_pin_and_exact_restoration(self):
        self.generate(1, (SCHED,), False)
        apply, undo = (r["receipt"] for r in self.events[:2])
        apply["after"]["output"] = undo["before"]["output"] = "5" * 64
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])
        apply.update(policy="approved-cold-target", reference_pin="a" * 64)
        self.write(self.events)
        result = summary.summarize(self.root)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["proof"]["reported_cold_pins"], 1)
        self.assertEqual(result["proof"]["full_logits_cycles"], 0)
        undo["after"]["output"] = "9" * 64
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_l4_prefill_and_restored_limit(self):
        spec = dict(kind="scheduler", limits={summary.PREFILL: 128})
        self.generate(2, (spec, SCHED), False, prefill=0)
        result = summary.summarize(self.root)
        self.assertTrue(result["ok"], result)
        for key, value in (("prefill_limit_hits", 0), ("prefill_limit_violations", 1),
                           ("peak_contended_prefill_tokens", 127)):
            rows = deepcopy(self.events)
            rows[0]["receipt"]["after"]["metrics"][key] = value
            self.write(rows)
            self.assertFalse(summary.summarize(self.root)["ok"])
        self.events[2]["restored_status"]["scheduler"][summary.PREFILL] = 128
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_l4_disable_prefill_and_restore(self):
        spec = dict(kind="scheduler", limits={summary.PREFILL: 0})
        self.generate(1, (spec,), False, prefill=64)
        result = summary.summarize(self.root)
        self.assertTrue(result["ok"], result)
        self.events[0]["receipt"]["after"]["metrics"]["peak_contended_prefill_tokens"] = 64
        self.write(self.events)
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_kv_quota_independent_of_worker_and_scheduler_epochs(self):
        other = dict(kind="scheduler", limits={summary.QUOTA: 32})
        self.generate(8, (GRAPH, KV, SCHED, other), prefill=0)
        report = summary.summarize(self.root, require_serving=True, require_teacher=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["proof"]["kv_quota_cycles"], 4)
        self.assertEqual(report["proof"]["kv_capacity_probes"], 16)
        self.assertEqual(report["proof"]["kv_serving_blocks"], 12)
        self.assertEqual(report["proof"]["scheduler_probes"], 2)
        self.assertEqual(report["proof"]["full_logits_cycles"], 6)
        self.assertEqual(report["ranks"][0]["graph_rebuilds"], 4)
        self.assertEqual(report["candidates"][1]["levels"], ["L4"])
        self.assertEqual(report["candidates"][1]["apply_s"]["n"], 2)
        self.assertNotIn("private-layout", json.dumps(report))

    def test_kv_quota_refuses_capacity_execution_epoch_or_restoration_drift(self):
        self.generate(1, (KV,), False)
        result = summary.summarize(self.root)
        self.assertTrue(result["ok"], result)
        self.assert_corruptions_fail((
            ("0.receipt.plan.site", "scheduler.limits"), ("0.receipt.plan.recapture", True),
            ("0.receipt.before.quota.physical_blocks", 97), ("0.receipt.before.quota.null_blocks", 2),
            ("0.receipt.before.quota.held_blocks", 1), ("0.receipt.after.quota.minimum", 65),
            ("0.receipt.after.capacity.disjoint", False), ("0.receipt.after.capacity.max_block_id", 96),
            ("0.receipt.before.capacity.overflow_rejected", False), ("0.receipt.after.capacity.issued_blocks", 65),
            ("0.receipt.after.capacity.free_after", 63), ("0.receipt.quota.held_blocks", 0),
            ("0.receipt.workers.0.active", {}), ("0.receipt.workers.1.epoch", 1),
            ("1.receipt.before.quota.metrics.violations", 1), ("1.receipt.after.quota.observing", True),
            ("1.receipt.after.logits.1", "3" * 64), ("1.receipt.before.replay.1.2", 0),
            ("2.serving.quota.free_blocks", 63), ("2.serving.quota.observing", False),
            ("2.serving.quota.request_used_blocks", 1), ("2.serving.quota.quarantined", True),
            ("2.serving.quota.metrics.issued_blocks", 7), ("2.serving.quota.metrics.observation_errors", 1),
            ("2.serving.quota.metrics.peak_in_use", 65), ("2.serving.scheduler.epoch", 1),
            ("2.serving.scheduler.max_num_active_reqs", 2), ("2.serving.code_epoch", 1),
            ("2.restored_status.quota", None), ("2.restored_status.quota.groups.0.block_size", 64),
            ("2.restored_status.quota", _quota(64)),
        ))

    def test_kv_existing_pool_layout_cannot_change(self):
        self.generate(1, (KV,), False)
        file = self.root / "initial.json"
        start = json.loads(file.read_bytes())
        start["quota"] = _quota(95)
        file.write_text(json.dumps(start))
        self.assertTrue(summary.summarize(self.root)["ok"])
        start["quota"]["minimum"] -= 1
        file.write_text(json.dumps(start))
        self.assertFalse(summary.summarize(self.root)["ok"])

    def test_detect_partial_and_corrupt_history_even_during_warmup(self):
        self.generate()
        for rows in (self.events[:6], self.events[:-1], self.events[1:], self.events[::-1],
                     self.events[:3] + self.events, self.events + self.events[-1:]):
            self.write(rows)
            self.assertFalse(summary.summarize(self.root)["ok"])
        checks = (
            ("0.status", 409), ("0.receipt.expected_epoch", 1), ("0.receipt.workers.0.rank", False),
            ("0.receipt.workers.1.resources.pid", 0), ("0.receipt.workers.1.active.digest", "0" * 64),
            ("0.receipt.workers.0.capture_hits", 0), ("0.receipt.after.logits.1", "5" * 64),
            ("0.receipt.after.replay.0.2", 0), ("1.receipt.target_request_id", "stale"),
            ("1.receipt.plan.recapture", False), ("1.receipt.workers.0.active", {}),
            ("2.spec.variant", "other"), ("2.hot.ok", False), ("2.recovery.logprob_mismatches", 1),
            ("2.memory.1.rss_kb", -1), ("2.samples.failed_requests", 1), ("2.epoch", 1),
            ("2.serving.workers.0.graph.replays.1", 2), ("2.restored_status.workers.1.epoch", 1),
            ("5.serving.workers.0.active.stats.calls", 3), ("5.serving.scheduler.epoch", 10),
            ("6.receipt.after.output", "1" * 64), ("6.receipt.after.metrics.peak_active_reqs", 1),
            ("8.serving.scheduler.metrics.steps", 8), ("8.serving.scheduler.metrics.total_scheduled_tokens", 781),
            ("8.serving.scheduler.metrics.limit_violations", 1), ("8.restored_status.scheduler.depth", 1),
        )
        self.assert_corruptions_fail(checks, warmup=2)

    def assert_corruptions_fail(self, checks, warmup=0):
        for path, value in checks:
            with self.subTest(path=path):
                rows = deepcopy(self.events)
                target = rows
                *parents, field = path.split(".")
                for key in parents:
                    target = target[int(key) if isinstance(target, list) else key]
                target[int(field) if isinstance(target, list) else field] = value
                self.write(rows)
                self.assertFalse(summary.summarize(self.root, warmup=warmup)["ok"])

    def test_missing_sidecars_and_silent_score_drift(self):
        self.generate()
        for name in ("initial", "a", "repeat", "specs", "forced_a", "forced_b-1", "hot-1", "restored-0", "final"):
            with self.subTest(name=name):
                file = self.root / (name + ".json")
                data = file.read_bytes()
                file.unlink()
                self.assertFalse(summary.summarize(self.root)["ok"])
                file.write_bytes(data)
        for name in ("repeat", "hot-0", "restored-1", "forced_b-2"):
            file = self.root / (name + ".json")
            data = file.read_bytes()
            report = json.loads(data)
            row = report["records"][0]
            if "choices" in row:
                row["choices"][0]["top_logprobs"][0]["66"] = -1.501
            else:
                row["logprob"] -= 0.001
            file.write_text(json.dumps(report))
            self.assertFalse(summary.summarize(self.root)["ok"])
            file.write_bytes(data)

    def test_cli_failure_is_safe_to_publish(self):
        self.generate()
        for line in ('{"x":1,"x":2}', '{"private": NaN}', '{"error":"private-http-error"}'):
            self.log.write_text(line + "\n" + self.log.read_text(), encoding="utf-8")
            with redirect_stdout(StringIO()) as out:
                status = summary.main([str(self.root)])
            self.assertEqual(status, 1)
            self.assertFalse(json.loads(out.getvalue())["ok"])
            self.assertNotIn("private", out.getvalue())

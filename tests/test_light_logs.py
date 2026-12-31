"""Three receipt-backed logs with two real Python participants and CPU graph doubles."""
import asyncio
from copy import deepcopy
import json
from unittest.mock import patch
import unittest

from . import test_atomic_v3 as fixture
from vllm_ascend_hotreload.tools import Verifier, Rollback, OptimizationLog
from vllm_ascend_hotreload.tools import logs, log_cli
from vllm_ascend_hotreload.verifier.v3.log import observation


class LogTests(unittest.IsolatedAsyncioTestCase):
    create = fixture.Atomic.create
    source = fixture.Atomic.source
    body = fixture.Atomic.body
    scheduler_case = fixture.Atomic.scheduler_case
    close_slot = fixture.Atomic.close_slot
    call = fixture.Atomic.call
    plan = fixture.Atomic.plan
    stage = fixture.Atomic.stage
    publish = fixture.Atomic.publish

    def deploy(self, name, **kwargs):
        return fixture.Atomic.deploy(self, "s-logs", **kwargs)

    def setUp(self):
        fixture.Atomic.setUp(self)
        fixture.Atomic.serve(self)
        self.enterContext(patch.object(logs, "directory", return_value=self.root))
        self.ver = Verifier("dev", protocol=3)
        self.rb = Rollback("dev", protocol=3)
        self.opt = OptimizationLog("dev", session="s-logs")
        self.case = dict(name="decode", tool="bench", input_tokens=128, output_tokens=32, concurrency=4,
                         requests=50, warmup=5, seed=17, model="m", mode="eager", tp=2)

    async def observed(self):
        await self.stage()
        r = await self.call("collect", "OBSERVED", tx_id=self.tx,
                            checks=["python.execution", "timing", "output.tokens"], inputs=self.inputs)
        pub = await self.call("commit", "COMMITTED", tx_id=self.tx)
        return r, pub

    async def test_commit_log_and_observation_are_read_only(self):
        r, pub = await self.observed()
        self.control._atomic.observations.reports.clear()
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("Worker call")), \
             patch.object(self.svc.atomic.records, "save", side_effect=AssertionError("receipt write")):
            log = await self.ver.log(pub["request_id"], verify_id=r["request_id"])
            self.assertEqual(log["code"], "LOG", log)
            self.assertEqual(log["operation"]["state"], "RELEASED", log)
            self.assertEqual(log["link"], "CANDIDATE")
            self.assertEqual(log["verification"]["evidence_id"], r["evidence_id"])
            self.assertTrue(log["verification"]["wave"]["wave_ns"])
            self.assertEqual(log["operation"]["code"], "COMMITTED")
            self.assertTrue(any(a["check"] == "python.execution" and a["result"] == "HIT"
                                for a in log["verification"]["answers"]))
            self.assertNotIn("prompts", json.dumps(log))
            self.assertEqual((await self.ver.log())["request_id"], r["request_id"])
            self.assertTrue(self.gate.open)

    async def test_unobserved_then_rollback(self):
        pub = await self.publish()
        item = await self.ver.log(pub["request_id"])
        self.assertEqual(item["operation"]["verification"]["state"], "UNVERIFIED")
        rb = await self.call("rollback.execute", "ROLLED_BACK")
        out = await self.rb.log(rb["request_id"])
        self.assertEqual(out["rollback"]["restoration"], "CONFIRMED", out)
        self.assertEqual(out["operation"]["code"], "ROLLED_BACK")
        self.assertEqual(out["rollback"]["graph_replay"], "NOT_OBSERVED")
        self.assertEqual(out["operation"]["rollback"]["depth"], 0)
        self.assertEqual(len(out["rollback"]["ranks"]), 2)
        self.assertFalse((self.svc.folder / "optimization.jsonl").exists())
        self.assertEqual((await self.rb.log(pub["request_id"]))["code"], "WRONG_OPERATION")

    async def test_last_links_only_the_same_recovery_including_compact_collects(self):
        base = await self.ver.baseline(inputs=self.inputs)
        await self.publish()
        undo = await self.call("rollback.execute", "ROLLED_BACK")
        rid = undo["request_id"]
        self.assertEqual((await self.rb.log())["rollback"]["recheck"], "NOT_LINKED")
        options = dict(inputs=self.inputs, baseline_id=base["baseline_id"], output="tokens", reuse=True)
        first = await self.ver.collect(**options)
        second = await self.ver.collect(detail=True, **options)
        ids = [first["request_id"], second["request_id"]]
        self.assertNotIn("facts", first)
        self.assertIn("facts", second)
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("unexpected RPC")):
            log = await self.rb.log(compact=True)
            self.assertEqual(log.get("association"), "RESTORED_PARENT", log)
            self.assertEqual({v["request_id"] for v in log["verifications"]}, set(ids))
            self.assertEqual(log["rollback"]["recheck"], "LINKED")
            self.assertEqual(log["rollback"]["graph_replay"], "NOT_OBSERVED")
            argv = ["rollback", "--target", "dev", "--request-id", rid, "--detail",
                    "--verify-id", ids[0], "--verify-id", ids[1]]
            full = await log_cli.execute(argv)
            self.assertEqual(full["operation"]["evidence"]["transaction"], undo["transaction"])
            self.assertEqual([v["evidence"]["events_retained"] for v in full["verifications"]], [False, True])
            self.assertNotIn('"actual"', json.dumps(full["verification"]["evidence"]))
            with patch.object(logs, "_last", side_effect=AssertionError("ID scan")):
                self.assertEqual((await self.rb.log(rid))["rollback"]["recheck"], "NOT_LINKED")
        original = logs._load
        for field in ("reference", "facts"):
            def changed(folder, key, **kwargs):
                row = original(folder, key, **kwargs)
                if key == ids[1]:
                    if field == "facts":
                        row["facts"][1]["epoch"] += 1
                    else:
                        row["reference"]["receipt_id"] = "wrong"
                return row
            with patch.object(logs, "_load", changed):
                self.assertEqual((await self.rb.log(rid, verify_id=ids))["code"], "EVIDENCE_MISMATCH")

    async def test_expired_is_distinct_from_install(self):
        self.control.journal.path = self.svc.folder / "events.jsonl"
        # Keep the live journal mock separate from the real disk terminal adapter.
        self.enterContext(patch.object(self.control.journal, "record"))
        a = await self.stage(lease_ms=300)
        for _ in range(100):
            result = await self.rb.log(a["request_id"])
            if result["code"] != "NO_TERMINAL_RECEIPT":
                break
            await asyncio.sleep(.02)
        self.assertEqual(result["code"], "LOG", result)
        self.assertEqual(result["operation"]["code"], "LEASE_EXPIRED")
        self.assertEqual(result["rollback"]["restoration"], "CONFIRMED")
        self.assertEqual((await self.rb.log())["candidate_request_id"], a["request_id"])
        self.assertEqual((await self.ver.log(a["request_id"]))["operation"]["state"], "INSTALLED")
        self.assertTrue(self.gate.open)

    async def test_inconsistent_receipt_must_not_certify_recovery(self):
        await self.publish()
        r = await self.call("rollback.execute", "ROLLED_BACK")
        original = logs._load
        for field in ("release", "rank", "digest", "controller"):
            def altered(folder, rid, *, name="atomic"):
                out = deepcopy(original(folder, rid, name=name))
                if name == "":
                    return None if field == "controller" else out
                if field == "rank":
                    out["integrity"]["participants"].pop()
                if field == "release":
                    out["released"] = False
                if field == "digest":
                    out["receipt_id"] = "other"
                return out
            with patch.object(logs, "_load", altered):
                result = await self.rb.log(r["request_id"])
                self.assertEqual(result["rollback"]["restoration"], "UNCONFIRMED", result)
                self.assertEqual(result["operation"]["state"], "UNCONFIRMED")

    async def test_wrong_subject_and_offline_abort(self):
        r, pub = await self.observed()
        second = await self.stage(2)
        self.assertEqual((await self.ver.log(second["request_id"], verify_id=r["request_id"]))["code"],
                         "EVIDENCE_MISMATCH")
        end = await self.call("abort", "ABORTED", tx_id=self.tx)
        result = await self.rb.log(end["request_id"])
        self.assertEqual(result["rollback"]["restoration"], "CONFIRMED", result)
        self.assertEqual((await self.ver.log(pub["request_id"], verify_id="missing"))["code"], "UNKNOWN_REQUEST")

    async def test_case_and_explicit_decision_round_trip(self):
        r, pub = await self.observed()
        args = dict(operation_id=pub["request_id"], verify_id=r["request_id"], case=self.case,
                    baseline={"tpot_ms": 10, "failed": 0}, trial={"tpot_ms": 9, "failed": 0},
                    decision="keep", trial_source={"ref": "case-a/run1", "samples": 50})
        with patch.object(self.client, "collective_rpc", side_effect=AssertionError("RPC")):
            result = await self.opt.record(**args)
        self.assertEqual(result["code"], "LOG_RECORDED", result)
        self.assertEqual(result["metrics"]["delta_pct"], {"tpot_ms": -10, "failed": None})
        self.assertEqual(result["measurement_source"], "CALLER_SUPPLIED")
        self.assertEqual(result["verification"]["evidence_id"], r["evidence_id"])
        later = await self.opt.record(**dict(args, decision="hold", case=dict(self.case, requests=60)))
        self.assertNotEqual(result["case_id"], later["case_id"])
        self.assertEqual((await self.opt.read(result["log_id"]))["decision"], "keep")
        self.assertEqual((await self.opt.read())["decision"], "hold")
        dest = self.svc.folder / "optimization.jsonl"
        self.assertEqual(len(dest.read_text().splitlines()), 2)
        self.assertEqual(dest.stat().st_mode & 0o077, 0)
        self.assertNotIn("observations", dest.read_text())

    async def test_reject_bad_input_and_symlinks(self):
        pub = await self.publish()
        args = dict(operation_id=pub["request_id"], case=self.case, trial={"qps": 1})
        for more, code in [
            ({"trial_source": {"case_digest": "wrong"}}, "CASE_MISMATCH"),
            ({"trial_source": {"version": "other"}}, "EVIDENCE_MISMATCH"),
            ({"case": dict(self.case, prompt="private")}, "INVALID_INPUT"),
            ({"case": {"tool": "AISBench"}}, "INVALID_INPUT"),
            ({"trial": {"qps": float("nan")}}, "INVALID_INPUT"),
            ({"baseline": {"qps_ms": 1}}, "METRIC_MISMATCH"),
            ({"operation_id": "missing"}, "UNKNOWN_REQUEST")]:
            self.assertEqual((await self.opt.record(**dict(args, **more)))["code"], code)
        self.assertFalse((self.svc.folder / "optimization.jsonl").exists())
        other = self.root / "private"
        other.write_text("untouched")
        (self.svc.folder / "optimization.jsonl").symlink_to(other)
        self.assertEqual((await self.opt.record(**args))["code"], "LOG_UNAVAILABLE")
        self.assertEqual(other.read_text(), "untouched")

    async def test_bracket_retains_drift_tail_and_failures_across_views(self):
        proof, pub = await self.observed()
        before = dict(qps=90, ttft_ms=50, tpot_ms=10, p95_ms=100, zero=0)
        controls = dict(before=before, after=dict(before, qps=110))
        args = dict(operation_id=pub["request_id"], case=self.case, trial=dict(before, qps=120, p95_ms=110),
                    bracket=controls, verify_id=proof["request_id"], decision="rollback",
                    trial_source=dict(samples=50, failures=1))
        for extra in (dict(compact=True, detail=True), dict(trial_source=dict(samples=True)),
                      dict(bracket=dict(before=before)), dict(baseline=before)):
            self.assertNotEqual((await self.opt.record(**dict(args, **extra)))["code"], "LOG_RECORDED")
        self.assertFalse((self.svc.folder / "optimization.jsonl").exists())
        out = await self.opt.record(**args, compact=True)
        self.assertEqual(out["code"], "LOG_RECORDED", out)
        self.assertNotIn("restoration", out)
        self.assertEqual(out["artifacts"]["trial"]["failures"], 1)
        self.assertEqual(out["metrics"]["delta_pct"]["qps"], 20)
        self.assertEqual(out["metrics"]["delta_pct"]["p95_ms"], 10)
        self.assertIsNone(out["metrics"]["delta_pct"]["zero"])
        self.assertAlmostEqual(out["metrics"]["bracket"]["drift_pct"]["qps"], 2000/90)
        read = await self.opt.read(out["log_id"], detail=True)
        self.assertEqual(read["metrics"], out["metrics"])
        self.assertEqual(read["evidence"]["verification"]["evidence_id"], proof["evidence_id"])
        with patch.object(logs, "_load", return_value=None):
            stale = await self.opt.read(detail=True)
            self.assertEqual(stale["evidence"]["code"], "UNKNOWN_REQUEST")
            self.assertEqual(stale["metrics"], out["metrics"])

    async def test_parallel_append_integrity_and_partial_tail(self):
        pub = await self.publish()
        replies = await asyncio.gather(*(self.opt.record(operation_id=pub["request_id"], case=self.case,
                                                        trial={"qps": n}) for n in range(6)))
        self.assertEqual(len({r["log_id"] for r in replies}), 6)
        for n, reply in enumerate(replies):
            item = await self.opt.read(reply["log_id"])
            self.assertEqual(item["metrics"]["trial"]["qps"], n)
        path = self.svc.folder / "optimization.jsonl"
        with path.open("ab") as stream:
            stream.write(b'{"cut":')
        self.assertEqual((await self.opt.read())["code"], "INCOMPLETE_LOG")
        retry = await self.opt.record(operation_id=pub["request_id"], case=self.case, trial={"qps": 1})
        self.assertEqual(retry["code"], "INCOMPLETE_LOG")
        self.assertEqual((await self.opt.read(replies[1]["log_id"]))["code"], "LOG")

    async def test_cli_and_session_selection(self):
        pub = await self.publish()
        args = ["--target", "dev", "--session", "s-logs"]
        result = await log_cli.execute(["verifier", *args, "--request-id", pub["request_id"]])
        self.assertEqual(result["code"], "LOG")
        file = self.root / "input.json"
        file.write_text(json.dumps(dict(operation_id=pub["request_id"], case=self.case, trial={"qps": 2})))
        created = await log_cli.execute(["optimization", *args, "--file", str(file)])
        read = await log_cli.execute(["optimization", *args, "--last"])
        self.assertEqual(created["log_id"], read["log_id"])
        (self.root / "s-other").mkdir(mode=0o700)
        self.assertEqual((await self.ver.log(pub["request_id"]))["code"], "AMBIGUOUS_SESSION")
        self.assertEqual((await OptimizationLog("dev", session="../tmp").read())["code"], "INVALID_INPUT")

    def test_projection_does_not_leak_token_vectors_or_conflate_coverage(self):
        raw = {"code": "OBSERVED", "complete": True, "requested": {"complete": False},
               "answers": [dict(check="output.tokens", result="OUTPUT_MISMATCH", actual=[1, 2], expected=[1, 3]),
                           dict(check="parameters", field="BLOCK_SIZE", actual=256, reference=256, expected=2,
                                measured=2, result="MATCH")]}
        result = observation(raw)
        self.assertFalse(result["scope"]["complete"])
        self.assertNotIn("actual", result["answers"][0])
        self.assertEqual(result["answers"][1]["expected_count"], 2)
        self.assertEqual(result["answers"][1]["reference"], 256)
        raw["answers"][1].update(by_rank=[{"rank": 1, "actual": 128, "result": "PARAMETER_MISMATCH"}])
        raw["answers"][0].update(by_rank=[{"rank": 0, "actual": [1, 2]}])
        result = observation(raw)
        self.assertEqual(result["answers"][1]["by_rank"][0]["actual"], 128)
        self.assertNotIn("actual", result["answers"][0]["by_rank"][0])

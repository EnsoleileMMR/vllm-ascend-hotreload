"""Exercise independent cold and live Workers with real signed source and receipt handling."""
import asyncio
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests import test_live_transaction as fixture
from tests.test_restart_equivalence import git, NAME, PATH
from tests.test_restart_reference import NATIVE, PROFILE
from vllm_ascend_hotreload.live import sites
from vllm_ascend_hotreload.managed import restart_reference as ref
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.endpoint import ManagedEndpoint
from vllm_ascend_hotreload.managed.source import Workspace

BEFORE = b"""import torch
class Model(torch.nn.Module):
    def forward(self):
        return torch.tensor([1.0, 2.0, 3.0])
    def compute_logits(self, values):
        return values
"""
DIFFERENT = BEFORE.replace(b"3.0", b"4.0")
EQUAL = BEFORE.replace(b"3.0])", b"3.0]).clone()")


class RestartTransactions(unittest.IsolatedAsyncioTestCase):
    create = fixture.Transactions.create
    assert_clean = fixture.Transactions.assert_clean
    body = fixture.Transactions.body

    def setUp(self):
        fixture.Transactions.setUp(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "edit"
        self.file = self.repo / PATH
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(BEFORE)
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "baseline")
        self.installed = self.root / "installed" / PATH
        self.installed.parent.mkdir(parents=True)
        self.installed.write_bytes(BEFORE)
        self.refs = self.root / "approved"
        self.refs.mkdir(mode=0o700)
        self.msg = {"action": "plan", "worktree": str(self.repo), "restart_equivalent": True}

    def deploy(self, name, *, cold=False, approval=None, shapes=()):
        session = self.root / name
        session.mkdir(mode=0o700)
        env = {"ASCEND_HOTRELOAD_SESSION": str(session)}
        with patch("vllm_ascend_hotreload.managed.restart._locate", return_value=self.installed.parent):
            policy = ref.configure(env, session, NATIVE, self.repo if cold else None, PROFILE, approval,
                                   None if cold else self.repo)
        source = None if cold else Workspace(self.repo, session, env)
        for key in (ref._APPROVED, ref._DIRECTORY, ref._BOOT, ref._LAUNCH, ref._PROFILE):
            os.environ.pop(key, None)
        os.environ.update(env)
        self.create(shapes)
        self.aliases = []
        for rank in self.client.workers:
            path = session / "cold" / PATH if cold else self.installed
            # Model a separate interpreter for each rank. They must not share the function object.
            spec = importlib.util.spec_from_file_location(NAME, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            runner = rank.model_runner
            runner.model = module.Model()
            runner.get_model = lambda r=runner: r.model
            rank.participant.sites = sites.discover(runner)
            self.aliases.append(runner.model.forward)
        endpoint = ManagedEndpoint()
        endpoint.control = self.control
        endpoint.info = {"topology": {"tp": 2}, "features": {}, "restrictions": []}
        endpoint.instance = self.control.instance
        deployment = Controller(session, source, restart=policy)

        async def discover():
            return [(None, await endpoint.handle({"action": "snapshot"}))]

        async def request(path, state, action, body):
            return await endpoint.handle({"action": action, "instance": state["instance"], "body": body})

        deployment.discover, deployment.request = discover, request
        return deployment

    def aliases_are(self, value):
        for alias in self.aliases:
            self.assertEqual(alias().tolist()[-1], value)
            self.assertNotIn("forward", vars(alias.__self__))

    @unittest.skipUnless(sys.platform == "linux", "requires private Unix credentials")
    async def test_hr_subprocess_roundtrip(self):
        from vllm_ascend_hotreload.managed.ipc import CONTROL, directory, listen
        env = {"ASCEND_HOTRELOAD_HOME": str(self.root / "home")}
        server = self.deploy("quick")

        async def hr(*args, code, success=True):
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-m", "vllm_ascend_hotreload.managed.quick", *args,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
            self.assertEqual(proc.returncode, 0 if success else 1, (out[:600], err[:600]))
            result = json.loads(out)
            self.assertEqual(result["code"], code, str(result)[:600])
            self.assertEqual(result["session"], "quick")
            self.assertEqual(result["target"], "test")
            return result

        with patch.dict(os.environ, env):
            async with await listen(directory("test", create=True) / CONTROL, server.handle):
                await hr("reload", code="NOOP")
                self.file.write_bytes(EQUAL)
                preview = await hr("reload", "--dry-run", code="PLANNED")
                self.assertEqual(preview["affected"], 2)
                self.assertEqual(server.transactions_started, 0)
                trial = await hr("try", "--benchmark", "0", code="TRIAL_RESTORED")
                self.assertTrue(trial["baseline_restored"])
                self.assertTrue(trial["canary_match"])
                self.assertEqual(trial["coverage"]["hit_workers"], 2)
                self.assertGreaterEqual(trial["coverage"]["calls"], 2)
                self.assertEqual(trial["snapshot"], preview["snapshot"])
                self.assertEqual(trial["changed"], [NAME + ".Model.forward"])
                self.assert_clean()
                save = trial["apply"][1:]
                self.file.write_bytes(DIFFERENT)
                await hr(*save, code="STALE_WORKSPACE", success=False)
                self.file.write_bytes(EQUAL)
                await hr(*save, "--require-gain", code="GAIN_NOT_PROVEN", success=False)
                applied = await hr(*save, "--request-id", "keep", code="COMMITTED")
                replay = await hr(*save, "--request-id", "keep", code="COMMITTED")
                self.assertTrue(replay["replayed"])
                self.assertEqual(applied["revision"], replay["revision"])
                await hr(*applied["undo"][1:], code="ROLLED_BACK")
                historical = await hr(*save, "--request-id", "keep", code="COMMITTED")
                self.assertNotIn("undo", historical)
                self.assertGreater(historical["current_revision"], historical["revision"])
                self.assertEqual(self.file.read_bytes(), EQUAL)
                self.assert_clean()
                await hr("reload", code="COMMITTED")
                await hr("rollback", code="ROLLED_BACK")
                self.assert_clean()

    async def test_new_process_runs_changed_constructor_and_reports_lazy_shadowed_or_changed_modules(self):
        startup = BEFORE.replace(b"    def forward(self):", b"""    def __init__(self):
        super().__init__()
        self.value = 9.0
    def forward(self):""").replace(b"3.0", b"self.value")
        self.file.write_bytes(startup)
        running = self.deploy("original")
        self.assertEqual((await running.handle(self.msg))["code"], "COLD_START_REQUIRED")
        self.assertEqual((await running.handle({"action": "boot-check"}))["code"], "COLD_START_REQUIRED")
        cold = self.deploy("new", cold=True)
        self.assertFalse(cold.restart["calibratable"])
        refused = await cold.handle({"action": "restart-reference", "request_id": "invalid"})
        self.assertEqual(refused["source"]["next_action"], "boot-check")
        self.assertEqual(refused["code"], "COLD_START_REQUIRED")
        self.aliases_are(9.0)
        cmd = {"action": "boot-check"}
        self.assertEqual((await cold.handle(cmd))["code"], "BOOT_INCOMPLETE")
        changed = cold.folder / "cold" / PATH
        with patch.dict(sys.modules, {NAME: importlib.util.module_from_spec(
                importlib.util.spec_from_file_location(NAME, changed))}):
            result = await cold.handle(cmd)
            self.assertEqual(result["code"], "OK", str(result)[:400])
            self.assertEqual(len(result["workers"]), 2)
            changed.write_bytes(BEFORE)
            self.assertEqual((await cold.handle(cmd))["code"], "BOOT_MISMATCH")
            sys.modules[NAME].__file__ = str(self.installed)
            bad = await cold.handle(cmd)
            self.assertEqual(bad["workers"][1]["modules"][NAME], "different_origin")
        self.assertEqual(self.client.calls["pause"], 0)
        self.assertEqual(self.client.calls["generate"], 0)
        self.assert_clean()

    async def test_changed_logits_need_cold_target_and_baseline_is_never_overwritten(self):
        self.file.write_bytes(DIFFERENT)
        baseline = self.deploy("baseline")
        rejected = await baseline.handle({**self.msg, "action": "apply", "request_id": "refuse"})
        self.assertEqual(rejected["code"], "REJECTED", str(rejected)[:450])
        info = rejected["evidence"]
        self.assertFalse(info["validation"]["matches_baseline"])
        self.assertIsNone(info["validation"]["matches_target"])
        self.assertEqual(info["before"], info["restored"])
        self.assert_clean()
        self.aliases_are(3)
        boot = self.deploy("boot", cold=True)
        proof = await boot.handle({"action": "restart-reference", "request_id": "v2"})
        self.assertEqual(proof["code"], "REFERENCE", str(proof)[:450])
        self.assertEqual(proof["evidence"]["first"]["logits"], info["after"]["logits"])
        service = self.deploy("live", approval=self.refs)
        msg = {"action": "plan", "worktree": str(self.repo)}
        self.assertEqual((await service.handle(dict(msg, file=PATH)))["code"], "INVALID_SCOPE")
        missing = await service.handle(msg)
        self.assertEqual(missing["code"], "REFERENCE_REQUIRED", str(missing)[:450])
        path = self.refs / missing["source"]["filename"]
        path.write_text(json.dumps(proof))
        path.chmod(0o600)
        plan = await service.handle(msg)
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:450])
        self.assertEqual(plan["source"]["approved_pin"], proof["pin"])
        request = {"action": "trial", "plan_id": plan["plan_id"], "request_id": "try"}
        trial = await service.handle(request)
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:450])
        self.assert_clean()
        self.aliases_are(3)
        apply = {"action": "apply", "trial_id": "try", "request_id": "use"}
        self.file.write_bytes(EQUAL)
        self.assertEqual((await service.handle(apply))["code"], "STALE_WORKSPACE")
        self.file.write_bytes(DIFFERENT)
        path.unlink()
        self.assertEqual((await service.handle(apply))["code"], "REFERENCE_REQUIRED")
        path.write_text(json.dumps(proof))
        path.chmod(0o600)
        kept = await service.handle(apply)
        self.assertEqual(kept["code"], "COMMITTED", str(kept)[:500])
        self.assertTrue((await service.handle(apply))["replayed"])
        self.assertEqual(kept["evidence"]["after"], kept["evidence"]["unwrapped"])
        check = kept["evidence"]["validation"]
        self.assertFalse(check["matches_baseline"])
        self.assertTrue(check["matches_target"])
        self.aliases_are(4)
        self.assertEqual((await service.handle(msg))["code"], "NOOP")
        self.file.write_bytes(BEFORE)
        cleanup = await service.handle(msg)
        self.assertEqual(cleanup["code"], "ACTIVE_REVISION")
        self.assertEqual(cleanup["source"]["next_action"], {"action": "rollback", "to": 0, "expected_revision": 1})
        self.aliases_are(4)
        path.unlink()  # Undo must remain possible after revocation.
        reverted = await service.handle({"action": "rollback", "to": 0, "request_id": "undo"})
        self.assertEqual(reverted["code"], "ROLLED_BACK", str(reverted)[:500])
        self.assert_clean()
        self.aliases_are(3)
        from vllm_ascend_hotreload.managed.planner import Rejected
        from vllm_ascend_hotreload.managed.restart_audit import audit
        evidence = audit(proof, trial, kept, reverted)
        self.assertTrue(evidence["changed_from_baseline"] and evidence["matches_cold_target"])
        self.assertTrue(evidence["resources_unchanged"])
        mixed = deepcopy(reverted)
        mixed["evidence"]["workers"][0]["resources"]["pid"] += 1
        with self.assertRaises(Rejected):
            audit(proof, trial, kept, mixed)
        with self.assertRaises(Rejected):
            audit(proof, trial, kept, {})
        for field in ("workers", "unwrapped", "validation", "after"):
            damaged = deepcopy(kept["evidence"])
            damaged.pop(field)
            self.assertFalse(ref.verified(damaged, kept["plan"], "apply"))

    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_trial_and_retained_successors_revert_to_their_real_parent(self):
        service = self.deploy("chain")
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        initial = [f.__func__.__code__ for f in self.aliases]
        versions = [initial]
        lineage = []
        for depth in (1, 2, 3):
            self.file.write_bytes(BEFORE.replace(b"3.0])", b"3.0])" + b".clone()" * depth))
            trial = await service.handle({**msg, "action": "trial", "request_id": f"try-{depth}"})
            self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:800])
            self.assertEqual(trial["plan"]["source"].get("parent_lineage", []), lineage)
            restored = trial["evidence"]["restoration"]
            self.assertEqual(restored["before_source"], "trial_unwrapped")
            self.assertEqual(restored["before"], trial["evidence"]["unwrapped"])
            self.assertEqual(restored["after"]["output"], trial["evidence"]["before"]["output"])
            for f, prev in zip(self.aliases, versions[-1]):
                self.assertIs(f.__func__.__code__, prev)
            keep = await service.handle({"action": "apply", "trial_id": f"try-{depth}",
                                         "request_id": f"keep-{depth}"})
            self.assertEqual(keep["code"], "COMMITTED", str(keep)[:800])
            lineage.append(keep["plan"]["spec"]["variant"])
            for w in keep["evidence"]["workers"]:
                self.assertEqual(w["lineage"], lineage)
            versions.append([f.__func__.__code__ for f in self.aliases])
            self.assertEqual((await service.handle({**msg, "action": "plan"}))["code"], "NOOP")
            self.aliases_are(3)
        self.file.write_bytes(DIFFERENT)
        rejected = await service.handle({**msg, "action": "trial", "request_id": "drift"})
        self.assertEqual(rejected["code"], "REJECTED", str(rejected)[:400])
        self.aliases_are(3)
        self.file.write_bytes(BEFORE)
        self.assertEqual((await service.handle({**msg, "action": "plan"}))["code"], "ACTIVE_REVISION")
        for idx in range(2, -1, -1):
            back = await service.handle({"action": "rollback", "request_id": f"undo-{idx}"})
            self.assertEqual(back["code"], "ROLLED_BACK", str(back)[:500])
            self.assertEqual(back["evidence"]["validation"]["basis"], "previous" if idx else "startup")
            self.assertNotIn("before_source", back["evidence"])
            for f, prev in zip(self.aliases, versions[idx]):
                self.assertIs(f.__func__.__code__, prev)
        self.assert_clean()

    def scheduler_case(self, shapes=()):
        module = "vllm_ascend.test_schedule"
        path = self.file.with_name("test_schedule.py")
        code = b"""from tests.test_live_scheduler import Scheduler
class LiveScheduler(Scheduler):
    def schedule(self, requests, tokens=0):
        def capped(n):
            return min(n, self.max_num_active_reqs, key=lambda value: value)
        requests = capped(requests)
        return self.make_data(requests, tokens)
    def make_data(self, requests, tokens):
        return super().schedule(requests, tokens)
    def dormant(self):
        return 1
    def get_request_counts(self):
        return super().get_request_counts()
"""
        path.write_bytes(code)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "schedule source")
        installed = self.installed.with_name(path.name)
        installed.write_bytes(code)
        spec = importlib.util.spec_from_file_location(module, installed)
        scheduler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scheduler)
        sys.modules[module] = scheduler
        self.addCleanup(sys.modules.pop, module, None)
        service = self.deploy("sched", shapes=shapes)
        target = self.client.engine_core.scheduler
        target.__class__ = scheduler.LiveScheduler
        prior = target.schedule
        original = prior.__func__.__code__
        generate = self.client.generate

        async def scheduled(*args, **kwargs):
            prior(0, 1)
            async for answer in generate(*args, **kwargs):
                yield answer

        self.client.generate = scheduled
        path.write_bytes(code.replace(b"self.make_data(requests,", b"self.make_data(requests + 0,")
                         .replace(b"super().schedule(requests, tokens)", b"super().schedule(requests, tokens + 0)"))
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        return service, msg, prior, original, path, scheduler

    async def test_update_engine_schedule_and_helper_as_one_revision(self):
        from vllm_ascend_hotreload.managed.quick import compact
        service, msg, prior, original, path, scheduler = self.scheduler_case()
        target = prior.__self__
        trial = await service.handle({**msg, "action": "trial", "request_id": "sched-1"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:900])
        self.assertEqual(trial["plan"]["modify"], ["engine"])
        self.assertEqual(compact(trial)["coverage"]["hit_engines"], 1)
        self.assertTrue(all(v > 0 for v in trial["evidence"]["engines"][0]["active"]["stats"]["member_calls"]))
        self.assertIs(prior.__func__.__code__, original)
        keep = await service.handle({"action": "apply", "trial_id": "sched-1", "request_id": "keep-sched"})
        self.assertEqual(keep["code"], "COMMITTED", str(keep)[:500])
        self.assertIsNot(prior.__func__.__code__, original)
        self.assertNotIn("schedule", vars(target))
        self.assertEqual(self.control.code_epoch, 0)
        self.assertFalse(any(k.startswith("_ascend_hr_hit_") for k in vars(scheduler)))
        self.assertEqual((await service.handle({"action": "rollback", "request_id": "back-sched"}))["code"],
                         "ROLLED_BACK")
        self.assertIs(prior.__func__.__code__, original)
        path.write_bytes(path.read_bytes().replace(b"return 1", b"return 2"))
        missed = await service.handle({**msg, "action": "trial", "request_id": "sched-missed"})
        self.assertEqual(missed["code"], "REJECTED", str(missed)[:500])
        self.assertTrue(missed["evidence"]["baseline_restored"])
        self.assertIs(prior.__func__.__code__, original)
        self.assert_clean()

    async def test_one_schedule_and_worker_revision_with_graphs(self):
        from benchmarks.rsi_coverage import _hits
        from vllm_ascend_hotreload.managed.quick import compact
        service, msg, prior, original, path, _ = self.scheduler_case((1, 2))
        self.file.write_bytes(EQUAL)
        saved = [fn.__func__.__code__ for fn in self.aliases]
        trial = await service.handle({**msg, "action": "trial", "request_id": "unified"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1200])
        self.assertEqual(trial["plan"]["modify"], ["engine", "worker:0", "worker:1"])
        self.assertTrue(trial["plan"]["runtime"]["recapture"])
        self.assertEqual(trial["plan"]["runtime"]["levels"], ["L0", "L2"])
        self.assertIs(_hits(trial["evidence"], trial["plan"]), True)
        coverage = compact(trial)["coverage"]
        self.assertEqual((coverage["hit_engines"], coverage["hit_workers"]), (1, 2))
        self.assertIs(prior.__func__.__code__, original)
        for role in ("engines", "workers"):
            for stage in ("candidate", "recovery"):
                corrupt = deepcopy(trial["evidence"])
                (corrupt if stage == "candidate" else corrupt["restoration"])[role].pop()
                self.assertFalse(ref.verified(corrupt, trial["plan"], "trial"))
            for key, value in (("role", "api"), ("pid", -1), ("receivers", []), ("epoch", 123)):
                corrupt = deepcopy(trial["evidence"])
                corrupt[role][0][key] = value
                self.assertFalse(ref.verified(corrupt, trial["plan"], "trial"))
        keep = await service.handle({"action": "apply", "trial_id": "unified", "request_id": "keep-all"})
        self.assertEqual(keep["code"], "COMMITTED", str(keep)[:900])
        self.assertIsNot(prior.__func__.__code__, original)
        self.assertTrue(all(fn.__func__.__code__ is not old for fn, old in zip(self.aliases, saved)))
        self.assertEqual(self.control.code_stack, self.control.engine_code.code_stack)
        undo = await service.handle({"action": "rollback", "request_id": "undo-all"})
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:900])
        self.assertIs(prior.__func__.__code__, original)
        self.assertTrue(all(fn.__func__.__code__ is old for fn, old in zip(self.aliases, saved)))
        self.assert_clean()

    async def test_missed_scheduler_or_failed_worker_restores_both_roles(self):
        service, msg, prior, original, path, _ = self.scheduler_case()
        self.file.write_bytes(EQUAL)
        saved = [fn.__func__.__code__ for fn in self.aliases]

        def fail(action, replies):
            if action == "seal":
                replies[1].update(ok=False, error="second rank failed")

        original_inject = self.client.inject
        for key in ("seal", "miss"):
            self.client.inject = fail if key == "seal" else original_inject
            if key == "miss":
                path.write_bytes(path.read_bytes().replace(b"return 1", b"return 2"))
            reply = await service.handle({**msg, "action": "trial", "request_id": "failed-" + key})
            self.assertEqual(reply["code"], "REJECTED", str(reply)[:900])
            self.assertTrue(reply["evidence"]["baseline_restored"])
            self.assertEqual(set(reply["evidence"]["aborted"]), {"worker", "engine"})
            self.assertIs(prior.__func__.__code__, original)
            self.assertTrue(all(fn.__func__.__code__ is old for fn, old in zip(self.aliases, saved)))
            self.assert_clean()

    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_engine_and_workers_keep_and_revert_same_lineage(self):
        service, msg, prior, original, path, _ = self.scheduler_case()
        first = path.read_bytes()
        publications = []
        for number in (1, 2):
            path.write_bytes(first.replace(b"requests + 0", b"requests" + b" + 0" * number))
            self.file.write_bytes(EQUAL.replace(b".clone()", b".clone()" * number))
            reply = await service.handle({**msg, "action": "apply", "request_id": f"revision-{number}"})
            self.assertEqual(reply["code"], "COMMITTED", str(reply)[:750])
            publications.append(prior.__func__.__code__)
            self.assertEqual(self.control.code_stack, self.control.engine_code.code_stack)
            self.assertEqual(len(self.control.code_stack), number)
        for number, expected in enumerate((publications[0], original)):
            result = await service.handle({"action": "rollback", "request_id": f"undo-{number}"})
            self.assertEqual(result["code"], "ROLLED_BACK", str(result)[:750])
            self.assertIs(prior.__func__.__code__, expected)
            self.assertEqual(self.control.code_stack, self.control.engine_code.code_stack)
        self.assert_clean()

    async def test_scheduler_control_calls_cannot_count_as_user_execution(self):
        service, msg, prior, original, path, _ = self.scheduler_case()
        path.write_bytes(path.read_bytes().replace(b"return super().get_request_counts()",
                                                   b"return tuple(super().get_request_counts())"))
        result = await service.handle({**msg, "action": "trial", "request_id": "control-only"})
        self.assertEqual(result["code"], "REJECTED", str(result)[:840])
        self.assertIn("get_request_counts", result["evidence"]["reason"])
        self.assertIs(prior.__func__.__code__, original)
        self.assert_clean()

    async def test_truncated_worker_inventory_blocks_scheduler_publication(self):
        service, msg, *_ = self.scheduler_case()
        original = self.client.inject

        def truncated(action, replies):
            original(action, replies)
            if action == "source_targets":
                replies[0]["process"].update(incomplete=True, diagnostics=[{"reason": "DISCOVERY_LIMIT"}])

        self.client.inject = truncated
        plan = await service.handle({**msg, "action": "plan"})
        self.assertEqual(plan["code"], "COLD_START_REQUIRED", str(plan)[:500])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_new_cross_role_alias_invalidates_saved_plan(self):
        service, msg, prior, original, *_ = self.scheduler_case()
        self.file.write_bytes(EQUAL)
        plan = await service.handle({**msg, "action": "plan"})
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:500])
        self.client.workers[0].model_runner.late_alias = prior
        apply = await service.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": "late"})
        self.assertIn(apply["code"], {"STALE_PLAN", "COLD_START_REQUIRED"})
        self.assertIs(prior.__func__.__code__, original)
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_graphs_capture_once_each_way_and_leave_no_probe(self):
        self.file.write_bytes(EQUAL)
        service = self.deploy("graphs", shapes=(1, 2))
        trial = await service.handle({**self.msg, "action": "trial", "request_id": "x"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:450])
        self.assert_clean()
        for row in trial["evidence"]["workers"]:
            self.assertTrue(row["active"]["stats"]["sealed"])
            self.assertEqual(row["graph"]["rebuilds"], 1)
        self.assertTrue(all(r.participant.graphs.rebuilds == 2 for r in self.client.workers))
        for field in ("recordings", "capture_hits"):
            changed = deepcopy(trial["evidence"])
            changed["workers"][0][field] = {} if field == "recordings" else 0
            self.assertFalse(ref.verified(changed, trial["plan"], "trial"))
        changed = deepcopy(trial["evidence"])
        changed["restoration"]["workers"][1]["graph"]["replays"]["2"] = 0
        self.assertFalse(ref.verified(changed, trial["plan"], "trial"))

    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_retained_graph_successor_rebuilds_and_verifies_its_actual_parent(self):
        service = self.deploy("graphs-chain", shapes=(1, 2))
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        self.file.write_bytes(EQUAL)
        first = await service.handle({**msg, "action": "apply", "request_id": "first"})
        self.assertEqual(first["code"], "COMMITTED", str(first)[:560])
        parent = [f.__func__.__code__ for f in self.aliases]
        self.file.write_bytes(EQUAL.replace(b".clone()", b".clone().clone()"))
        trial = await service.handle({**msg, "action": "trial", "request_id": "child"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:620])
        restored = trial["evidence"]["restoration"]["workers"]
        for row in restored:
            self.assertEqual(row["graph"]["rebuilds"], 3)
            self.assertEqual(set(row["recordings"]), {"1", "2"})
            self.assertEqual(row["active"]["digest"], first["plan"]["spec"]["variant"])
            self.assertTrue(row["active"]["stats"]["sealed"])
        for fn, code in zip(self.aliases, parent):
            self.assertIs(fn.__func__.__code__, code)
        broken = deepcopy(trial["evidence"])
        broken["restoration"]["workers"][1]["recordings"].pop("2")
        self.assertFalse(ref.verified(broken, trial["plan"], "trial"))
        keep = await service.handle({"action": "apply", "trial_id": "child", "request_id": "second"})
        self.assertEqual(keep["code"], "COMMITTED", str(keep)[:500])
        for rid in ("undo2", "undo1"):
            undo = await service.handle({"action": "rollback", "request_id": rid})
            self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:500])
        self.assert_clean()

    async def test_audit_rechecks_graphs_score_steps_and_both_recoveries(self):
        from vllm_ascend_hotreload.managed.planner import Rejected
        from vllm_ascend_hotreload.managed.restart_audit import audit

        self.file.write_bytes(EQUAL)
        cold = self.deploy("graph-cold", cold=True, shapes=(1, 2))
        proof = await cold.handle({"action": "restart-reference", "request_id": "capture"})
        self.assertEqual(proof["code"], "REFERENCE", str(proof)[:450])
        path = self.refs / "cold.json"
        path.write_text(json.dumps(proof))
        live = self.deploy("graph-hot", approval=path, shapes=(1, 2))
        trial = await live.handle({**self.msg, "action": "trial", "request_id": "test"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:450])
        kept = await live.handle({"action": "apply", "trial_id": "test", "request_id": "use"})
        self.assertEqual(kept["code"], "COMMITTED", str(kept)[:450])
        undone = await live.handle({"action": "rollback", "to": 0, "request_id": "undo"})
        self.assertEqual(undone["code"], "ROLLED_BACK", str(undone)[:450])
        self.assertEqual(audit(proof, trial, kept, undone)["code"], "OK")
        cases = [
            (1, ("plan", "targets"), []),
            (1, ("workers", 0, "graph", "ready"), False),
            (1, ("workers", 1, "graph", "replays", "2"), 0),
            (1, ("workers", 0, "recordings", "1"), 0),
            (1, ("workers", 1, "active", "stats", "member_captures", 0), 0),
            (1, ("unwrapped", "steps", 1), ["wrong"]),
            (1, ("after", "replay", 0), {}),
            (1, ("epoch",), 9),
            (0, ("restoration", "workers", 1, "resources", "pid"), 123456),
            (0, ("restoration", "workers", 1, "epoch"), 1),
            (0, ("restoration", "workers", 1, "graph", "rebuilds"), 1),
            (2, ("workers", 0, "graph", "rebuilds"), 3),
        ]
        for index, keys, value in cases:
            with self.subTest(index=index, keys=keys):
                records = deepcopy([trial, kept, undone])
                row = records[index]["evidence"]
                for key in keys[:-1]:
                    row = row[key]
                row[keys[-1]] = value
                with self.assertRaisesRegex(Rejected, ".+"):
                    audit(proof, *records)

    async def test_a_shared_module_omitted_by_site_discovery_cannot_escape_the_plan(self):
        self.file.write_bytes(EQUAL)
        service = self.deploy("shared")
        plan = await service.handle(self.msg)
        self.assertEqual(plan["code"], "PLANNED")
        for worker in self.client.workers:
            model = worker.model_runner.model
            model.first = type(model)()
            model.second = model.first
            worker.participant.sites = sites.discover(worker.model_runner)
            self.assertEqual(set(worker.participant.sites), {"model.forward"})
        rejected = await service.handle(self.msg)
        self.assertEqual(rejected["code"], "COLD_START_REQUIRED", str(rejected)[:450])
        missing = rejected["source"]["blockers"][0]["diagnostics"]
        self.assertEqual([row["site"] for row in missing], ["model.first.forward", "model.second.forward"])
        retry = await service.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": "old"})
        self.assertEqual(retry["code"], "REJECTED", str(retry)[:450])
        self.assert_clean()
        self.assertEqual(self.client.calls["install"], 0)

    async def test_partial_install_and_seal_failure_restore_both_ranks(self):
        self.file.write_bytes(EQUAL)
        service = self.deploy("fail")
        plan = await service.handle(self.msg)
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:500])
        saved = [alias.__func__.__code__ for alias in self.aliases]
        for step in ("install", "seal"):
            def fail(action, replies):
                if action == step:
                    replies[1].update(ok=False, error="lost second rank acknowledgement")

            self.client.inject = fail
            result = await service.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": step})
            self.assertEqual(result["code"], "REJECTED", str(result)[:500])
            self.assertEqual(result["evidence"]["before"], result["evidence"]["restored"])
            self.assert_clean()
            for alias, code in zip(self.aliases, saved):
                self.assertIs(alias.__func__.__code__, code)
        self.assertEqual(self.client.calls["abort"], 2)

    async def test_missing_worker_execution_proof_is_not_a_success_receipt(self):
        self.file.write_bytes(EQUAL)
        service = self.deploy("bad")
        original = service.request

        async def missing(path, state, action, body):
            result = await original(path, state, action, body)
            if action == "apply":
                result["workers"][1]["active"]["stats"]["sealed"] = False
            return result

        service.request = missing
        reply = await service.handle({**self.msg, "action": "apply", "request_id": "ambiguous"})
        self.assertEqual(reply["code"], "RECOVERY_REQUIRED", str(reply)[:500])
        self.assertIsNotNone(service.uncertain)

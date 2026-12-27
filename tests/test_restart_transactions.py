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
            for f, prev in zip(self.aliases, versions[idx]):
                self.assertIs(f.__func__.__code__, prev)
        self.assert_clean()

    async def test_update_engine_schedule_and_helper_as_one_revision(self):
        from vllm_ascend_hotreload.managed.quick import compact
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
        service = self.deploy("sched")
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

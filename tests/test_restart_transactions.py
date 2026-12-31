"""Exercise independent cold and live Workers with real signed source and receipt handling."""
import asyncio
from contextlib import ExitStack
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
from tests.cpu_deployment import deployment as cpu_deployment
from tests.test_restart_equivalence import git, NAME, PATH
from tests.test_restart_reference import NATIVE, PROFILE
from vllm_ascend_hotreload.live import lifecycle, sites
# Import before the fixture patches sys.modules so mock targets survive test teardown.
from vllm_ascend_hotreload.managed import evaluator, quick, workload
from vllm_ascend_hotreload.managed import restart_reference as ref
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
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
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
        self.modules = []
        for rank in self.client.workers:
            path = session / "cold" / PATH if cold else self.installed
            # Model a separate interpreter for each rank. They must not share the function object.
            spec = importlib.util.spec_from_file_location(NAME, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.modules.append(module)
            # The CPU fixture bypasses vLLM's WorkerWrapperBase.
            with lifecycle.observe(rank, "worker_constructor"):
                runner = rank.model_runner
            with lifecycle.observe(rank, "init_device"):
                runner.get_model = lambda r=runner: r.model
            with lifecycle.observe(rank, "load_model"):
                runner.model = module.Model()
            with lifecycle.observe(rank, "initialize_from_config"):
                rank.participant.sites = sites.discover(runner)
            if shapes:
                with lifecycle.observe(rank, "capture_model"):
                    runner.model.forward()
            self.aliases.append(runner.model.forward)
        endpoint = ManagedEndpoint()
        endpoint.control = self.control
        endpoint.info = {"topology": {"tp": 2}, "features": {}, "restrictions": []}
        endpoint.instance = self.control.instance
        deployment = cpu_deployment(session, source, restart=policy)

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
        self.assertEqual((await running.handle(self.msg))["code"], "PLAN_UNRESOLVED")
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

    async def test_no_direct_receiver_reuses_frozen_bytes_before_install(self):
        from vllm_ascend_hotreload.managed import definition_plan as resolver
        service = self.deploy("expand")
        self.file.write_bytes(EQUAL)
        lookups = []
        lookup = resolver.lookup_many

        async def hide_direct(*args, **kwargs):
            rows = await lookup(*args, **kwargs)
            lookups.append(rows)
            if len(lookups) == 1:
                return [dict(row, matches=[]) for row in rows]
            return rows

        # deploy() loads fixture modules outside sys.modules. The full
        # linker also requires the imported module, as in a real process.
        with patch.dict(sys.modules, {NAME: self.modules[0]}), patch.object(
                resolver, "lookup_many", hide_direct), patch.object(
                resolver, "freeze", wraps=resolver.freeze) as freeze:
            result = await service.handle(dict(action="plan", worktree=str(self.repo), auto_resolve=True))
        self.assertEqual(result["code"], "PLANNED", str(result)[:600])
        self.assertEqual(result["source"]["strategy"], "joint_update")
        self.assertEqual(freeze.call_count, 1)
        self.assertEqual(self.client.calls["install"], 0)

    async def test_agent_comparison_cannot_promote_or_override_primary_canary(self):
        service = self.deploy("compare")
        msg = dict(worktree=str(self.repo), auto_resolve=True, action="trial", agent_directed=True,
                   compare_only=True, request_id="compare")
        self.file.write_bytes(EQUAL)
        self.assertEqual((await service.handle(msg))["code"], "AGENT_POLICY_REQUIRED")
        service.policy = "agent"
        reply = await service.handle(msg)
        self.assertEqual(reply["code"], "TRIAL_RESTORED", str(reply)[:500])
        self.assertTrue(reply["baseline_restored"])
        self.assertTrue(reply["compare_only"])
        self.assertNotIn("trial_id", reply)
        refused = await service.handle(dict(action="apply", trial_id="compare", request_id="keep"))
        self.assertEqual(refused["code"], "UNVERIFIED_TRIAL")
        self.file.write_bytes(DIFFERENT)
        mismatch = await service.handle(dict(msg, request_id="primary"))
        self.assertEqual(mismatch["code"], "REJECTED")
        self.assertTrue(mismatch["evidence"]["baseline_restored"])
        self.assert_clean()

    async def test_trial_coverage_splits_real_signed_entry_counters(self):
        service = self.deploy("phases")
        self.file.write_bytes(EQUAL)
        msg = dict(action="trial", auto_resolve=True, worktree=str(self.repo),
                   workload=dict(prompts=[[1, 2]], max_tokens=1))

        async def stream(c, tokens, workload):
            if custom:
                for f in self.aliases:
                    f()
            return [[[1]]], {}

        def fixed_without_forward(rank, index):
            rank.model_runner.model.compute_logits(fixture.torch.tensor([1.0, 2.0, 3.0]))

        original = fixture.Rank.step
        # The fixture supports generate() only. Simulate the separate workload stream.
        with patch.object(workload, "check_engine"), patch.object(evaluator, "_group_stream", stream):
            for fixed, custom in ((True, False), (False, True), (True, True), (False, False)):
                request = dict(msg, coverage="phases", request_id=f"count-{int(fixed)}-{int(custom)}")
                with patch.object(fixture.Rank, "step", original if fixed else fixed_without_forward):
                    result = await service.handle(request)
                if fixed or custom:
                    self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:600])
                else:
                    self.assertEqual(result["evidence"]["outcome"], "NOT_HIT")
                counts = quick.compact(result)["coverage"]["by_phase"]
                self.assertEqual(counts, {"status": "COMPLETE", "canary": 2 * fixed, "workload": 2 * custom})
                replay = await service.handle(request)
                self.assertTrue(replay["replayed"])
                self.assertEqual(quick.compact(replay)["coverage"]["by_phase"], counts)
                conflict = await service.handle({**msg, "request_id": request["request_id"]})
                self.assertEqual(conflict["code"], "REQUEST_CONFLICT")
            custom = True
            default = await service.handle(dict(msg, request_id="default"))
            self.assertEqual(default["code"], "TRIAL_RESTORED")
            self.assertNotIn("phase_coverage", default["evidence"])
            self.assertNotIn("by_phase", quick.compact(default)["coverage"])
            self.aliases_are(3)

    async def test_diff_trial_binds_original_lines_and_retires_before_unwrapped_measurements(self):
        from vllm_ascend_hotreload.managed.planner import digest
        service = self.deploy("diff")
        # The empty line and comment disappear in the signed ast.unparse source.
        self.file.write_bytes(BEFORE.replace(
            b"        return torch", b"\n        # short circuit\n        if self.training and self.training:\n"
            b"            return torch.tensor([1.0, 2.0, 3.0]).clone()\n        return torch"))
        batch = dict(prompts=[[1]], max_tokens=1)
        plan = await service.handle(dict(action="plan", worktree=str(self.repo), auto_resolve=True, workload=batch))
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:500])
        request = dict(action="trial", request_id="coverage", coverage="diff", plan_id=plan["plan_id"])
        observed = []

        async def stream(c, tokens, workload):
            for f in self.aliases:
                observed.append(any(k.startswith("_ascend_hr_hit_") for k in f.__globals__))
                with patch.object(f.__self__, "training", False):
                    f()
            return [[[1]]], {}

        with patch.object(workload, "check_engine"), patch.object(evaluator, "_group_stream", stream):
            result = await service.handle(request)
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:700])
        report = quick.compact(result)["coverage"]["diff"]
        self.assertEqual(report["status"], "COMPLETE", report)
        rhs = next(p for p in report["points"] if p["path"].endswith(".values[1]"))
        self.assertEqual((rhs["span"][0], rhs["canary"]["start"], rhs["workload"]["start"]), (6, 2, 0))
        self.assertEqual(rhs["status"], "MISS")
        self.assertEqual(observed, [False] * 2 + [True] * 2 + [False] * 4)
        self.assertEqual(quick.compact(await service.handle(request))["coverage"]["diff"], report)
        for module in self.modules:
            self.assertFalse(any(k.startswith("_ascend_hr_hit_") for k in vars(module)))
        for key, value in (("variant", "wrong"), ("rows", []), ("maps", {})):
            damaged = deepcopy(result)
            damaged["evidence"]["diff_coverage"][key] = value
            self.assertEqual(quick.compact(damaged)["coverage"]["diff"], {"status": "UNKNOWN"})
        for kind in ("reordered", "decreasing", "different_schema", "missing_rank", "lost_edit", "duplicate_edit"):
            damaged = deepcopy(result)
            raw = damaged["evidence"]["diff_coverage"]
            symbol = next(iter(raw["maps"]))
            if kind == "reordered":
                raw["rows"].reverse()
            elif kind == "decreasing":
                raw["rows"][0]["counts"][symbol][1][0] += 100
            elif kind == "different_schema":
                raw["maps"][symbol]["points"][0]["span"][0] += 1
            elif kind in ("lost_edit", "duplicate_edit"):
                # An internally consistent transport digest cannot replace the independent inventory.
                point = next(p for p in raw["maps"][symbol]["points"] if p["role"] == "change")
                if kind == "lost_edit":
                    point.pop("edits")
                    point["role"] = "context"
                else:
                    point["edits"].append(point["edits"][0])
                raw["map_id"] = digest(raw["maps"])
            else:
                raw["rows"].pop()
            self.assertEqual(quick.compact(damaged)["coverage"]["diff"], {"status": "UNKNOWN"})
        self.aliases_are(3)

    async def test_diff_successor_compares_with_active_parent_instead_of_launch_tree(self):
        service = self.deploy("successor")
        msg = dict(auto_resolve=True, worktree=str(self.repo))
        body = BEFORE.replace(b"return torch", b"x = 0\n        return torch")
        self.file.write_bytes(body)
        first = await service.handle(dict(msg, action="trial", request_id="initial"))
        self.assertEqual(first["code"], "TRIAL_RESTORED", str(first)[:600])
        keep = await service.handle(dict(action="apply", trial_id="initial", request_id="keep"))
        self.assertEqual(keep["code"], "COMMITTED")
        self.file.write_bytes(body.replace(b"3.0])", b"3.0]).clone()"))

        async def stream(c, tokens, workload):
            for alias in self.aliases:
                alias()
            return [[[1]]], {}

        with patch.object(workload, "check_engine"), patch.object(evaluator, "_group_stream", stream):
            res = await service.handle(dict(msg, action="trial", request_id="next", coverage="diff",
                                            workload=dict(prompts=[[1, 2]], max_tokens=1)))
        self.assertEqual(res["code"], "TRIAL_RESTORED", str(res)[:600])
        report = quick.compact(res)["coverage"]["diff"]
        self.assertEqual(report["status"], "COMPLETE", report)
        self.assertEqual([(p["path"], p["status"]) for p in report["points"]], [("body[1]", "HIT")])
        undo = await service.handle(dict(action="rollback", request_id="undo"))
        self.assertEqual(undo["code"], "ROLLED_BACK")
        self.aliases_are(3)

    async def test_diff_trial_reconciles_each_region_against_the_installed_parent(self):
        service = self.deploy("regions")
        msg = dict(action="trial", auto_resolve=True, worktree=str(self.repo))
        parent = BEFORE.replace(
            b"        return torch", b"        if self.training and (self.training or bool(self.training)):\n"
            b"            return torch.tensor([1.0, 2.0, 3.0])\n        return torch")
        self.file.write_bytes(parent)
        trial = await service.handle(dict(msg, request_id="parent"))
        self.assertEqual(trial["code"], "TRIAL_RESTORED")
        keep = await service.handle(dict(action="apply", trial_id="parent", request_id="keep"))
        self.assertEqual(keep["code"], "COMMITTED")
        base = parent.replace(b"3.0])\n    def", b"3.0]).clone()\n    def")

        async def stream(c, tokens, workload):
            for alias in self.aliases:
                with patch.object(alias.__self__, "training", training):
                    alias()
            return [[[1]]], {}

        async def run(name, source):
            self.file.write_bytes(source)
            with patch.object(workload, "check_engine"), patch.object(evaluator, "_group_stream", stream):
                result = await service.handle(dict(msg, request_id=name, coverage="diff",
                                                   workload=dict(prompts=[[1]], max_tokens=1)))
            self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:500])
            return quick.compact(result)["coverage"]["diff"]

        for training in (True, False):
            report = await run("combined-" + str(int(training)), base.replace(b" or bool", b" and bool"))
            self.assertEqual(report["status"], "COMPLETE", report)
            inner, ret = [p for p in report["points"] if p["role"] == "change"]
            self.assertEqual(inner["edits"], ["body[0].test.values[1].op"])
            self.assertEqual(inner["precision"], "condition")
            self.assertEqual(inner["canary"]["start"], 2)
            self.assertEqual(inner["workload"]["start"], 2 if training else 0)
            self.assertEqual(inner["status"], "HIT" if training else "MISS")
            self.assertEqual(ret["precision"], "statement")
            self.assertEqual(ret["status"], "MISS" if training else "HIT")
        report = await run("ambiguous", base.replace(b"self.training and", b"self.training and self.training and"))
        self.assertEqual(report["status"], "PARTIAL", report)
        self.assertIn("AMBIGUOUS_MOVE_OR_REPEAT", [o["reason"] for o in report["omitted"]])
        self.assertEqual([p["path"] for p in report["points"] if p["role"] == "change"], ["body[1]"])
        undo = await service.handle(dict(action="rollback", request_id="undo"))
        self.assertEqual(undo["code"], "ROLLED_BACK")
        self.aliases_are(3)

    async def test_coverage_requires_a_frozen_workload_and_supported_mode(self):
        service = self.deploy("invalid")
        self.file.write_bytes(EQUAL)
        msg = dict(action="trial", auto_resolve=True, worktree=str(self.repo), coverage="phases")
        for i, extra in enumerate(({}, dict(coverage="all", workload=dict(prompts=[[1]], max_tokens=1)))):
            result = await service.handle({**msg, **extra, "request_id": f"bad-{i}"})
            self.assertEqual(result["code"], "INVALID_COVERAGE", str(result)[:500])
        self.assertEqual(service.transactions_started, 0)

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
        self.assertEqual(plan["code"], "PLAN_UNRESOLVED", str(plan)[:500])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_new_cross_role_alias_invalidates_saved_plan(self):
        service, msg, prior, original, *_ = self.scheduler_case()
        self.file.write_bytes(EQUAL)
        plan = await service.handle({**msg, "action": "plan"})
        self.assertEqual(plan["code"], "PLANNED", str(plan)[:500])
        self.client.workers[0].model_runner.late_alias = prior
        apply = await service.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": "late"})
        self.assertIn(apply["code"], {"STALE_PLAN", "PLAN_UNRESOLVED"})
        self.assertIs(prior.__func__.__code__, original)
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

    async def test_one_rank_consuming_the_target_during_load_blocks_the_whole_plan(self):
        self.file.write_bytes(EQUAL)
        service = self.deploy("load", shapes=(1,))
        preview = await service.handle(self.msg)
        self.assertEqual(preview["code"], "PLANNED", str(preview)[:500])
        reason = {"reason": "INITIALIZER_DEPENDENCY", "observed_in": "load_model"}
        with lifecycle.observe(self.client.workers[0], "load_model"):
            self.aliases[0]()
        mixed = await service.handle(self.msg)
        self.assertEqual(mixed["code"], "OWNER_MISMATCH", str(mixed)[:500])
        first, = [p for p in mixed["processes"] if p["role"] == "worker" and p["rank"] == 0]
        self.assertIn(reason, first["diagnostics"])
        with lifecycle.observe(self.client.workers[1], "load_model"):
            self.aliases[1]()
        both = await service.handle(self.msg)
        self.assertEqual(both["code"], "PLAN_UNRESOLVED", str(both)[:500])
        self.assertIn(reason, both["source"]["blockers"][0]["diagnostics"])
        self.assertEqual(self.client.calls["install"], 0)
        self.aliases_are(3)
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

    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="light")
    async def test_light_target_only_refresh_replays_both_models(self):
        await self._target_and_draft(light=True)

    async def test_target_only_refresh_replays_both_target_and_draft_on_each_worker(self):
        await self._target_and_draft(light=False)

    async def _target_and_draft(self, *, light):
        from types import SimpleNamespace as NS

        from vllm_ascend_hotreload.live.graph import Graphs

        service = self.deploy("draft", shapes=(1, 2))

        def add_draft(rank):
            runner = rank.model_runner
            main = runner.cudagraph_manager
            draft = NS(graphs={d: fixture.Program(p.output) for d, p in main.graphs.items()}, needs_capture=lambda: True, _graphs_captured=True,
                       _capture_stream=lambda desc: None)
            draft.run_fullgraph = lambda desc: draft.graphs[desc].replay()
            runner.speculator = NS(model=fixture.Model(), cudagraph_manager=draft)
            graph = rank.participant.graphs = Graphs(runner)
            graph.prepare_recapture = graph.validate_hooks
            target_step = rank.step

            def step(index):
                target_step(index)
                draft.run_fullgraph(fixture.Batch(index + 1))

            def capture():
                for m, model in ((main, runner.model), (draft, runner.speculator.model)):
                    for d in m.graphs:
                        m._capture_stream(d)
                        m.graphs[d] = fixture.Program(model.forward())
                graph._finish_capture()

            rank.step = step
            graph.recapture = capture

        for rank in self.client.workers:
            add_draft(rank)
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        self.file.write_bytes(EQUAL)
        first = await service.handle({**msg, "action": "apply", "request_id": "first"})
        self.assertEqual(first["code"], "COMMITTED", str(first)[:740])
        self.assertEqual(first["plan"]["runtime"]["capture_owners"], ["target"])
        self.file.write_bytes(EQUAL.replace(b".clone()", b".clone().clone()"))
        trial = await service.handle({**msg, "action": "trial", "request_id": "second"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:740])
        for result in (trial["evidence"], trial["evidence"]["restoration"]):
            for row in result["workers"]:
                graph = row["graph"]
                self.assertEqual(len(graph["replays"]), 4)
                self.assertEqual(set(row["recordings"]), {
                    k for k, desc in graph["descriptors"].items() if desc["owner"] == "target"})
        if light:
            from vllm_ascend_hotreload.verifier import application
            self.assertTrue(application.confirm(trial["evidence"], trial=True))
            for row in trial["evidence"]["restoration"]["verification"]["execution"]["rows"]:
                self.assertEqual(len(row["graphs"]), 4)
                self.assertEqual(len(row["capture_graphs"]), 2)
        broken = deepcopy(trial["evidence"])
        graph = broken["workers"][0]["graph"]
        key = next(k for k, desc in graph["descriptors"].items() if desc["owner"] == "draft")
        graph["replays"].pop(key)
        if light:
            self.assertFalse(application.confirm(broken, trial=True))
        else:
            self.assertFalse(ref.verified(broken, trial["plan"], "trial"))
        undo = await service.handle({"action": "rollback", "request_id": "undo"})
        self.assertEqual(undo["code"], "ROLLED_BACK", str(undo)[:500])
        self.assert_clean()

    def deploy_jit(self, startup):
        from types import ModuleType

        from tests.test_joint_revision import Kernel

        triton = ModuleType("triton")
        triton.jit = Kernel
        triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        self.stack.enter_context(patch.dict(sys.modules, triton=triton))
        self.installed.write_bytes(startup)
        self.file.write_bytes(startup)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "jit model")
        service = self.deploy("joint-graphs", shapes=(1, 2))
        # The simulated JIT retains framework ownership. Its next admission
        # checks device headroom on the shared CPU test double.
        self.modules[0].torch.npu.mem_get_info = lambda: (12 << 30, 16 << 30)
        for rank, module in zip(self.client.workers, self.modules):
            # The CPU fixture has two interpreters' worth of globals but a
            # single sys.modules. Select each actual namespace for its RPC.
            def run(action, data, run=rank.participant.run, module=module):
                sys.modules[NAME] = module
                return run(action, data)
            rank.participant.run = run
        return service

    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="light")
    async def test_light_cached_executor_proves_restored_launch(self):
        await self._cached_executor(light=True)

    async def test_cached_executor_rebuilds_and_restores_under_graph_transaction(self):
        await self._cached_executor(light=False)

    async def _cached_executor(self, *, light):
        from tests.test_joint_revision import EXECUTOR, Kernel, Program
        os.environ.pop("RSI_LIVE_MIN_FREE_MIB", None)
        self.stack.enter_context(patch.object(Kernel, "warmup", lambda self, grid: Program(self.fn), create=True))
        startup = EXECUTOR.replace("+= 1", "+= 0").encode() + BEFORE.replace(
            b"    def forward(self):", b"    def __init__(self):\n        super().__init__()\n"
            b"        self.plan = Layer()\n    def forward(self):").replace(
            b"return torch.tensor([1.0, 2.0, 3.0])",
            b"x = torch.tensor([1.0, 2.0, 3.0])\n        self.plan.forward(x)\n        return x")
        service = self.deploy_jit(startup)
        for forward in self.aliases:
            forward()
        holders = [f.__self__.plan._kernel for f in self.aliases]
        parents = [h._compiled_cache for h in holders]
        self.file.write_bytes(startup.replace(b"+= 0", b"-= 0"))
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        trial = await service.handle({**msg, "action": "trial", "request_id": "direct"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:1200])
        self.assertEqual(trial["plan"]["source"]["executor_sites"], ["model.plan.forward"])
        if light:
            from vllm_ascend_hotreload.verifier import application
            self.assertTrue(application.confirm(trial["evidence"], trial=True))
            for row in trial["evidence"]["restoration"]["verification"]["execution"]["rows"]:
                self.assertTrue(any(e["capture"] and e["site"].endswith("@executor")
                                    for e in row["proof"]["observations"]))
        else:
            self.assertTrue(ref.verified(trial["evidence"], trial["plan"], "trial"))
            for field in ("compiled_programs", "executor_specializations"):
                bad = deepcopy(trial["evidence"])
                bad["workers"][1]["active"]["stats"]["joint"].pop(field)
                self.assertFalse(ref.verified(bad, trial["plan"], "trial"))
        for h, parent in zip(holders, parents):
            self.assertIs(h._compiled_cache, parent)
        keep = await service.handle({"action": "apply", "trial_id": "direct", "request_id": "keep"})
        self.assertEqual(keep["code"], "COMMITTED", str(keep)[:900])
        self.assertEqual(keep["evidence"]["resource_budget"]["min_free_hbm_bytes"], 12 << 30)
        for rank, h, parent in zip(self.client.workers, holders, parents):
            self.assertIsNot(h._compiled_cache, parent)
            stats = rank.participant.active.stats()["joint"]
            self.assertEqual(stats["compiled_programs"], 1)
            for size in ("1", "2"):
                self.assertGreater(stats["recordings"][size]["model.plan.forward@executor"], 0)
        rollback = await service.handle({"action": "rollback", "request_id": "undo-direct"})
        self.assertEqual(rollback["code"], "ROLLED_BACK", str(rollback)[:900])
        for h, parent in zip(holders, parents):
            self.assertIs(h._compiled_cache, parent)
        self.assert_clean()

    @unittest.skipUnless(sys.platform == "linux", "private native directory")
    @patch.dict(os.environ, ASCEND_HOTRELOAD_HISTORY="multi")
    async def test_retained_graph_switches_between_jit_and_native_with_rank_evidence(self):
        from hashlib import sha256
        header = b"import triton\n@triton.jit\ndef launch(x):\n    x[0] += 0\n"
        startup = header + BEFORE.replace(b"return torch.tensor([1.0, 2.0, 3.0])",
            b"x = torch.tensor([1.0, 2.0, 3.0])\n        launch[(1,)](x)\n        return x")
        service = self.deploy_jit(startup)

        msg = {"worktree": str(self.repo), "auto_resolve": True}
        changed = startup.replace(b"+= 0", b"+= 0.0").replace(b"return x\n", b"return x.clone()\n")
        self.file.write_bytes(changed)
        first = await service.handle({**msg, "action": "apply", "request_id": "jit"})
        self.assertEqual(first["code"], "COMMITTED", str(first)[:900])
        builds = self.root / "private-images"
        service.workspace.enroll_native(builds)
        payload = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(62)
        digest = sha256(payload).hexdigest()
        receipt = json.dumps({"module": "rsi_example", "entry": "op", "kind": "example",
                              "abi": 1, "sha256": digest}).encode()
        for suffix, content in ((".so", payload), (".json", receipt)):
            path = builds / (digest + suffix)
            path.write_bytes(content)
            path.chmod(0o600)
        manifest = self.repo / "hr-ops" / "rsi_example.json"
        manifest.parent.mkdir()
        manifest.write_bytes(receipt)
        self.file.write_bytes(startup.replace(header, b"import triton\nfrom rsi_example import op as launch\n")
                              .replace(b"launch[(1,)](x)\n        return x", b"return launch(x)"))
        with patch("vllm_ascend_hotreload.live.extensions.prepare", return_value=abs):
            second = await service.handle({**msg, "action": "apply", "request_id": "native"})
        self.assertEqual(second["code"], "COMMITTED", str(second)[:900])
        manifest.unlink()
        self.file.write_bytes(changed.replace(b"+= 0.0", b"-= 0.0").replace(b"x.clone()", b"x.clone().clone()"))
        trial = await service.handle({**msg, "action": "trial", "request_id": "jit-again"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:900])
        self.assertTrue(ref.verified(trial["evidence"], trial["plan"], "trial"))
        bad = deepcopy(trial["evidence"])
        bad["restoration"]["workers"][1]["active"]["stats"]["joint"]["native"].clear()
        self.assertFalse(ref.verified(bad, trial["plan"], "trial"))
        for rid in ("undo-native", "undo-jit"):
            result = await service.handle({"action": "rollback", "request_id": rid})
            self.assertEqual(result["code"], "ROLLED_BACK", str(result)[:900])
        self.assert_clean()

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
        self.assertEqual(plan["spec"]["targets"], ["model.forward"])
        for worker in self.client.workers:
            model = worker.model_runner.model
            model.first = type(model)()
            model.second = model.first
            worker.participant.sites = sites.discover(worker.model_runner)
            self.assertEqual(set(worker.participant.sites), {"model.forward"})
        # The legacy catalogue omits both names. Discovery must add the
        # physical child once and guard its second registration on each rank.
        fresh = await service.handle(self.msg)
        self.assertEqual(fresh["code"], "PLANNED", str(fresh)[:450])
        self.assertEqual(fresh["spec"]["targets"], ["model.first.forward", "model.forward"])
        processes = fresh["source"]["definitions"][0]["processes"]
        self.assertEqual([p["model_aliases"] for p in processes if p["role"] == "worker"], [1, 1])
        retry = await service.handle({"action": "apply", "plan_id": plan["plan_id"], "request_id": "old"})
        self.assertEqual(retry["code"], "REJECTED", str(retry)[:450])
        self.assert_clean()
        self.assertEqual(self.client.calls["install"], 0)

        # Only the secondary path disappears. The canonical receiver set and
        # every function object remain unchanged, so a path-only guard would miss it.
        other = self.client.workers[1].model_runner.model
        del other.second
        drift = await service.handle({"action": "apply", "plan_id": fresh["plan_id"], "request_id": "drift"})
        self.assertEqual(drift["code"], "REJECTED", str(drift)[:450])
        self.assertIn("changed since discovery", drift["reason"])
        self.assertEqual(self.client.calls["install"], 0)
        self.assert_clean()

        other.second = other.first
        saved = [alias.__func__.__code__ for alias in self.aliases]
        for worker in self.client.workers:
            def step(index, model=worker.model_runner.model):
                hidden = model.first.forward() + model.second.forward()
                model.compute_logits((model.forward() + hidden) / 3)
            worker.step = step
        trial = await service.handle({**self.msg, "action": "trial", "request_id": "shared-both"})
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:450])
        for rank, original in zip(self.client.workers, saved, strict=True):
            model = rank.model_runner.model
            self.assertIs(model.first, model.second)
            self.assertIs(model.second.forward.__func__.__code__, original)
        for row in trial["evidence"]["workers"]:
            child, root = row["active"]["stats"]["member_calls"]
            self.assertGreater(root, 0)
            self.assertEqual(child, 2 * root)
        self.assert_clean()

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

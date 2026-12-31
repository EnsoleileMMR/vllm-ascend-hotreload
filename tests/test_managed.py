"""Process boundaries, admission, immutable plans and repeated CLI calls, without an NPU."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.managed.cli import parse, message
from vllm_ascend_hotreload.managed.controller import Controller
from vllm_ascend_hotreload.managed.ipc import call, listen
from vllm_ascend_hotreload.managed.profile import EXTENSION, profile
from vllm_ascend_hotreload.managed.serve import invocation

SPEC = {"kind": "python", "site": "runner.sample", "variant": "observe"}


class Startup(unittest.TestCase):
    def test_serve_help_does_not_require_a_native_child(self):
        import contextlib
        import io
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as exc:
            parse(["serve", "--help"])
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("-- vllm serve MODEL", stream.getvalue())
        self.assertIn("--queue-capacity", stream.getvalue())

    def test_defaults_untouched(self):
        args = ["vllm", "serve", "model", "-tp", "2", "--enable-prefix-caching"]
        cmd, env = invocation(args, "/tmp/foo", {"TASK_QUEUE_ENABLE": "1"})
        self.assertEqual(cmd, args + ["--worker-extension-cls", EXTENSION])
        self.assertNotIn("VLLM_PLUGINS", env)
        self.assertNotIn("VLLM_USE_V2_MODEL_RUNNER", env)
        self.assertEqual(env["TASK_QUEUE_ENABLE"], "1")
        self.assertNotIn("--enforce-eager", cmd)

    def test_extension_and_plugins_preserved(self):
        for extra in [["--config", "other.yml"], ["--worker-extension-cls=custom.Worker"]]:
            args = ["vllm", "serve", "model", *extra]
            cmd, env = invocation(args, "/tmp/foo", {"VLLM_PLUGINS": "other,ascend"})
            self.assertEqual(cmd, args)
            self.assertEqual(env["VLLM_PLUGINS"], "other,ascend,ascend_hotreload")

    def test_topology_restricts_adapter_only(self):
        p = NS(tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=2,
               worker_extension_cls="custom", prefill_context_parallel_size=4)
        cfg = NS(parallel_config=p, kv_transfer_config=object(), speculative_config=None,
                 lora_config=None, cache_config=NS(enable_prefix_caching=True))
        info = profile(NS(vllm_config=cfg), NS(api_server_count=2))
        self.assertEqual(info["topology"]["pcp"], 4)
        self.assertIn("needs_group_coordinator", info["restrictions"])
        self.assertIn("unverified_kv_transfer", info["restrictions"])
        self.assertIn("worker_extension_unavailable", info["restrictions"])

    def test_cli_selectors(self):
        args = ["--target", "dev", "trial", "--kind", "python", "--site", "runner.sample",
                "--variant", "observe", "--request-id", "e7", "--json"]
        self.assertEqual(message(parse(args)), {"spec": SPEC, "on_busy": "refuse",
                                                 "max_level": "L4", "request_id": "e7"})
        with self.assertRaises(ValueError):
            message(parse(["--target", "dev", "trial", "--plan", "abc", "--site", "runner.sample"]))


@unittest.skipUnless(os.name == "posix", "requires private Unix domain sockets")
class Management(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.c = Controller(self.root)
        self.snapshot = {"code": "READY", "instance": "g1", "revision": 0, "requests": 0,
                         "topology": {"tp": 2}, "features": {}, "rollback_target": None}
        self.calls = []
        self.path = self.root / "control.sock"
        await self.attach("api-1.sock", self.endpoint)
        await self.attach("control.sock", self.c.handle)

    async def attach(self, name, handler):
        server = await listen(self.root / name, handler)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)

    async def endpoint(self, msg):
        a = msg["action"]
        self.calls.append(a)
        if a == "snapshot":
            return self.snapshot.copy()
        self.assertEqual(msg["instance"], "g1")
        b = msg["body"]
        if a == "plan":
            return {"code": "OK", "plan": {**b, "levels": ["L0"], "recapture": False}}
        self.assertEqual(b["expected_epoch"], self.snapshot["revision"])
        if a != "trial":
            self.snapshot["revision"] += 1
            self.snapshot["rollback_target"] = b["request_id"] if a == "apply" else None
        return {"code": {"trial": "TRIAL_RESTORED", "apply": "COMMITTED", "rollback": "ROLLED_BACK"}[a],
                "instance": "g1", "epoch": self.snapshot["revision"], "request_id": b["request_id"],
                "baseline_restored": a == "trial"}

    async def query(self, action, **kwargs):
        return await call(self.path, {"action": action, **kwargs})

    def proven_evaluation(self):
        # This IPC double has no Workers. Supply the same proof boundary as
        # the publication tests, without accepting a bare reply in production.
        self.enterContext(patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full"))
        self.enterContext(patch("vllm_ascend_hotreload.verifier.session.publication", return_value=True))

    def evaluation(self, keep=False):
        self.proven_evaluation()
        return dict(action="evaluate", expected_revision=0, session=self.root.name, request_id="bench",
                    keep_on_success=keep, command_digest="1" * 64, spec=SPEC)

    async def test_single_publication_external_evaluation(self):
        async def evaluate(active):
            self.assertEqual(active["revision"], 1)
            self.assertEqual((await self.query("rollback", request_id="other"))["code"], "BUSY")
            self.assertEqual((await self.query("status"))["evaluation"], "bench")
            receipt = await self.query("receipt", request_id="bench")
            info = receipt["evaluation"]
            self.assertEqual(info["phase"], "measuring")
            self.assertEqual((info["base_revision"], info["candidate_revision"]), (0, 1))
            self.assertNotEqual(info["publication"], info["planned_rollback"])
            return {"exit_code": 0}
        result = await call(self.path, self.evaluation(), evaluate=evaluate)
        self.assertEqual(result["code"], "EVALUATED_RESTORED", result)
        self.assertEqual(result["evaluation"]["phase"], "restored")
        self.assertEqual(result["evaluation"]["rollback"], result["evaluation"]["planned_rollback"])
        self.assertTrue(result["baseline_restored"])
        self.assertTrue((await call(self.path, self.evaluation(), evaluate=evaluate))["replayed"])
        self.assertEqual(self.calls.count("apply"), 1)
        self.assertEqual(self.calls.count("rollback"), 1)
        self.assertNotIn("trial", self.calls)

    async def test_keep_external_only_by_explicit_choice(self):
        async def evaluate(active):
            return {"exit_code": 0}
        result = await call(self.path, self.evaluation(True), evaluate=evaluate)
        self.assertEqual(result["code"], "COMMITTED")
        self.assertNotIn("rollback", self.calls)
        self.assertEqual((await self.query("rollback", request_id="later"))["code"], "ROLLED_BACK")

    async def test_disconnected_evaluator_restores_without_client(self):
        # A one-shot caller closes its socket upon receiving the interim response.
        self.assertEqual((await call(self.path, self.evaluation(True)))["code"], "CANDIDATE_ACTIVE")
        for _ in range(100):
            result = await self.query("receipt", request_id="bench")
            if result["code"] != "IN_PROGRESS":
                break
            await asyncio.sleep(0.01)
        self.assertEqual(result["code"], "EVALUATION_FAILED", result)
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(self.calls.count("rollback"), 1)

    async def test_evaluation_does_not_undo_another_publication(self):
        async def changed(active):
            self.snapshot["rollback_target"] = "different"
            return {"exit_code": 0}
        result = await call(self.path, self.evaluation(), evaluate=changed)
        self.assertEqual(result["code"], "RECOVERY_REQUIRED")
        self.assertFalse(result["baseline_restored"])
        self.assertNotIn("rollback", self.calls)

    async def test_cli_command_sees_active_revision(self):
        self.proven_evaluation()
        import sys
        from vllm_ascend_hotreload.managed import quick
        args = quick.parse(["try", "--spec", "-", "--target", "dev", "--", sys.executable, "-c",
                            "import json,os; assert json.loads(os.environ['HR_CONTEXT'])['revision']==1"])
        args.request_id = "cli"
        with patch("vllm_ascend_hotreload.managed.cli.directory", return_value=self.root), \
                patch("vllm_ascend_hotreload.managed.ipc.directory", return_value=self.root), \
                patch.object(quick, "read_spec", return_value={
                    "code": [{"kind": "python", "target": "runner.sample", "source": "observe"}]}):
            reply = await quick.execute(args)
        self.assertEqual(reply["code"], "EVALUATED_RESTORED", reply)
        self.assertEqual(reply["experiment"]["performance"], "EXTERNAL_UNVERIFIED")

    async def test_failed_external_never_keeps(self):
        async def fail(active):
            return {"exit_code": 2}
        result = await call(self.path, self.evaluation(True), evaluate=fail)
        self.assertEqual(result["code"], "EVALUATION_FAILED")
        self.assertTrue(result["baseline_restored"])
        self.assertEqual(result["evaluation"]["exit_code"], 2)

    async def test_native_enrollment_hash_abi_and_recheck_before_commit(self):
        from hashlib import sha256
        from tests.test_worktree import new_checkout, Owner
        from vllm_ascend_hotreload.live import approved
        from vllm_ascend_hotreload.managed.source import Workspace
        root, repo, _, _ = new_checkout(self, Owner)
        env = {}
        self.c.workspace = Workspace(repo, self.root, env)
        site = "qwen4.hc_combine_final"
        # Only signed bytes are tested here. No native loading or execution.
        data = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(46)
        sha = sha256(data).hexdigest()
        desired = {"kernels": [{"site": site, "abi": "hc512", "package": sha}]}
        self.assertEqual((await self.query("plan", desired=desired))["code"], "NATIVE_NOT_ENROLLED")
        builds = root / "build"
        self.c.workspace.enroll_native(builds)
        library = builds / (sha + ".so")
        self.assertEqual((await self.query("plan", desired=desired))["code"], "INVALID_NATIVE_ARTIFACT")
        library.write_bytes(data)
        library.chmod(0o600)
        for changes in ({"abi": "bad"}, {"abi": []}, {"site": "model.forward"}, {"package": "hc512"}):
            candidate = {"kernels": [{**desired["kernels"][0], **changes}]}
            self.assertEqual((await self.query("plan", desired=candidate))["code"], "INVALID_NATIVE_ARTIFACT")
        self.assertNotIn("plan", self.calls)
        result = await self.query("trial", desired=desired, request_id="native-trial")
        self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:300])
        self.assertEqual(result["plan"]["source"]["sha256"], sha)
        with patch.dict(os.environ, env):
            self.assertEqual(approved.resolve("native", site, sha).payload, data)
            with self.assertRaises(ValueError):
                approved.resolve("native", "model.forward", sha)
        library.write_bytes(data + b"modified")
        refusal = await self.query("apply", trial_id="native-trial", request_id="wrong")
        self.assertEqual(refusal["code"], "ARTIFACT_MISMATCH")
        self.assertNotIn("apply", self.calls)
        library.write_bytes(data)
        applied = await self.query("apply", trial_id="native-trial", request_id="keep")
        self.assertEqual(applied["code"], "COMMITTED")
        library.unlink()
        restored = await self.query("rollback", request_id="undo")
        self.assertEqual(restored["code"], "ROLLED_BACK")
        self.assertEqual(restored["restored_revision"], 0)

    async def test_native_build_directory_rejects_aliases_and_bad_permissions(self):
        from tests.test_worktree import new_checkout, Owner
        from vllm_ascend_hotreload.managed.source import Workspace
        root, repo, _, _ = new_checkout(self, Owner)
        self.c.workspace = Workspace(repo, self.root, {})
        builds = root / "private"
        builds.mkdir(mode=0o700)
        with self.assertRaises(ValueError):
            self.c.workspace.enroll_native(repo / "native")
        builds.chmod(0o755)
        with self.assertRaises(ValueError):
            self.c.workspace.enroll_native(builds)
        builds.chmod(0o700)
        link = root / "alias"
        link.symlink_to(builds, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.c.workspace.enroll_native(link)
        self.c.workspace.enroll_native(builds)
        sha = "a"*64
        desired = {"kernels": [{"site": "qwen4.hc_combine_final", "abi": "hc256", "package": sha}]}
        (builds / (sha + ".so")).symlink_to(repo / ".git" / "HEAD")
        self.assertEqual((await self.query("plan", desired=desired))["code"], "INVALID_NATIVE_ARTIFACT")
        self.assertNotIn("plan", self.calls)

    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full")
    async def test_jit_trial_cannot_publish_after_a_second_edit(self):
        # This test isolates the immutable source plan from Worker execution.
        self.enterContext(patch("vllm_ascend_hotreload.verifier.session.publication", return_value=True))
        from tests.test_restart_equivalence import git
        from tests.test_workspace_triton import BASE
        from vllm_ascend_hotreload.managed.source import Workspace
        repo = self.root / "edits"
        src = repo / "vllm_ascend" / "kernel.py"
        src.parent.mkdir(parents=True)
        src.write_text(BASE)
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "baseline")
        self.c.workspace = Workspace(repo, self.root, {})
        old_request = self.c.request

        async def rpc(path, state, action, body):
            if action == "source_targets":
                return {"code": "OK", "matches": ["qwen4.hc_combine_final"]}
            return await old_request(path, state, action, body)

        self.c.request = rpc
        src.write_text(BASE.replace("'first'", "'version1'"))
        trial = await self.query("trial", worktree=str(repo), auto_resolve=True, request_id="jit1")
        self.assertEqual(trial["code"], "TRIAL_RESTORED", str(trial)[:450])
        src.write_text(BASE.replace("'first'", "'version2'"))
        refused = await self.query("apply", trial_id="jit1", request_id="jit-stale")
        self.assertEqual(refused["code"], "STALE_WORKSPACE")
        self.assertNotIn("apply", self.calls)
        src.write_text(BASE.replace("'first'", "'version1'"))
        applied = await self.query("apply", trial_id="jit1", request_id="jit-matched")
        self.assertEqual(applied["code"], "COMMITTED", str(applied)[:450])

    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="light")
    async def test_light_refuses_an_ack_only_endpoint(self):
        trial = await self.query("trial", spec=SPEC, request_id="empty")
        self.assertEqual(trial["code"], "RECOVERY_REQUIRED")
        self.assertNotIn("baseline_restored", trial)
        self.assertEqual((await self.query("status"))["code"], "RECOVERY_REQUIRED")

    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full")
    async def test_full_refuses_an_ack_only_endpoint(self):
        trial = await self.query("trial", spec=SPEC, request_id="empty")
        self.assertEqual(trial["code"], "RECOVERY_REQUIRED")
        self.assertNotIn("baseline_restored", trial)
        self.assertEqual((await self.query("status"))["code"], "RECOVERY_REQUIRED")

    # The protocol-only fake above intentionally has no execution window.
    @patch.dict(os.environ, ASCEND_HOTRELOAD_VERIFICATION="full")
    async def test_plan_trial_apply_rollback(self):
        self.enterContext(patch("vllm_ascend_hotreload.verifier.session.publication", return_value=True))
        plan = await self.query("plan", spec=SPEC)
        self.assertEqual(plan["modify"], ["worker:0", "worker:1"])
        trial = await self.query("trial", plan_id=plan["plan_id"], request_id="one")
        self.assertEqual(trial["revision"], 0)
        self.assertTrue(trial["baseline_restored"])
        self.assertEqual(trial, await self.query("receipt", request_id="one"))
        replay = await self.query("trial", plan_id=plan["plan_id"], request_id="one")
        self.assertTrue(replay["replayed"])
        conflict = await self.query("trial", spec=SPEC, request_id="one")
        self.assertEqual(conflict["code"], "REQUEST_CONFLICT")
        self.assertEqual(self.calls.count("trial"), 1)
        blocked = await self.query("apply", trial_id="one", request_id="unverified", require_gain=True)
        self.assertEqual(blocked["code"], "GAIN_NOT_PROVEN")
        self.assertNotIn("apply", self.calls)
        applied = await self.query("apply", trial_id="one", request_id="two")
        self.assertEqual(applied["revision"], 1)
        stale = await self.query("trial", plan_id=plan["plan_id"], request_id="three")
        self.assertEqual(stale["code"], "STALE_PLAN")
        undone = await self.query("rollback", to=0, request_id="four")
        self.assertEqual(undone["revision"], 2)
        self.assertEqual((await self.query("status"))["revision"], 2)
        self.assertEqual((await self.query("status"))["transactions_started"], 3)

    async def test_unavailable_settings_reported_without_touching_engine(self):
        self.snapshot["startup_settings"] = {"max_model_len": 4096}
        self.snapshot["topology"].update(tp=2, dp=1)
        snapshot = (await self.query("status"))["spec"]
        self.assertEqual((await self.query("plan", desired=snapshot))["code"], "NOOP")
        r = await self.query("apply", request_id="mixed", desired={"settings": {
            "max_num_seqs": 1, "max_model_len": 8192, "data_parallel_size": 4}})
        self.assertEqual(r["code"], "REQUIRES_L6")
        self.assertEqual([s["code"] for s in r["blocked_settings"]], ["REQUIRES_L6", "REQUIRES_L5"])
        self.assertEqual((await self.query("status"))["transactions_started"], 0)
        self.assertNotIn("apply", self.calls)

    async def test_no_accidental_subgroup_update(self):
        await self.attach("api-2.sock", self.endpoint)
        result = await self.query("apply", spec=SPEC, request_id="one")
        self.assertEqual(result["code"], "UNSUPPORTED")
        self.assertNotIn("apply", self.calls)

    async def test_default_refusal(self):
        self.snapshot["requests"] = 2
        result = await self.query("trial", spec=SPEC, request_id="one")
        self.assertEqual(result["code"], "BUSY")
        self.assertNotIn("trial", self.calls)

    async def test_ack_loss_blocks_writes(self):
        original = self.c.request

        async def drop(path, state, action, body):
            if action == "trial":
                raise asyncio.TimeoutError()
            return await original(path, state, action, body)

        with patch.object(self.c, "request", drop):
            r = await self.query("trial", spec=SPEC, request_id="lost")
        self.assertEqual(r["code"], "RECOVERY_REQUIRED")
        self.assertEqual((await self.query("status"))["pending_recovery"], "lost")
        self.assertEqual((await self.query("receipt", request_id="lost"))["code"], "RECOVERY_REQUIRED")
        self.assertEqual((await self.query("trial", spec=SPEC, request_id="lost"))["code"], "RECOVERY_REQUIRED")
        self.assertEqual((await self.query("apply", spec=SPEC, request_id="a"))["code"], "RECOVERY_REQUIRED")

    async def test_noop_is_still_an_idempotent_write_request(self):
        self.snapshot["startup_limits"] = {"max_num_active_reqs": 8}
        same = {"settings": {"max_num_seqs": 8}}
        result = await self.query("apply", request_id="unchanged", desired=same)
        self.assertEqual(result["code"], "NOOP")
        self.assertEqual(await self.query("receipt", request_id="unchanged"), result)
        self.snapshot.update(revision=1, startup_limits={"max_num_active_reqs": 4})
        replay = await self.query("apply", request_id="unchanged", desired=same)
        self.assertEqual(replay, {**result, "replayed": True})
        self.assertEqual((await self.query("apply", request_id="unchanged", spec=SPEC))["code"], "REQUEST_CONFLICT")
        self.assertNotIn("apply", self.calls)
        self.assertEqual((await self.query("status"))["transactions_started"], 0)

    async def test_ambiguous_envelopes_never_dispatch(self):
        for extra in ({"require_gain": 0}, {"site": "runner.sample"}, {"verify": {}}, {"max_levle": "L1"}):
            result = await self.query("apply", request_id="bad", spec=SPEC, **extra)
            self.assertEqual(result["code"], "INVALID_FIELDS")
        self.assertEqual((await self.query("sites", selector={"prefix": []}))["code"], "INVALID_SELECTOR")
        self.assertEqual((await self.query("rollback", request_id="bad", to=False))["code"], "INVALID_FIELDS")
        self.assertFalse(self.calls)

    async def test_ambiguous_wire_json_is_refused(self):
        for payload in (b'{"action":"status","action":"apply"}', b'{"action":"plan","desired":1e500}',
                        b'{"action":"plan","desired":NaN}'):
            reader, writer = await asyncio.open_unix_connection(str(self.path))
            writer.write(payload + b"\n")
            self.assertIn(b'"INVALID_REQUEST"', await reader.readline())
            writer.close()
            await writer.wait_closed()
        self.assertFalse(self.calls)

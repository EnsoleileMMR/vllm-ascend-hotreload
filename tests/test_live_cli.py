"""Protocol tests for the loopback management CLI. No process or device is started."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from vllm_ascend_hotreload import live_cli


SECRET = "test-management-token" * 2
INSTANCE = "f" * 32
READY = dict(instance=INSTANCE, epoch=5, code="READY", rollback_target="last-write")
SPEC = ["--kind", "python", "--site", "runner.sample", "--variant", "observe"]


def reply(status, data):
    response = MagicMock(status=status)
    response.read.return_value = json.dumps(data).encode()
    return response


class LiveCLI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "live-secret.key"
        self.path.write_text(SECRET + "\n", encoding="utf-8")
        self.path.chmod(0o600)
        stub = patch.object(live_cli, "HTTPConnection")
        self.dial = stub.start()
        self.addCleanup(stub.stop)
        self.conn = self.dial.return_value

    def invoke(self, *arguments, url="http://127.0.0.1:22147", ok=True):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = live_cli.main(["--url", url, "--token-file", str(self.path), *arguments])
        output = out.getvalue() + err.getvalue()
        self.assertNotIn(SECRET, output)
        self.assertNotIn(self.path.name, output)
        self.assertEqual(code == 0, ok, output)
        return json.loads(output)

    def body(self):
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args[0], "POST")
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/json")
        return json.loads(kwargs["body"])

    def test_numeric_loopback_only_no_environment_proxy(self):
        self.conn.getresponse.return_value = reply(200, READY)
        with patch.dict(os.environ, {"HTTP_PROXY": "http://proxy.invalid:9876"}):
            self.assertEqual(self.invoke("status"), READY)
        self.dial.assert_called_once_with("127.0.0.1", 22147, timeout=600)
        self.conn.request.assert_called_once_with(
            "GET", "/v1/rsi/status", body=None, headers={"Authorization": "Bearer " + SECRET})
        self.assertEqual(self.invoke("status", url="http://[::1]:9910/v1/rsi/"), READY)
        self.dial.assert_called_with("::1", 9910, timeout=600)
        for url in ("http://localhost:80", "http://127.0.0.1:0", "http://127.0.0.1:77777",
                    "http://127.0.0.1:80@other", "http://[::1]:80?x=1", "http://10.1.1.1:80",
                    "http://127.0.0.1:80/../../foo", "http://127.0.0.1:80#frag", "file:///tmp/secret"):
            self.invoke("status", url=url, ok=False)
        self.assertEqual(self.dial.call_count, 2)

    def test_sites_receipt_and_plan(self):
        self.conn.getresponse.return_value = reply(200, {"ranks": []})
        self.invoke("sites", "--prefix", "model.layers.87.")
        self.assertEqual(self.conn.request.call_args.args, ("GET", "/v1/rsi/sites?prefix=model.layers.87."))
        self.conn.getresponse.return_value = reply(200, {"request_id": "trial.1"})
        self.invoke("receipt", "--request-id", "trial.1")
        self.assertEqual(self.conn.request.call_args.args, ("GET", "/v1/rsi/receipt?request_id=trial.1"))
        self.conn.getresponse.return_value = reply(200, {"plan": {}})
        for kind, site, variant in (("python", "runner.sample", "observe"),
                                    ("native", "model.backbone.layers.78.mlp.forward", "copy_small"),
                                    ("python", "model.forward", "clone"),
                                    ("triton", "gdn.fused_gating", "rows16")):
            self.invoke("plan", "--kind", kind, "--site", site, "--variant", variant)
            self.assertEqual(self.body(), dict(kind=kind, site=site, variant=variant))
        self.invoke("plan", "--kind", "scheduler", "--max-num-active-reqs", "3",
                    "--max-num-scheduled-tokens", "96")
        self.assertEqual(self.body(), {"kind": "scheduler", "limits": {
            "max_num_active_reqs": 3, "max_num_scheduled_tokens": 96}})

    def test_unknown_code_paths_disallowed(self):
        for bad in (["sites", "--prefix", "../foo"], ["apply", *SPEC, "--source", "print(1)"],
                    ["apply", *SPEC, "--path", "evil.py"], ["apply", *SPEC, "--reject-rank", "1"],
                    ["apply", *SPEC, "--request-id", "foo/bar"], ["plan", *SPEC, "--max-num-active-reqs", "3"],
                    ["plan", "--kind", "native", "--site", "model.forward", "--variant", "/tmp/custom.so"],
                    ["plan", "--kind", "python", "--site", "model.foo().forward", "--variant", "observe"],
                    ["plan", "--kind", "python", "--site", "model.forward", "--variant", "zero_test"],
                    ["plan", "--kind", "triton", "--site", "foreign.kernel", "--variant", "custom"],
                    ["plan", "--kind", "scheduler"], ["plan", "--kind", "scheduler", "--max-num-active-reqs", "0"],
                    ["status", "--token", SECRET]):
            self.invoke(*bad, ok=False)
        self.dial.assert_not_called()

    def test_status_defaults_and_idempotent_replay(self):
        receipt = dict(code="COMMITTED", request_id="first", expected_epoch=5, epoch=6, instance=INSTANCE)
        self.conn.getresponse.side_effect = [
            reply(404, {"code": "UNKNOWN_REQUEST"}), reply(200, READY), reply(200, receipt),
            reply(200, receipt), reply(200, {**receipt, "replayed": True}),
            reply(200, receipt), reply(409, {"code": "REJECTED", "reason": "request ID conflict"}),
        ]
        self.invoke("apply", *SPEC, "--request-id", "first")
        payload = self.body()
        self.assertEqual(payload, dict(instance=INSTANCE, expected_epoch=5, request_id="first",
                                       kind="python", site="runner.sample", variant="observe"))
        replay = self.invoke("apply", *SPEC, "--request-id", "first")
        self.assertTrue(replay["replayed"])
        self.assertEqual(payload, self.body())
        self.invoke("apply", "--kind", "scheduler", "--max-num-active-reqs", "2",
                    "--request-id", "first", ok=False)
        self.assertEqual(self.body()["limits"], {"max_num_active_reqs": 2})
        self.assertEqual(self.body()["expected_epoch"], 5)

    def test_rollback_auto_target_and_explicit_preconditions(self):
        receipt = dict(code="ROLLED_BACK", request_id="undo", instance=INSTANCE, expected_epoch=5,
                       target_request_id="last-write", epoch=6)
        self.conn.getresponse.side_effect = [
            reply(404, {"code": "UNKNOWN_REQUEST"}), reply(200, READY), reply(200, receipt),
            reply(200, receipt), reply(200, {**receipt, "replayed": True}),
            reply(409, {"code": "REJECTED"}), reply(200, {**READY, "rollback_target": None}),
        ]
        self.invoke("rollback", "--request-id", "undo")
        payload = self.body()
        self.assertEqual(payload, dict(instance=INSTANCE, request_id="undo", expected_epoch=5,
                                       target_request_id="last-write"))
        self.invoke("rollback", "--request-id", "undo")
        self.assertEqual(payload, self.body())
        self.invoke("rollback", "--request-id", "undo2", "--instance", INSTANCE, "--expected-epoch", "2",
                    "--target-request-id", "specific", ok=False)
        self.assertEqual(self.body(), dict(instance=INSTANCE, request_id="undo2", expected_epoch=2,
                                           target_request_id="specific"))
        self.invoke("rollback", ok=False)
        self.assertEqual(self.conn.request.call_args.args, ("GET", "/v1/rsi/status"))

    def test_unconfirmed_write_has_retry_details_without_token(self):
        self.conn.getresponse.side_effect = [reply(200, READY), TimeoutError(f"{SECRET} {self.path}")]
        error = self.invoke("apply", *SPEC, ok=False)
        self.assertEqual(error["request_id"], self.body()["request_id"])
        self.assertEqual(error["expected_epoch"], 5)
        self.assertEqual(self.conn.request.call_count, 2)
        self.assertEqual(self.conn.close.call_count, 2)

    def test_refusals_and_no_redirect(self):
        for status in (302, 401, 403, 409, 503):
            self.conn.getresponse.return_value = reply(status, {"code": "ERROR", "reason": f"{self.path} {SECRET}"})
            self.invoke("status", ok=False)
        self.assertEqual(self.dial.call_count, 5)
        self.conn.getresponse.return_value = reply(200, {"data": [SECRET, {"error": f"path={self.path}"}]})
        result = self.invoke("status")
        self.assertEqual(result["data"], ["[redacted]", {"error": "[redacted]"}])

    def test_mismatched_success_receipt_is_not_success(self):
        self.conn.getresponse.return_value = reply(200, dict(code="COMMITTED", request_id="wrong",
                                                           instance=INSTANCE, epoch=8))
        self.invoke("apply", *SPEC, "--instance", INSTANCE, "--request-id", "right", "--expected-epoch", "7",
                    ok=False)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_token_validation(self):
        for value in ("short", SECRET + " " + SECRET, "a" * 260):
            self.path.write_text(value, encoding="utf-8")
            self.invoke("status", ok=False)
        self.path.unlink()
        self.invoke("status", ok=False)
        self.dial.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_untrusted_token_file_rejected(self):
        self.path.chmod(0o640)
        self.invoke("status", ok=False)
        self.path.chmod(0o600)
        alias = self.path.with_suffix(".alias")
        alias.symlink_to(self.path)
        self.path = alias
        self.invoke("status", ok=False)
        self.dial.assert_not_called()

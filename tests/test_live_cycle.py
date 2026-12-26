"""HTTP acknowledgement loss must not create a second candidate."""

from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.live_cycle import Suite


class ReceiptRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.client = Mock()
        self.state = dict(instance="inside", epoch=7)
        with patch("benchmarks.live_cycle._Client", return_value=self.client):
            self.suite = Suite(SimpleNamespace(output=Path(tmp.name) / "case", timeout=2))

    def test_disconnected_commit_uses_only_the_matching_receipt(self):
        def serve(action, body):
            if action == "apply":
                self.body = body
                raise IncompleteRead(b"")
            self.assertEqual(action, "receipt")
            self.assertEqual(body, {"request_id": self.body["request_id"]})
            return 200, dict(self.body, code="COMMITTED", epoch=8)

        self.client.call.side_effect = serve
        self.suite.write("apply", self.state, {"kind": "python"})
        self.assertEqual(self.client.call.call_count, 2)
        record = json.loads((self.suite.root / "requests.jsonl").read_text())
        self.assertEqual(record, {"action": "apply", "body": self.body})

    def test_unconfirmed_apply_never_reposted(self):
        self.client.call.side_effect = [TimeoutError(), (404, {"code": "UNKNOWN_REQUEST"})]
        with self.assertRaisesRegex(RuntimeError, "unconfirmed write"):
            self.suite.write("apply", self.state, {})
        self.assertEqual(self.client.call.call_count, 2)

    def test_rollback_retry_preserves_guards(self):
        def serve(action, body):
            if action == "receipt":
                return 404, {"code": "UNKNOWN_REQUEST"}
            if self.client.call.call_count == 1:
                raise ConnectionError()
            self.assertEqual(body, self.client.call.call_args_list[0].args[1])
            return 200, dict(body, code="ROLLED_BACK", epoch=8)

        self.client.call.side_effect = serve
        self.suite.write("rollback", self.state, {"target_request_id": "candidate"})
        self.assertEqual(self.client.call.call_count, 3)

    def test_wrong_target_is_not_recovery(self):
        self.client.call.side_effect = lambda action, body: (
            200, dict(body, code="ROLLED_BACK", epoch=8, target_request_id="other"))
        with self.assertRaisesRegex(ValueError, "rollback did not commit"):
            self.suite.write("rollback", self.state, {"target_request_id": "candidate"})

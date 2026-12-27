"""The case catalog is checked against immutable objects, never the collector's checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.pin_history import inspect_case
from tests.test_restart_equivalence import BASE, NEXT, PATH, git
from vllm_ascend_hotreload.managed.restart import File, Snapshot


class HistoricalSnapshots(TestCase):
    def test_validate_tree_and_derive_delta_without_checkout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            git(root, "init", "-q")
            src = root / PATH
            src.parent.mkdir()
            src.write_bytes(BASE.encode())
            git(root, "add", ".")
            git(root, "commit", "-qm", "base")

            def oid(name):
                return git(root, "rev-parse", name).stdout.decode().strip()

            case = dict(id="replay", files=[PATH, "release_notes/n.md"], base=oid("HEAD"))
            tree = oid("HEAD^{tree}")
            src.write_bytes(NEXT.encode())
            note = root / "release_notes/n.md"
            note.parent.mkdir()
            note.write_bytes(b"verified change")
            git(root, "add", ".")
            git(root, "commit", "-qm", "target")
            case["target"] = oid("HEAD")
            snapshot = Snapshot(tree, (File("release_notes/n.md", b"", note.read_bytes(), "add"),
                                       File(PATH, BASE.encode(), NEXT.encode())))
            src.write_bytes(b"uncommitted")
            result = inspect_case(root, case)
            self.assertEqual(result["manifest"], snapshot.report())
            self.assertEqual(result["tier"], "static")
            self.assertEqual(result["target_tree"], oid("HEAD^{tree}"))
            self.assertEqual(len(result["entries"]), 2)
            self.assertEqual(src.read_bytes(), b"uncommitted")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                inspect_case(root, {**case, "target_snapshot": "0" * 64})
            with self.assertRaisesRegex(ValueError, "inventory"):
                inspect_case(root, {**case, "files": [PATH]})
            with self.assertRaisesRegex(ValueError, "first parent"):
                inspect_case(root, {**case, "base": case["target"]})
            with self.assertRaisesRegex(ValueError, "full commit"):
                inspect_case(root, {**case, "target": "HEAD"})

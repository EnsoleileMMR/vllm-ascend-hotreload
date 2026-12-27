"""Creating an optional source baseline cannot modify the live installation."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live_cli import main
from vllm_ascend_hotreload.managed.checkout import initialize


@unittest.skipUnless(shutil.which("git"), "requires Git")
class Snapshot(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.dest = self.root / "edit"
        self.src = self.root / "wheel" / "vllm_ascend"
        (self.src / "worker").mkdir(parents=True)
        (self.src / "__init__.py").write_text("raise AssertionError('must not import')\n", encoding="utf8")
        (self.src / "worker" / "run.py").write_bytes(b"def run():\n    return 1\n")
        (self.src / "worker" / "binary.so").write_bytes(b"not source")
        (self.src / "data.txt").write_text("ignore", encoding="utf8")
        (self.src / "__pycache__").mkdir()
        (self.src / "__pycache__" / "hidden.py").touch()
        f = patch("vllm_ascend_hotreload.managed.checkout.find_spec",
                  return_value=SimpleNamespace(submodule_search_locations=[str(self.src)]))
        self.lookup = f.start()
        self.addCleanup(f.stop)

    def test_git_baseline_is_separate_and_identical(self):
        stdout = io.StringIO()
        with patch.dict(os.environ, GIT_DIR=str(self.root / "other")), contextlib.redirect_stdout(stdout):
            code = main(["init-workspace", "--dest", str(self.dest), "--json"])
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["code"], "WORKSPACE_READY")
        self.assertEqual(report["packages"]["vllm_ascend"]["files"], 2)
        self.assertFalse((self.root / "other").exists())
        self.assertFalse((self.src / ".git").exists())
        self.assertFalse((self.dest / "vllm_ascend" / "worker" / "binary.so").exists())
        self.assertFalse((self.dest / "vllm_ascend" / "data.txt").exists())

        def git(*args):
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            return subprocess.check_output(["git", "-C", str(self.dest), *args], env=env).decode().strip()
        self.assertEqual(git("rev-parse", "HEAD"), report["base_commit"])
        self.assertEqual(git("status", "--porcelain"), "")
        self.assertEqual(git("remote"), "")
        f = self.dest / "vllm_ascend" / "worker" / "run.py"
        f.write_text("def run():\n    return 2\n", encoding="utf8")
        self.assertIn("run.py", git("diff", "--name-only", "HEAD"))
        self.assertIn("return 1", (self.src / "worker" / "run.py").read_text())
        with self.assertRaises(ValueError):
            initialize(self.dest)
        self.assertIn("return 2", f.read_text())

    def test_invalid_source_destination_and_failed_git_do_not_publish(self):
        for target, packages in ((self.src / "new", ["vllm_ascend"]), (self.dest, ["not_a_package"])):
            with self.assertRaises(ValueError):
                initialize(target, packages)
            self.assertFalse(target.exists())
        with patch("subprocess.run", side_effect=FileNotFoundError()):
            with self.assertRaisesRegex(ValueError, "git init failed"):
                initialize(self.dest)
        self.assertFalse(self.dest.exists())
        self.lookup.return_value = None
        with self.assertRaises(ValueError):
            initialize(self.dest)
        self.assertFalse(self.dest.exists())

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_links_outside_the_package_are_not_copied(self):
        extra = self.root / "extra"
        extra.mkdir()
        (extra / "extra.py").touch()
        (self.src / "linked.py").symlink_to(extra / "extra.py")
        (self.src / "linked_dir").symlink_to(extra)
        details = initialize(self.dest, ["vllm", "vllm_ascend"])["packages"]
        for name in ("vllm", "vllm_ascend"):
            self.assertEqual(details[name]["skipped"], 1)
            self.assertEqual(details[name]["files"], 2)
            self.assertFalse((self.dest / name / "linked.py").exists())
            self.assertFalse((self.dest / name / "linked_dir").exists())

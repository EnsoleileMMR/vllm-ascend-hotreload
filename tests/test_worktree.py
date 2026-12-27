"""Tests of the development trust boundary. No imports from the candidate checkout."""
import inspect
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import textwrap
import unittest

from vllm_ascend_hotreload.live import approved
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import Workspace, analyze, method_factory, matches

_OFFSET = 4


class Owner:
    def compute(self, x, bias=2, *, scale=3):
        return self.value + x * scale + bias + _OFFSET


class Multiline:
    def sample(self, value):
        """Keep the original indentation
        of the second line of the docstring."""
        return """result =
        """ + str(value)


class Child(Owner):
    def __init__(self):
        self.value = 11
        self.__extra = 7

    def compute(self, x):
        return super().compute(x) + self.__extra

    @staticmethod
    def normalize(x, scale=1):
        return x * scale


def new_checkout(test, owner):
    # Long Windows sandbox temp prefixes can exceed MAX_PATH for digest names.
    tmp = TemporaryDirectory(dir=Path.cwd() if os.name == "nt" else None)
    test.addCleanup(tmp.cleanup)
    root = Path(tmp.name).resolve()
    repo = root / "checkout"
    repo.mkdir()
    path = repo / (owner.__module__.replace(".", "/") + ".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    original = textwrap.dedent(inspect.getsource(owner))
    path.write_text(original, encoding="utf8")

    def git(*args):
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgSign=false",
                        *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "starting source")
    return root, repo, path, original


class Edits(unittest.TestCase):
    def setUp(self):
        self.before = textwrap.dedent(inspect.getsource(Owner))
        self.after = self.before.replace("x * scale", "(x + 7) * scale")
        self.path = Owner.__module__.replace(".", "/") + ".py"

    def test_direct_method_uses_live_globals_receiver_and_defaults(self):
        edit = analyze(self.path, self.before, self.after)
        owner = Owner()
        owner.value = 15
        self.assertTrue(matches(owner.compute, edit.identity()))
        self.assertFalse(matches(owner.compute, edit.identity(), Path(__file__).parent))
        prepared = method_factory(edit.identity(), edit.source)(owner.compute)
        self.assertEqual(prepared(owner.compute, 5), owner.compute(12))
        self.assertEqual(prepared(owner.compute, 5, bias=19, scale=10), owner.compute(12, 19, scale=10))
        self.assertEqual(owner.compute(5), 36)
        with self.assertRaises(RuntimeError):
            prepared(Owner().compute, 5)

    def test_literal_indentation_is_part_of_installed_identity(self):
        sample = Multiline().sample
        src = inspect.getsource(Multiline)
        edit = analyze(self.path, src, src.replace("str(value)", "str(value + 5)"))
        self.assertTrue(matches(sample, edit.identity()))
        changed = method_factory(edit.identity(), edit.source)(sample)
        self.assertEqual(changed(sample, 3), "result =\n        8")
        altered = src.replace("        of the second", "    of the second")
        mismatch = analyze(self.path, altered, altered.replace("str(value)", "str(value + 5)"))
        self.assertFalse(matches(sample, mismatch.identity()))

    def test_reuse_live_class_cell_and_private_names(self):
        text = textwrap.dedent(inspect.getsource(Child))
        edit = analyze(self.path, text, text.replace("+ self.__extra", "+ self.__extra * 2"))
        child = Child()
        prepared = method_factory(edit.identity(), edit.source)(child.compute)
        self.assertEqual(prepared(child.compute, 5), child.compute(5) + 7)
        self.assertEqual(child.compute(5), 39)
        with self.assertRaises(Rejected):
            analyze(self.path, text, text.replace("super()", "self"))

    def test_staticmethod_preserves_original_calling_convention(self):
        text = textwrap.dedent(inspect.getsource(Child))
        edit = analyze(self.path, text, text.replace("return x * scale", "return (x + 1) * scale"))
        child = Child()
        prepared = method_factory(edit.identity(), edit.source)(child.normalize)
        self.assertEqual(prepared(child.normalize, 5), 6)
        self.assertEqual(prepared(Child.normalize, 5, scale=4), 24)
        self.assertEqual(Child.normalize(5, scale=4), 20)
        with self.assertRaises(RuntimeError):
            prepared(child.compute, 5)

    def test_no_module_initialization_or_partial_updates(self):
        for source, code in [
            (self.after + "\nraise RuntimeError()", "STRUCTURAL_CHANGE"),
            (self.before.replace("bias=2", "bias=3"), "STRUCTURAL_CHANGE"),
            (self.before.replace("return self.value", "return super().value"), "UNSUPPORTED_METHOD"),
            (self.before.replace("return", "yield"), "UNSUPPORTED_METHOD"),
            (self.before + "\n(", "INVALID_SOURCE"),
        ]:
            with self.subTest(code=code), self.assertRaises(Rejected) as context:
                analyze(self.path, self.before, source)
            self.assertEqual(context.exception.code, code)
        self.assertIsNone(analyze(self.path, self.before, self.before + "\n# changes comments only\n"))
        with self.assertRaises(Rejected) as error:
            analyze("csrc/kernel.cpp", "a", "b")
        self.assertEqual(error.exception.code, "NATIVE_PACKAGE_REQUIRED")

    def test_only_enrolled_git_checkout_and_frozen_payload(self):
        root, repo, path, before = new_checkout(self, Owner)
        env = {}
        workspace = Workspace(repo, root, env)
        self.assertIsNone(workspace.scan(str(repo)))
        with self.assertRaises(Rejected):
            workspace.scan(str(root))
        path.write_text(self.after, encoding="utf8")
        edit = workspace.scan(str(repo))
        digest = workspace.publish(edit, "runner.sample")
        path.write_text(self.before, encoding="utf8")
        # Restoring the entire environment drops unrelated empty Git
        # configuration values on Windows. Only edit the enrollment keys.
        for key, value in env.items():
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                self.addCleanup(os.environ.pop, key, None)
            os.environ[key] = value
        grant = approved.resolve("python", "runner.sample", digest)
        self.assertEqual(grant.payload, edit.payload())
        with self.assertRaises(ValueError):
            approved.resolve("python", "model.forward", digest)
        self.assertIsNone(workspace.scan(str(repo)))
        self.assertEqual(list((root / "approved").glob("*key*")), [])
        self.assertEqual(workspace.publish(edit, "runner.sample"), digest)
        path.write_text(self.after, encoding="utf8")
        (repo / "new.py").write_text("raise RuntimeError()", encoding="utf8")
        with self.assertRaises(Rejected) as exc:
            workspace.scan(str(repo))
        self.assertEqual(exc.exception.code, "MULTIPLE_EDITS")

    def test_cannot_replace_existing_trust_configuration(self):
        root, repo, _, _ = new_checkout(self, Owner)
        with self.assertRaises(ValueError):
            Workspace(repo, root, {"RSI_LIVE_STORE": "operator-store"})

    def test_explicit_file_selection_excludes_unrelated_edits(self):
        root, repo, path, _ = new_checkout(self, Owner)
        workspace = Workspace(repo, root, {})
        path.write_text(self.after, encoding="utf8")
        only = workspace.scan(str(repo))
        (repo / "notes.md").write_text("out of scope", encoding="utf8")
        (repo / "test.py").write_text("raise RuntimeError()", encoding="utf8")
        with self.assertRaises(Rejected) as exc:
            workspace.scan(str(repo))
        self.assertEqual(exc.exception.code, "MULTIPLE_EDITS")
        selected = workspace.scan(str(repo), self.path)
        self.assertEqual(selected.summary()["excluded_files"], 2)
        self.assertEqual(selected.summary()["scope"], "selected_file")
        self.assertEqual(only.payload(), selected.payload())
        self.assertNotIn("excluded_files", only.summary())
        path.write_text(self.after + "\nraise ValueError()\n", encoding="utf8")
        with self.assertRaises(Rejected) as structural:
            workspace.scan(str(repo), self.path)
        self.assertEqual(structural.exception.code, "STRUCTURAL_CHANGE")

    def test_selection_requires_exact_changed_path(self):
        root, repo, path, _ = new_checkout(self, Owner)
        workspace = Workspace(repo, root, {})
        for name in (self.path, "test.py"):
            with self.assertRaises(Rejected) as exc:
                workspace.scan(str(repo), name)
            self.assertEqual(exc.exception.code, "FILE_NOT_CHANGED")
        path.write_text(self.after, encoding="utf8")
        for invalid in ("../outside.py", str(path), "*", ":/test.py", ".git/config", "./" + self.path,
                        "tests\\test_worktree.py", "--output=file.py", "a//b.py", "", "test.py\0", 5):
            with self.subTest(invalid=invalid), self.assertRaises(Rejected) as exc:
                workspace.scan(str(repo), invalid)
            self.assertEqual(exc.exception.code, "INVALID_FILE")

    def test_file_requires_worktree_in_client_and_control_protocol(self):
        from vllm_ascend_hotreload.managed.cli import parse, message
        from vllm_ascend_hotreload.managed.controller import _validate
        prefix = ["--target", "dev", "plan", "--file", self.path]
        data = message(parse([*prefix, "--worktree", ".", "--all-matches"]))
        self.assertEqual(data["file"], self.path)
        self.assertIsNone(_validate(dict(data, action="plan")))
        with self.assertRaisesRegex(ValueError, "worktree"):
            message(parse([*prefix, "--kind", "python", "--site", "runner.sample", "--variant", "observe"]))
        self.assertEqual(_validate({"action": "plan", "file": self.path, "spec": {}}), "INVALID_FIELDS")

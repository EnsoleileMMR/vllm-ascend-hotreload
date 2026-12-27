"""Resolve every selected file against live objects before authorizing a revision."""
import subprocess
import unittest
from unittest.mock import patch

from tests.test_worktree import Owner, new_checkout
from vllm_ascend_hotreload.managed import cli
from vllm_ascend_hotreload.managed.controller import _validate
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import Workspace, analyze, analyze_all
from vllm_ascend_hotreload.managed.source_plan import resolve


class Selection(unittest.TestCase):
    def test_repeated_flags_are_explicit(self):
        args = ["--target", "dev", "plan", "--worktree", ".", "--file", "one.py", "--file", "two.py"]
        data = cli.message(cli.parse(args))
        self.assertEqual(data["files"], ["one.py", "two.py"])
        self.assertNotIn("file", data)
        self.assertIsNone(_validate(dict(data, action="plan")))
        for extra in (["--site", "runner.sample"], ["--file", "two.py"],
                      [item for i in range(7) for item in ("--file", f"m{i}.py")]):
            with self.assertRaises(ValueError):
                cli.message(cli.parse(args + extra))

    def test_raw_protocol_guards(self):
        msg = {"action": "plan", "worktree": ".", "files": ["one.py", "two.py"]}
        for extra in ({"file": "one.py"}, {"files": "x"}, {"files": ["one"]}, {"files": ["a", "a"]},
                      {"site": "runner.sample"}, {"files": ["a", []]}, {"files": [str(i) for i in range(9)]}):
            self.assertEqual(_validate({**msg, **extra}), "INVALID_FIELDS", extra)
        del msg["worktree"]
        self.assertEqual(_validate(msg), "INVALID_FIELDS")


class MultiSource(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root, repo, first, before = new_checkout(self, Owner)
        self.second = repo / "second.py"
        self.second.write_text(before, encoding="utf-8")
        for cmd in (["add", "second.py"], ["commit", "-qm", "second receiver"]):
            subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=Fixture",
                            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgSign=false",
                            *cmd], cwd=repo, check=True, capture_output=True)
        self.workspace = Workspace(repo, root, {})
        self.old = before
        first.write_text(before.replace("x * scale", "(x + 1) * scale"), encoding="utf-8")
        self.second.write_text(before.replace("x * scale", "(x + 2) * scale"), encoding="utf-8")
        (repo / "notes.md").write_text("not a candidate", encoding="utf-8")
        self.paths = [first.relative_to(repo).as_posix(), self.second.name]
        self.msg = {"worktree": str(repo), "files": self.paths, "all_matches": True}
        self.api = "api.input_processor.assign_request_id"
        self.layers = ["model.blocks.0.forward", "model.blocks.1.forward"]

    async def hits(self, msg):
        matches = self.layers if msg["identity"]["module"] == "second" else [self.api]
        return {"code": "OK", "matches": matches}

    async def test_frozen_order_and_exact_scope(self):
        with patch.object(self.workspace, "publish", return_value="a"*64) as issue:
            async def owners(msg):
                # A subsequent edit cannot alter the second file in this plan.
                self.second.write_text("broken syntax (", encoding="utf-8")
                return await self.hits(msg)

            result = await resolve(self.workspace, self.msg, 0, owners)
            self.assertEqual(result["code"], "OK")
            self.assertEqual(issue.call_count, 2)
            self.assertIn("x + 2", issue.call_args_list[1].args[0].source)
        self.assertEqual(result["source"]["excluded_files"], 1)
        self.assertEqual([item["path"] for item in result["source"]["files"]], self.paths)
        first, second = result["spec"]["changes"]
        self.assertEqual(first["site"], self.api)
        self.assertEqual(second["targets"], self.layers)

    async def test_no_partial_approval(self):
        async def duplicate(msg):
            return {"code": "OK", "matches": [self.api]}

        msg = {k: v for k, v in self.msg.items() if k != "all_matches"}
        with patch.object(self.workspace, "publish") as issue:
            ambiguous = await resolve(self.workspace, msg, 0, self.hits)
            self.assertEqual(ambiguous["code"], "AMBIGUOUS_OWNER")
            self.assertEqual(ambiguous["source"]["path"], self.second.name)
            with self.assertRaises(Rejected) as exc:
                await resolve(self.workspace, msg, 0, duplicate)
            self.assertEqual(exc.exception.code, "OVERLAPPING_TARGETS")
            self.second.write_text(self.old + "\n# comment", encoding="utf-8")
            with self.assertRaises(Rejected) as exc:
                await resolve(self.workspace, msg, 0, self.hits)
            self.assertEqual(exc.exception.code, "NO_SOURCE_CHANGE")
            issue.assert_not_called()


class SameFileExample:
    def first(self, x):
        return x + 1

    def second(self, x):
        return x + 2


class SameFile(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root, repo, self.path, self.old = new_checkout(self, SameFileExample)
        self.workspace = Workspace(repo, root, {})
        self.changed = self.old.replace("x + 1", "x + 3").replace("x + 2", "x + 4")
        self.path.write_text(self.changed, encoding="utf8")
        self.msg = {"worktree": str(repo), "file": self.path.relative_to(repo).as_posix()}

    async def lookup(self, payload):
        key = payload["identity"]["qualname"].split(".")[-1]
        return {"code": "OK", "matches": ["model." + key + ".forward"]}

    async def test_explicit_file_freezes_all_changed_methods(self):
        with self.assertRaises(Rejected) as exc:
            self.workspace.scan(self.msg["worktree"])
        self.assertEqual(exc.exception.code, "MULTIPLE_EDITS")
        (self.path.parent / "notes.txt").write_text("do not include", encoding="utf8")

        async def lookup(payload):
            self.path.write_text("syntax (", encoding="utf8")
            return await self.lookup(payload)

        with patch.object(self.workspace, "publish", return_value="a" * 64) as issue:
            result = await resolve(self.workspace, self.msg, 0, lookup)
        self.assertEqual(result["source"]["excluded_files"], 1)
        self.assertEqual(result["source"]["definitions"], 2)
        self.assertEqual(result["source"]["paths"], [self.msg["file"]])
        self.assertEqual([x["site"] for x in result["spec"]["changes"]],
                         ["model.first.forward", "model.second.forward"])
        self.assertEqual(issue.call_count, 2)
        self.assertIn("x + 4", issue.call_args_list[1].args[0].source)

    async def test_never_drop_a_changed_method(self):
        async def missing(payload):
            if payload["identity"]["qualname"].endswith(".second"):
                return {"code": "OK", "matches": []}
            return await self.lookup(payload)

        with patch.object(self.workspace, "publish") as issue:
            refused = await resolve(self.workspace, self.msg, 0, missing)
            self.assertEqual(refused["code"], "NO_LIVE_TARGET")
            with self.assertRaises(Rejected) as scope:
                await resolve(self.workspace, dict(self.msg, site="model.first.forward"), 0, self.lookup)
            self.assertEqual(scope.exception.code, "INVALID_SCOPE")
            self.path.write_text(self.changed.replace("return x + 4", "yield x"), encoding="utf8")
            with self.assertRaises(Rejected) as unsupported:
                await resolve(self.workspace, self.msg, 0, self.lookup)
            self.assertEqual(unsupported.exception.code, "UNSUPPORTED_METHOD")
            issue.assert_not_called()

    async def test_comments_and_single_edit_keep_original_shape(self):
        self.path.write_text(self.old + "\n# comment\n", encoding="utf8")
        result = await resolve(self.workspace, self.msg, 2, self.lookup)
        self.assertEqual(result, {"code": "NOOP", "revision": 2, "selected_file": self.msg["file"]})
        self.path.write_text(self.old.replace("x + 1", "x + 8"), encoding="utf8")
        with patch.object(self.workspace, "publish", return_value="a" * 64):
            result = await resolve(self.workspace, self.msg, 2, self.lookup)
        self.assertEqual(result["spec"]["kind"], "python")
        self.assertEqual(result["source"]["scope"], "selected_file")
        self.assertEqual(result["source"]["excluded_files"], 0)

    def test_definition_count_and_jit_dependency_guards(self):
        before = "class Owner:\n" + "".join(f"    def method{i}(self): return 1\n" for i in range(9))
        with self.assertRaises(Rejected) as count:
            analyze_all("owner.py", before, before.replace("return 1", "return 2"))
        self.assertEqual(count.exception.code, "MULTIPLE_EDITS")
        both = "@triton.jit\ndef first(x): return x\n@triton.jit\ndef second(x): return first(x)\n"
        with self.assertRaises(Rejected) as overlap:
            analyze_all("triton_ops.py", both, both.replace("return ", "return 2 * "))
        self.assertEqual(overlap.exception.code, "TRITON_RECIPE_REQUIRED")
        with self.assertRaises(Rejected):
            analyze("owner.py", self.old, self.changed)

"""Compare a live edit with an independent fresh interpreter, including pre-bound aliases."""
import asyncio
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import packages
from vllm_ascend_hotreload.live.family import validate_family
from vllm_ascend_hotreload.live.plan import Plan
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed import cli, definition_plan, restart
from vllm_ascend_hotreload.managed.controller import _validate
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import Workspace, lookup_targets

PATH = "vllm_ascend/equiv_layer.py"
NAME = "vllm_ascend.equiv_layer"
BASE = """\
class Base:
    def forward(self, x):
        return x

class Layer(Base):
    def __init__(self):
        self.factor = 2
        self.__bias = 3

    def forward(self, x):
        return super().forward(x) * self.factor + self.__bias

class Runner:
    def execute_model(self, x):
        return x + 1
"""
NEXT = BASE.replace("self.factor +", "self.factor -").replace("x + 1", "x + 5")


def snapshot(before, after):
    return restart.Snapshot("a"*40, (restart.File(PATH, before.encode(), after.encode()),))


def git(folder, *args):
    return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                           "-c", "core.autocrlf=false", "-c", "commit.gpgSign=false", *args],
                           cwd=folder, env=dict(os.environ), check=True, capture_output=True)


class DependencyChecks(unittest.TestCase):
    def test_local_step_callable_cannot_escape_the_fence(self):
        from vllm_ascend_hotreload.managed.source import _validate_method
        import ast
        fn = """def step(self, x):
    def cap(n):
        return n + x
    return min(cap(x), x, key=lambda v: v)
"""
        _validate_method(ast.parse(fn).body[0], "vllm.runner", "R.step")
        for changed in (fn.replace("cap(x)", "cap"),
                        fn.replace("min(cap(x), x, key=lambda v: v)", "self.store(cap(x), key=lambda v: v)")):
            with self.assertRaises(Rejected):
                _validate_method(ast.parse(changed).body[0], "vllm.runner", "R.step")

    def test_constructor_state_and_body_never_split(self):
        with self.assertRaises(restart.NeedsRebuild) as exc:
            restart.analyze(snapshot(BASE, NEXT.replace("factor = 2", "factor = 3")))
        self.assertEqual(exc.exception.report["strategy"], "unresolved")
        self.assertNotIn("next_action", exc.exception.report)
        self.assertEqual(exc.exception.report["blockers"][0]["symbols"], ["Layer.__init__"])

    def test_inherited_startup_and_alias_execution_must_see_the_new_revision(self):
        base = """class Parent:
    def __init__(self):
        self.call = self.forward
        self.seed = self.call(2)
class Child(Parent):
    def forward(self, x):
        return x * 7
"""
        with self.assertRaises(restart.NeedsRebuild) as exc:
            restart.analyze(snapshot(base, base.replace("7", "8")))
        self.assertEqual(exc.exception.report["blockers"][0]["chain"], ["Parent.__init__", "Child.forward"])
        alias_only = base.replace("self.seed = self.call(2)", "self.seed = 1")
        self.assertEqual(len(restart.analyze(snapshot(alias_only, alias_only.replace("7", "8")))), 1)

    def test_changed_metadata_and_mutation_of_existing_storage_are_not_hot(self):
        for line in ("self.state[0] = x", "self.cache.append(x)", "self.buffer.add_(x)",
                     "del self.cache[x]", "setattr(self, 'attr', x)", "'new docstring'"):
            updated = BASE.replace("return x + 1", line + "\n        return x + 1")
            with self.subTest(line=line), self.assertRaises(restart.NeedsRebuild) as exc:
                restart.analyze(snapshot(BASE, updated))
            self.assertIn(exc.exception.report["blockers"][0]["code"], {"PERSISTENT_WRITE", "METHOD_METADATA"})

    def test_constructor_call_transitive(self):
        old = """class A:
    def __init__(self):
        self.factor = self.init_factor()
    def init_factor(self):
        return self.execute_model(1)
    def execute_model(self, n):
        return n + 2
"""
        with self.assertRaises(restart.NeedsRebuild) as exc:
            restart.analyze(snapshot(old, old.replace("+ 2", "+ 3")))
        self.assertEqual(exc.exception.report["blockers"][0]["chain"],
                         ["A.__init__", "A.init_factor", "A.execute_model"])

    def test_changed_state_mutation_and_non_methods_are_blocked(self):
        for change in (NEXT.replace("return x + 5", "self.flag = 1\n        return x + 5"),
                       NEXT + "\nvalue = 7", "import math\n" + NEXT, NEXT.replace("self, x", "self, y")):
            with self.assertRaises(restart.NeedsRebuild):
                restart.analyze(snapshot(BASE, change))

    def test_persistent_alias_and_out_writes_rejected_before_install(self):
        for edit in ("a = self.weight.detach()\nb = a.view(-1)\nb.zero_()",
                     "a = self.weight.data\na[0] = 1",
                     "q = self.cache\nq.append(42)",
                     "torch.add(x, x, out=self.buffer)",
                     "self.weight.detach().copy_(x)",
                     "torch.nn.init.zeros_(self.projection.weight)",
                     "getattr(self, 'weight').copy_(x)",
                     "next(self.parameters()).data.zero_()",
                     "for name, value in self.named_parameters():\n    value.fill_(2)",
                     "a, b = x, self.weight\nb.zero_()",
                     "self.load_state_dict(params)"):
            with self.subTest(edit=edit):
                change = NEXT.replace("return x + 5", edit.replace("\n", "\n        ")+"\n        return x + 5")
                with self.assertRaises(restart.NeedsRebuild) as exc:
                    restart.analyze(snapshot(BASE, change))
                self.assertEqual(exc.exception.report["blockers"][0]["code"], "PERSISTENT_WRITE")

    def test_cli_requires_complete_scan(self):
        command = ["--target", "dev", "plan", "--worktree", ".", "--restart-equivalent"]
        msg = {"action": "plan", **cli.message(cli.parse(command))}
        self.assertIsNone(_validate(msg))
        for extra in (["--file", PATH], ["--all-matches"], ["--site", "runner.execute_model"]):
            with self.assertRaises(ValueError):
                cli.message(cli.parse(command + extra))
        self.assertEqual(_validate(dict(msg, file=PATH)), "INVALID_FIELDS")


class WorkingTree(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd() if os.name == "nt" else None)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        repo = self.root / "edit"
        self.file = repo / PATH
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(BASE.encode())
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "baseline")
        env = {}
        self.ws = Workspace(repo, self.root / "s", env)
        self.file.write_bytes(NEXT.encode())
        self.msg = {"action": "plan", "worktree": str(repo), "restart_equivalent": True}
        installed = self.root / PATH
        installed.parent.mkdir()
        installed.write_bytes(BASE.encode())
        spec = importlib.util.spec_from_file_location(NAME, installed)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.owner = self.module.Layer()
        self.other = self.module.Layer()
        self.runner = self.module.Runner()
        self.sites = {"model.layers.0.forward": Target(self.owner, "forward", True),
                      "model.layers.1.forward": Target(self.other, "forward", True),
                      "runner.execute_model": Target(self.runner, "execute_model", False)}
        self.env = env
        self.env["ASCEND_HOTRELOAD_SESSION"] = str(self.root / "s")

    def proposal(self):
        async def lookup(body):
            return {"code": "OK", **lookup_targets(self.sites, **body)}
        return asyncio.run(definition_plan.resolve(self.ws, self.msg, 0, lookup))

    def build(self):
        spec = self.proposal()["spec"]
        validate_family(spec)
        plan = Plan("python", spec["site"], spec["variant"], ("L0",), (), False, tuple(spec["targets"]))
        ctx = patch.dict(os.environ, self.env)
        ctx.start()
        self.addCleanup(ctx.stop)
        torch = types.SimpleNamespace(npu=types.SimpleNamespace(is_current_stream_capturing=lambda: False))
        with patch.dict(sys.modules, torch=torch):
            return packages.build_family(plan, self.sites)

    def test_complete_cold_and_hot_results_match(self):
        module, layer, runner = self.module, self.owner, self.runner
        alias = layer.forward
        code = alias.__func__.__code__
        class_alias = module.Layer.forward
        runner_alias = runner.execute_model
        baseline = [alias(7), runner_alias(7)]
        # A newly started interpreter evaluates the edited source with ordinary class creation.
        cmd = "import runpy,json,sys;m=runpy.run_path(sys.argv[1]);" \
              "print(json.dumps([m['Layer']().forward(7),m['Runner']().execute_model(7)]))"
        expected = json.loads(subprocess.check_output([sys.executable, "-I", "-B", "-c", cmd, str(self.file)]))
        self.assertNotEqual(expected, baseline)
        change = self.build()
        change.install()
        self.assertEqual([layer.forward(7), runner.execute_model(7)], expected)
        self.assertEqual(self.other.forward(7), expected[0])
        self.assertEqual(change.stats()["member_calls"], [1, 1, 1])
        self.assertEqual(change.stats()["definitions"], 2)
        change.seal()
        self.assertEqual([alias(7), runner_alias(7)], expected)
        self.assertIs(class_alias, module.Layer.forward)
        self.assertEqual(module.Layer().forward(7), expected[0])
        self.assertNotIn("forward", vars(layer))
        self.assertNotIn("execute_model", vars(runner))
        self.assertEqual(change.stats()["member_calls"], [1, 1, 1])
        self.assertIn("self.factor - self.__bias", inspect.getsource(alias))
        change.restore()
        self.assertIs(alias.__func__.__code__, code)
        self.assertEqual([alias(7), runner_alias(7)], baseline)
        self.assertEqual(module.Layer().forward(7), baseline[0])

    def test_aborted_unsealed_revision_restores_exact_code(self):
        old = self.owner.forward.__func__.__code__
        change = self.build()
        change.install()
        change.restore()
        self.assertIs(self.owner.forward.__func__.__code__, old)
        self.assertFalse("forward" in vars(self.owner))
        self.assertFalse("execute_model" in vars(self.runner))

    def test_interrupted_install_drops_partial_probes_and_code_on_all_classes(self):
        change = self.build()
        baseline = {fn: fn.__code__ for fn in change.changes}
        with patch.object(change.members[1], "install", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                change.install()
        change.restore()
        self.assertFalse(any(m.installed for m in change.members))
        for fn, code in baseline.items():
            self.assertIs(fn.__code__, code)

    def test_ownership_drift_never_overwrites_new_code(self):
        change = self.build()
        change.install()
        change.seal()
        fn = self.module.Runner.execute_model
        replacement = (lambda self, x: x).__code__
        fn.__code__ = replacement
        self.assertFalse(change.stats()["current"])
        with self.assertRaises(RuntimeError):
            change.restore()
        self.assertIs(fn.__code__, replacement)

    def test_incomplete_owner_inventory_fails_before_signing(self):
        del self.sites["runner.execute_model"]
        with patch.object(self.ws, "publish") as publish, self.assertRaises(restart.NeedsRebuild):
            self.proposal()
        publish.assert_not_called()

    def test_inventory_verifies_shared_code_once_per_read_and_never_across_reads(self):
        from vllm_ascend_hotreload.managed import source
        edit, file = restart.analyze(snapshot(BASE, NEXT))[0]
        identity = {**edit.identity(), "file_hash": file["base"]}
        with patch.object(source, "_installed_node", wraps=source._installed_node) as inspect_node:
            for count in (1, 2):
                self.assertEqual(len(source.find_targets(self.sites, identity, None)), 2)
                self.assertEqual(inspect_node.call_count, count)

    def test_other_changes_cannot_be_silently_excluded(self):
        (self.file.parent / "extra.py").write_bytes(b"pass\n")
        with self.assertRaises(Rejected) as exc:
            self.proposal()
        self.assertEqual(exc.exception.code, "UNTRACKED_SOURCE")

    def test_baseline_includes_unedited_context(self):
        (self.root / PATH).write_bytes(BASE.encode() + b"\nCONFIG = 'different'\n")
        with self.assertRaises(restart.NeedsRebuild):
            self.proposal()

    @unittest.skipUnless(os.name == "posix", "production overlay uses local symlinks")
    def test_overlay_freezes_bytes_and_excludes_stale_bytecode(self):
        installed = (self.root / PATH).parent
        (installed / "__init__.py").write_text("")
        (installed / "__pycache__").mkdir()
        (installed / "backend.so").write_bytes(b"test")
        frozen = restart.freeze(self.ws, str(self.ws.root))
        self.file.write_text("raise RuntimeError()")
        with patch.object(restart, "_locate", return_value=installed):
            dest = restart.materialize(frozen, self.root / "target")
        self.assertEqual((dest / PATH).read_bytes(), NEXT.encode())
        self.assertFalse((dest / PATH).parent.joinpath("__pycache__").exists())
        self.assertTrue((dest / PATH).parent.joinpath("backend.so").is_symlink())
        self.assertEqual((self.root / PATH).read_bytes(), BASE.encode())

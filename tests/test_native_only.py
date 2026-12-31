"""A complete native-only edit, using the real linker, signing path, and Worker registry on CPU."""
import asyncio
import json
import os
import subprocess
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from tests import test_joint_revision as joint_fixture
from tests.test_device_programs import HOST, Driver, package
from tests.test_restart_equivalence import git
from vllm_ascend_hotreload.live import approved, bundle, extensions, programs
from vllm_ascend_hotreload.managed import definition_plan, native_build, restart
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import lookup_targets

BASE = """class Layer:
    def forward(self, x):
        return abs(x)
"""
NATIVE = "from rsi_example import apply_into as launch\n" + BASE.replace("abs(x)", "launch(x)")
PATH = joint_fixture.PATH


class _Fixture(unittest.TestCase):
    def install(self, baseline=BASE, caller=NATIVE):
        # Use the same live model/alias and source workspace as the joint tests.
        self.fx = joint_fixture.Revision()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        # The simulated Worker has no driver or Linux memory controller.
        # Keep real admission logic and supply its two missing counters.
        for metric in ("_free_hbm", "_host_headroom"):
            probe = patch("vllm_ascend_hotreload.live.resource_budget." + metric, return_value=2**30)
            probe.start()
            self.addCleanup(probe.stop)
        root = self.fx.repo
        (root / "csrc").mkdir()
        self.paths = {"csrc/op.asc": b"device", "csrc/host.cpp": b"host", "csrc/tile.h": b"32"}
        for name, data in self.paths.items():
            (root / name).write_bytes(data)
        self.fx.install(baseline)
        self.ws = self.fx.ws
        self.ws.enroll_native(root.parent / "private")
        self.script = self.ws.native_root / "build"
        self.script.write_bytes(b"#!/bin/sh\nexit 1\n")
        self.script.chmod(0o700)
        self.adapter = self.script.with_suffix(".patch")
        self.inputs = self.script.with_suffix(".inputs")
        (root / PATH).write_bytes(caller.encode())
        self.diff = git(root, "diff", "--full-index", "--no-color", "--", PATH).stdout
        (root / PATH).write_bytes(baseline.encode())
        self.adapter.write_bytes(self.diff)
        self.inputs.write_bytes("\n".join(self.paths).encode())
        self.adapter.chmod(0o600)
        self.inputs.chmod(0o600)
        self.root = root
        self.built = []
        self.fx.plan = self.plan

    def plan(self, target, current=None):
        async def lookup(body):
            if body["identity"]["kind"] == "jit_consumers":
                from vllm_ascend_hotreload.live.dependencies import index
                aliases = {}
                return {"code": "OK", "matches": index.consumers(
                    body["identity"]["symbols"], aliases_out=aliases), "jit_aliases": aliases}
            return {"code": "OK", **lookup_targets(self.fx.sites, **body)}

        self.assertEqual((self.root / PATH).read_bytes(), target.encode())
        msg = {"worktree": str(self.root), "auto_resolve": True}
        return asyncio.run(definition_plan.resolve(self.ws, msg, 0, lookup, current=current))

    def enroll(self):
        # Linux is required for the production build subprocess. The simulated
        # compiler below produces an authenticated .hrp without spawning it.
        with patch.object(native_build, "os", SimpleNamespace(name="posix", access=os.access, X_OK=os.X_OK)):
            builder = self.ws.native_builder = native_build.NativeBuilder(self.ws, "build")
        builder._compile = self.compile_image
        return builder

    def compile_image(self, stage, files, inputs, root):
        self.assertTrue(all(f.role == "native" for f in files))
        compiled = {f.path: f.after for f in files}
        self.assertEqual(inputs, {p: sha256(b).hexdigest() for p, b in compiled.items()})
        self.built.append(compiled)
        row, payload = package(compiled["csrc/op.asc"] + compiled["csrc/tile.h"])
        root.mkdir(0o700)
        approved._create(root / (row["sha256"] + ".json"), json.dumps(dict(row, inputs=inputs)).encode())
        approved._create(root / (row["sha256"] + ".hrp"), payload)

    def frozen(self):
        return restart.freeze(self.ws, str(self.root), complete=True)


class NativeOnly(_Fixture):
    def setUp(self):
        self.install()

    def test_compiler_receives_only_frozen_native_inputs(self):
        # Run the real private build flow with a CPU-only recipe. The Windows
        # test host uses the same Python interpreter to execute the shebang.
        row, payload = package(code=b"device-64")
        expected = {**self.paths, "csrc/tile.h": b"64"}
        self.script.write_bytes(f"""#!/usr/bin/env python3
from pathlib import Path
import sys
src, out = map(Path, sys.argv[1:])
assert {{p.relative_to(src).as_posix(): p.read_bytes() for p in src.rglob('*') if p.is_file()}} == {expected!r}
(out / '{row["sha256"]}.hrp').write_bytes({payload!r})
(out / '{row["sha256"]}.json').write_bytes({json.dumps(row).encode()!r})
""".encode())
        builder = self.enroll()
        del builder._compile
        (self.root / "csrc/tile.h").write_bytes(b"64")
        snapshot = self.frozen()
        self.script.write_bytes(b"#!/bin/sh\nexit 1\n")
        (self.root / "csrc/tile.h").write_bytes(b"128")
        (self.root / "csrc/host.cpp").write_bytes(b"changed after the snapshot")
        real_popen = subprocess.Popen

        def run(argv, **kwargs):
            if os.name == "nt":
                argv = [sys.executable, *argv]
            return real_popen(argv, **kwargs)

        with patch.object(subprocess, "Popen", side_effect=run) as spawn:
            linked, cache = builder.prepare(snapshot)
            self.assertEqual((linked, cache), builder.prepare(snapshot))
            spawn.assert_called_once()
        artifact = native_build.extensions.manifests(linked)["rsi_example"]
        self.assertEqual(artifact["inputs"], {p: sha256(value).hexdigest() for p, value in expected.items()})
        self.assertEqual(native_build.extensions.checked_image(self.ws, artifact, build_root=cache), payload)

    def test_unrelated_baseline_and_unapproved_cold_overlay_do_not_start_a_build(self):
        builder = self.enroll()
        (self.root / "csrc/tile.h").write_bytes(b"64")
        snapshot = self.frozen()
        with self.assertRaises(Rejected) as error:
            builder.prepare(replace(snapshot, base_tree="another tree"))
        self.assertEqual(error.exception.code, "STALE_WORKSPACE")
        with self.assertRaises(Rejected) as error:
            builder.prepare(snapshot, allow_callers=False)
        self.assertEqual(error.exception.code, "NATIVE_CALLER_REQUIRED")
        self.assertFalse(self.built)

    def test_header_then_device_only_activate_and_release_with_untouched_python(self):
        builder = self.enroll()
        self.inputs.write_bytes(b"../different\n")
        self.adapter.write_bytes(b"untrusted after enrollment")
        driver = Driver()
        registry = programs.Registry(driver)
        checkpoint = (self.root / PATH).stat().st_mtime_ns
        self.assertEqual(self.fx.alias(-3), 3)
        calls = []

        def host(function, blocks, x):
            calls.append((function, blocks))
            return abs(x)

        revisions = []
        for i, (name, content) in enumerate((("csrc/tile.h", b"64"), ("csrc/op.asc", b"fast"))):
            (self.root / name).write_bytes(content)
            snapshot = self.frozen()
            self.assertEqual([f.path for f in snapshot.files], [name])
            linked, cache = builder.prepare(snapshot)
            self.assertEqual(builder.prepare(snapshot), (linked, cache))
            self.assertEqual(len(self.built), i + 1)
            self.assertEqual(self.built[-1], {**self.paths, name: content})
            worker = SimpleNamespace(tx=f"trial-{i}", pending=None)
            with (registry.prepare(worker), patch.object(extensions, "load_image", return_value=object()),
                  patch.object(extensions, "entry_point", return_value=host)):
                rev = worker.pending = self.fx.build(BASE)
            source = self.fx.source
            revisions.append(source)
            self.assertEqual(source["snapshot"], snapshot.id)
            self.assertEqual(source["files"], snapshot.report()["files"])
            self.assertTrue(native_build.verified_build(source))
            self.assertEqual({f["path"] for f in source["native_build"]["linked"]},
                             set(self.paths).difference({name}) | {PATH})
            self.assertEqual(len(calls), i)
            rev.install()
            self.assertEqual(self.fx.alias(-3), 3)
            self.assertEqual(calls[-1], (2 * (41 + i), 16))
            self.assertEqual(rev._programs.programs[0].verified_calls, 1)
            rev.seal()
            rev.restore()
            registry.retire(rev, [])
            self.assertEqual(driver.events[-2:], ["drain", ("close", 41 + i)])
            self.assertFalse(hasattr(self.fx.module, "launch"))
            self.assertEqual(self.fx.alias(-3), 3)
            self.assertEqual(len(calls), i + 1)
            self.assertEqual(self.frozen(), snapshot)
            self.assertEqual((self.root / PATH).read_bytes(), BASE.encode())
            self.assertEqual((self.root / PATH).stat().st_mtime_ns, checkpoint)
            (self.root / name).write_bytes(self.paths[name])
        self.assertNotEqual(revisions[0]["native_build"]["key"], revisions[1]["native_build"]["key"])
        self.assertFalse(registry.pending)
        for location in ("caller", "dependency", "inputs"):
            tampered = deepcopy(revisions[-1])
            if location == "inputs":
                next(iter(tampered["artifacts"].values()))["inputs"].pop("csrc/host.cpp")
            else:
                item = next(f for f in tampered["native_build"]["linked"]
                            if (f["path"] == PATH) == (location == "caller"))
                item["target"] = "a" * 64
            self.assertFalse(native_build.verified_build(tampered))

    def test_published_program_survives_a_successor_then_both_restore_in_order(self):
        self.enroll()
        driver = Driver()
        registry = programs.Registry(driver)
        chain, host_images = [], []

        def load(name, digest, data, **kwargs):
            host_images.append(digest)
            return object()

        for tile in (64, 128):
            (self.root / "csrc/tile.h").write_bytes(str(tile).encode())
            worker = SimpleNamespace(tx=f"publish-{tile}", pending=None)
            with (registry.prepare(worker), patch.object(extensions, "load_image", side_effect=load),
                  patch.object(extensions, "entry_point", return_value=lambda function, blocks, x: function)):
                rev = worker.pending = self.fx.build(BASE, prior=chain[-1] if chain else None)
            rev.install()
            self.assertEqual(self.fx.alias(-1), 2 * driver.next)
            rev.seal()
            chain.append(rev)
        self.assertEqual(host_images[0], host_images[1])
        self.assertEqual(driver.events, [("load", 41), ("load", 42)])
        for result, handle in ((82, 42), (1, 41)):
            rev = chain.pop()
            rev.restore()
            registry.retire(rev, chain)
            self.assertEqual(driver.events[-1], ("close", handle))
            self.assertEqual(self.fx.alias(-1), result)

    def test_missing_caller_deleted_file_and_unreached_image_are_refused(self):
        self.adapter.unlink()
        builder = self.enroll()
        (self.root / "csrc/tile.h").write_bytes(b"64")
        with self.assertRaises(Rejected) as error:
            builder.prepare(self.frozen())
        self.assertEqual(error.exception.code, "NATIVE_CALLER_REQUIRED")
        self.adapter.write_bytes(self.diff)
        self.adapter.chmod(0o600)
        builder = self.enroll()
        (self.root / "csrc/host.cpp").unlink()
        with self.assertRaises(Rejected) as error:
            builder.prepare(self.frozen())
        self.assertEqual(error.exception.code, "NATIVE_PACKAGE_REQUIRED")
        self.assertFalse(self.built)
        (self.root / "csrc/host.cpp").write_bytes(self.paths["csrc/host.cpp"])
        conflict = BASE.replace("abs(x)", "abs(x) + 1")
        (self.root / PATH).write_bytes(conflict.encode())
        with self.assertRaises(restart.NeedsRebuild) as error:
            self.fx.plan(conflict)
        self.assertEqual(error.exception.report["blockers"][0]["code"], "UNREACHED_ARTIFACT")
        self.assertEqual(self.fx.alias(-3), 3)
        (self.root / PATH).write_bytes(NATIVE.encode())
        source = self.fx.plan(NATIVE)["source"]
        self.assertTrue(native_build.verified_build(source))
        self.assertNotIn(PATH, {f["path"] for f in source["native_build"]["linked"]})

    def test_bad_patch_and_input_list_rejected_before_build(self):
        for invalid in (self.diff.replace(b"@@ -1", b"@@ -2"), self.diff.replace(b"abs(x)", b"max(x)"),
                        self.diff.replace(b"index ", b"index 0"), self.diff + self.diff, self.diff[:30],
                        self.diff.replace(PATH.encode(), b"../caller.py"), self.diff + b"rename to x\n"):
            self.assertNotEqual(self.diff, invalid)
            self.adapter.write_bytes(invalid)
            with self.assertRaises(ValueError):
                self.enroll()
        self.adapter.write_bytes(self.diff)
        for invalid in (b"csrc/missing.h", b"../x.cpp", b"csrc/host.cpp\ncsrc/host.cpp",
                        b"csrc/test.so", b"vllm_ascend/test.py", b"/abs.asc", b"csrc//file.h"):
            self.inputs.write_bytes(invalid)
            with self.assertRaises(ValueError):
                self.enroll()
        self.assertEqual((self.root / PATH).read_bytes(), BASE.encode())
        self.assertFalse(self.built)


class NativeFusion(_Fixture):
    def compile_image(self, stage, files, inputs, root):
        root.mkdir(0o700)
        for i in range(5):
            row, payload = bundle.pack(HOST + bytes([i]), b"program" + bytes([i]), symbol=f"fused_{i}", blocks=16,
                                       abi=1, kind="test", module=f"rsi_stage_{i}", entry="apply_into")
            approved._create(root / (row["sha256"] + ".json"), json.dumps(dict(row, inputs=inputs)).encode())
            approved._create(root / (row["sha256"] + ".hrp"), payload)

    def setUp(self):
        old = ("import triton\n" + "".join(
            f"@triton.jit\ndef k{i}(x):\n    x[0] += 1\n\n" for i in range(60))
            + "class Layer:\n    def forward(self, x):\n"
            + "".join(f"        k{i}[(1,)](x)\n" for i in range(60))
            + "        return x[0]\n")
        fused = ("import triton\n" + "".join(
            f"from rsi_stage_{i} import apply_into as fused_{i}\n" for i in range(5))
            + "class Layer:\n    def forward(self, x):\n"
            + "".join(f"        fused_{i}(x)\n" for i in range(5))
            + "        return x[0]\n")
        self.install(old, fused)
        self.enroll()
        (self.root / "csrc/op.asc").write_bytes(b"five fused implementations")
        self.old = old

    def test_sixty_triton_kernels_to_five_native_programs_and_back(self):
        driver = Driver()
        registry = programs.Registry(driver)
        worker = SimpleNamespace(tx="fusion", pending=None)
        self.assertEqual(self.fx.alias([0]), 60)
        callers = []

        def host(function, blocks, x):
            callers.append(function)
            x[0] += 12

        with (registry.prepare(worker), patch.object(extensions, "load_image", return_value=object()),
              patch.object(extensions, "entry_point", return_value=host)):
            rev = worker.pending = self.fx.build(self.old, capture=True)
        self.assertTrue(native_build.verified_build(self.fx.source))
        self.assertEqual(len(self.fx.source["artifacts"]), 5)
        self.assertEqual(sum(item["operation"] == "delete" and item["kind"] == "triton"
                             for item in self.fx.source["changes"]), 60)
        rev.install()
        self.assertFalse(any(hasattr(self.fx.module, f"k{i}") for i in range(60)))
        self.fx.capture = True
        with registry.capture([rev]):
            before = rev.joint.capture_vector()
            self.assertEqual(self.fx.alias([0]), 60)
            rev.joint.record(1, before, rev.joint.capture_vector())
        self.fx.capture = False
        self.assertEqual(len(set(callers)), 5)
        self.assertEqual(len(rev.joint.stats()["native"]), 5)
        self.assertEqual([p.recorded_calls for p in rev._programs.programs], [1] * 5)
        rev.seal()
        self.assertEqual(self.fx.alias([0]), 60)
        rev.restore()
        with self.assertRaisesRegex(RuntimeError, "graph"):
            registry.retire(rev, [])
        with registry.capture([]):
            self.assertEqual(self.fx.alias([0]), 60)
        registry.retire(rev, [])
        self.assertEqual(len(callers), 10)
        self.assertEqual(registry.closed, {"native": 5})
        self.assertFalse(registry.pending)
        self.assertTrue(all(hasattr(self.fx.module, f"k{i}") for i in range(60)))
        self.assertFalse(any(hasattr(self.fx.module, f"fused_{i}") for i in range(5)))

    def test_partial_load_releases_every_program_then_same_snapshot_can_retry(self):
        driver = Driver()
        registry = programs.Registry(driver)
        original = driver.lookup

        def lookup(handle, name):
            if handle == 43:
                raise RuntimeError("third symbol unavailable")
            return original(handle, name)

        def host(function, blocks, x):
            x[0] += 12

        def prepare(tx):
            worker = SimpleNamespace(tx=tx, pending=None)
            with (registry.prepare(worker), patch.object(extensions, "load_image", return_value=object()),
                  patch.object(extensions, "entry_point", return_value=host)):
                worker.pending = self.fx.build(self.old)
            return worker.pending

        with patch.object(driver, "lookup", side_effect=lookup), self.assertRaisesRegex(RuntimeError, "third symbol"):
            prepare("failed")
        failed_key = self.fx.source["native_build"]["key"]
        self.assertEqual(registry.opened, {"native": 3})
        self.assertEqual(registry.closed, {"native": 3})
        self.assertFalse(registry.pending)
        self.assertFalse(any(hasattr(self.fx.module, f"fused_{i}") for i in range(5)))
        self.assertEqual(self.fx.alias([0]), 60)
        rev = prepare("retry")
        self.assertEqual(failed_key, self.fx.source["native_build"]["key"])
        rev.install()
        self.assertEqual(self.fx.alias([0]), 60)
        self.assertEqual(len(rev.joint.stats()["native"]), 5)
        rev.seal()
        rev.restore()
        registry.retire(rev, [])
        self.assertEqual(registry.closed, {"native": 8})
        self.assertFalse(registry.pending)

"""A private build is optional, deterministic and never sourced from the diff."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import os

from vllm_ascend_hotreload.managed.extensions import checked_image, manifests
from vllm_ascend_hotreload.managed.native_build import NativeBuilder, verified_build
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.restart import Snapshot, File


RECIPE = b'''#!/usr/bin/env python3
import sys, hashlib, json
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
raw = (src / "csrc/demo.asc").read_bytes()
assert not (src / "vllm/call.py").exists()
if raw == b"broken":
    raise SystemExit(4)
image = b"\\x7fELF\\x02\\x01\\x01" + bytes(9) + b"\\x03\\x00" + bytes(50) + raw
name = hashlib.sha256(image).hexdigest()
row = dict(sha256=name, abi=1, module="rsi_demo", kind="demo", entry="apply")
if raw == b"mismatch":
    row["inputs"] = {"csrc/demo.asc":"a"*64}
(dst / (name + ".json")).write_text(json.dumps(row))
(dst / (name + ".so")).write_bytes(image)
'''


@unittest.skipUnless(os.name == "posix", "private recipe uses Linux CANN host")
class NativeBuild(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        private = root / "builders"
        private.mkdir(0o700)
        self.script = private / "compile"
        self.script.write_bytes(RECIPE)
        self.script.chmod(0o700)
        self.workspace = SimpleNamespace(native_root=private, store=root / "approved")
        self.build = NativeBuilder(self.workspace, "compile")
        self.launch = File("vllm/call.py", b"a", b"b")

    def job(self, data):
        return Snapshot("root", (self.launch, File("csrc/demo.asc", b"old", data)))

    def test_frozen_inputs_pinned_recipe_and_cache_recheck(self):
        self.script.write_bytes(b"#!/bin/sh\nexit 1\n")
        request = self.job(b"version 1")
        original = request.id
        built, root = self.build.prepare(request)
        self.assertEqual(request.id, original)
        self.assertEqual(len(request.files), 2)
        row = manifests(built)["rsi_demo"]
        source = dict(request.report(), native_build=dict(recipe_sha256=self.build.recipe, key=root.name),
                      artifacts={"demo.apply": row})
        self.assertTrue(verified_build(source))
        self.assertFalse(verified_build(dict(source, files=[])))
        self.assertFalse(verified_build(dict(source, native_build=dict(source["native_build"], key="e"*64))))
        self.assertFalse(verified_build(dict(source, artifacts={"demo.apply": dict(row, inputs={})})))
        self.assertEqual(row["inputs"], {"csrc/demo.asc": sha256(b"version 1").hexdigest()})
        image = checked_image(self.workspace, row, build_root=root)
        self.assertTrue(image.endswith(b"version 1"))
        self.assertEqual((built, root), self.build.prepare(request))
        self.assertNotEqual(self.build.prepare(self.job(b"version 2"))[1], root)
        self.assertEqual(self.build.prepare(built), (built, None))
        (root / (row["sha256"] + ".so")).write_bytes(image + b"x")
        with self.assertRaises(Rejected):
            self.build.prepare(request)

    def test_failed_build_never_populates_cache(self):
        for raw in (b"broken", b"mismatch"):
            with self.assertRaises(Rejected):
                self.build.prepare(self.job(raw))
        self.assertFalse(list(self.build.cache.iterdir()))

    def test_no_implicit_command_or_escape(self):
        for name in ("../compile", "..", str(self.script), "a/b"):
            with self.assertRaises(ValueError):
                NativeBuilder(self.workspace, name)
        self.script.chmod(0o755)
        with self.assertRaises(ValueError):
            NativeBuilder(self.workspace, "compile")
        for path in ("../link.asc", "/abs.asc", "csrc//out.asc", "lib.so"):
            with self.assertRaises(Rejected):
                self.build.prepare(Snapshot("r", (self.launch, File(path, b"", b"data", "add"))))
        with self.assertRaises(Rejected):
            self.build.prepare(Snapshot("r", (File("x.asc", b"a", b"b"),)))
        clean = Snapshot("r", (self.launch,))
        self.assertEqual(self.build.prepare(clean), (clean, None))

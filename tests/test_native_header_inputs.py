"""Only pinned, unchanged local headers may supplement an automatic native build."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.test_auto_ascend_build import CPP, ELF, ROW
from tests.test_restart_equivalence import git
from vllm_ascend_hotreload.live import approved
from vllm_ascend_hotreload.managed import extensions, native_build, restart
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.source import Workspace


class HeaderInputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name).resolve()
        self.repo = work / "edit"
        self.repo.mkdir()
        self.write("vllm_ascend/call.py", b"def f(x): return x\n")
        self.write("csrc/kernels/types.h", b'#pragma once\n # include "../common/tile.hpp"\n')
        self.write("csrc/common/tile.hpp", b'#include "../kernels/types.h"\n#define TILE 256\n')
        self.write("csrc/types.h", b'#error "shadowed"\n')
        self.write("csrc/shared.h", b"#define SCALE 2\n")
        self.write("csrc/legacy.h", b"TORCH_LIBRARY_FRAGMENT(legacy, m) {}\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "native headers")
        self.ws = Workspace(self.repo, work / "private", {})
        self.builder = native_build.NativeBuilder.builtin(self.ws)
        self.compiled = []
        self.builder._compile = self.compile
        self.write("vllm_ascend/call.py", b"from joint_op import apply\ndef f(x): return apply(x)\n")
        self.write("csrc/bind/module.cpp", b'#include "shared.h"\n#include <ATen/ATen.h>\n' + CPP)
        self.write("csrc/kernels/scale.cpp", b'#include "kernel_operator.h"\n#include "types.h"\n'
                   b'extern "C" __global__ __aicore__ void scale();\n')

    def write(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def snapshot(self):
        return restart.freeze(self.ws, str(self.repo), complete=True)

    def compile(self, stage, files, inputs, root, *, module):
        contents = {f.path: f.after for f in files}
        self.assertEqual(inputs, {k: sha256(v).hexdigest() for k, v in contents.items()})
        self.compiled.append(contents)
        row = dict(extensions._receipt(ROW), module=module, inputs=inputs)
        root.mkdir(0o700)
        approved._create(root / (row["sha256"] + ".json"), json.dumps(row).encode())
        approved._create(root / (row["sha256"] + ".so"), ELF)

    def build(self, snap):
        linked, root = self.builder.prepare(snap, allow_callers=False)
        build = self.builder.receipt(snap, linked, root)
        source = dict(snap.report(), native_build=build, artifacts=extensions.manifests(linked))
        self.assertTrue(native_build.verified_build(source))
        return source

    def test_local_first_transitive_cycle_and_external_header(self):
        snap = self.snapshot()
        source = self.build(snap)
        self.assertEqual(self.snapshot(), snap)
        self.assertEqual(self.build(snap), source)
        self.assertEqual(len(self.compiled), 1)
        self.assertEqual([f["path"] for f in source["native_build"]["linked"]],
                         ["csrc/common/tile.hpp", "csrc/kernels/types.h", "csrc/shared.h"])
        self.assertEqual(set(self.compiled[0]), {
            "csrc/common/tile.hpp", "csrc/kernels/types.h", "csrc/shared.h",
            "csrc/bind/module.cpp", "csrc/kernels/scale.cpp",
        })

    def test_edited_headers_take_precedence_and_invalidate_cache(self):
        first = self.build(self.snapshot())
        self.write("csrc/common/tile.hpp", b"#define TILE 512\n")
        self.write("csrc/bind/shared.h", b"#define SCALE 3\n")
        second = self.build(self.snapshot())
        self.assertNotEqual(first["native_build"]["key"], second["native_build"]["key"])
        self.assertEqual([f["path"] for f in second["native_build"]["linked"]], ["csrc/kernels/types.h"])
        self.assertEqual(self.compiled[-1]["csrc/common/tile.hpp"], b"#define TILE 512\n")
        self.assertNotIn("csrc/shared.h", self.compiled[-1])
        (self.repo / "csrc/common/tile.hpp").unlink()
        deleted = self.snapshot()
        self.assertEqual(self.builder.prepare(deleted), (deleted, None))
        self.assertEqual(len(self.compiled), 2)

    def test_linked_header_must_match_the_pinned_tree_and_receipt(self):
        snap = self.snapshot()
        with self.assertRaises(Rejected) as error:
            self.builder.prepare(replace(snap, base_tree="0" * 40))
        self.assertEqual(error.exception.code, "STALE_WORKSPACE")
        source = self.build(snap)
        for change in ({"target": "0" * 64}, {"path": "csrc/m.cpp"}, {"role": "python"}):
            altered = deepcopy(source)
            altered["native_build"]["linked"][0].update(change)
            self.assertFalse(native_build.verified_build(altered))

    def test_linked_registration_and_failed_baseline_are_not_ignored(self):
        snap = self.snapshot()
        with patch.object(native_build, "_baseline", side_effect=Rejected("GIT_ERROR", "read failed")):
            with self.assertRaises(Rejected) as error:
                self.builder.prepare(snap)
        self.assertEqual(error.exception.code, "GIT_ERROR")
        self.write("csrc/bind/module.cpp", b'#include "adapter.h"\n' + CPP)
        self.write("csrc/adapter.h", b'#include "legacy.h"\n')
        with self.assertRaisesRegex(Rejected, "process-wide") as error:
            self.builder.prepare(self.snapshot())
        self.assertEqual(error.exception.code, "NATIVE_CALLER_REQUIRED")
        self.assertFalse(self.compiled)

    def test_outside_paths_and_excessive_closure_fail_before_compile(self):
        for include in (b'../../private.h', b'/absolute.h', b'..\\other.h'):
            self.write("csrc/invalid.h", b'#include "' + include + b'"\n')
            with self.assertRaises(Rejected) as error:
                self.builder.prepare(self.snapshot())
            self.assertEqual(error.exception.code, "NATIVE_PACKAGE_REQUIRED")
        self.write("csrc/invalid.h", b''.join(b'#include "input%d.h"\n' % i for i in range(257)))
        with self.assertRaises(Rejected) as error:
            self.builder.prepare(self.snapshot())
        self.assertEqual(error.exception.code, "DEPENDENCY_BUDGET")
        self.assertFalse(self.compiled)

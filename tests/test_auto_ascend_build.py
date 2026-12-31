"""Ordinary Ascend C source edits, no developer build recipes or manifests."""
import json
import math
import os
import runpy
import shutil
import subprocess
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend_hotreload.live import approved, bundle
from vllm_ascend_hotreload.live import extensions as live
from vllm_ascend_hotreload.managed import ascend_build, extensions
from vllm_ascend_hotreload.managed.native_build import NativeBuilder, verified_build
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.restart import File, Snapshot

CPP = b'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("apply", &apply); m.def("fast", &fast); }'
ELF = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00" + bytes(60)
ROW = {"module": "joint_op", "entry": "apply", "entries": ["apply", "fast"], "kind": "pybind11",
       "binding": "pybind11", "abi": 1, "sha256": sha256(ELF).hexdigest()}


def snapshot(name="joint_op", cpp=CPP, *, extra=""):
    code = f"from {name} import apply as run\n{extra}def forward(x):\n    return run(x)\n"
    return Snapshot("base", (File("vllm_ascend/ops/demo.py", b"def forward(x): return x", code.encode()),
                             File("csrc/example/k.asc", b"", b"kernel", "add"),
                             File("csrc/example/m.cpp", b"", cpp, "add")))


class AscendBuild(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ws = SimpleNamespace(store=self.root / "store", native_root=None)
        self.builder = NativeBuilder.builtin(self.ws)
        self.compiles = []

    def simulate(self, stage, files, inputs, root, *, module):
        self.compiles.append(module)
        self.assertEqual([f.role for f in files], ["native", "native"])
        row = dict(extensions._receipt(ROW), module=module, inputs=inputs)
        root.mkdir(0o700)
        approved._create(root / (row["sha256"] + ".json"), json.dumps(row).encode())
        approved._create(root / (row["sha256"] + ".so"), ELF)

    def test_infer_literal_and_macro_from_caller(self):
        for cpp in (CPP, CPP.replace(b"TORCH_EXTENSION_NAME", b"joint_op")):
            self.assertEqual(ascend_build.target(snapshot(cpp=cpp).files), "joint_op")
        with self.assertRaises(Rejected):
            self.builder.prepare(snapshot(extra="from other import fast\n"))
        with self.assertRaises(Rejected):
            self.builder.prepare(snapshot(cpp=CPP.replace(b"TORCH_EXTENSION_NAME", b"different")))
        with self.assertRaises(Rejected):
            self.builder.prepare(snapshot(cpp=CPP + CPP))

    def test_ascend_c_cpp_translation_unit_uses_bisheng(self):
        caller, _, host = snapshot().files
        source = File("csrc/op_kernel/scale.cpp", b"", b'extern "C" __global__ __aicore__ void scale();', "add")
        self.assertEqual(ascend_build.target([caller, host, source]), "joint_op")
        self.assertFalse(ascend_build._device("ops.cpp", CPP))

    def test_host_only_pybind_calls_existing_operators_without_reregistering(self):
        caller, _, host = snapshot().files
        self.assertEqual(ascend_build.target([caller, host]), "joint_op")
        for macro in (b"TORCH_LIBRARY", b"TORCH_LIBRARY_IMPL", b"TORCH_LIBRARY_EXPAND", b"TORCH_LIBRARY_FRAGMENT"):
            header = File("csrc/register.h", b"", macro + b"(foo, m) {}", "add")
            with self.assertRaisesRegex(ValueError, "process-wide"):
                ascend_build.target([caller, host, header])

    @unittest.skipUnless(os.name == "posix" and shutil.which("g++"), "requires Linux g++")
    def test_host_cache_uses_transitive_headers_and_ignores_kernel_only_edits(self):
        directory = self.root / "cache"
        directory.mkdir()

        def compile_one(i, width, flag="-DBIAS=1"):
            src = self.root / str(i)
            folder = src / "csrc"
            folder.mkdir(parents=True)
            (folder / "tile.h").write_text(f"#define N {width}\n")
            (folder / "inner.h").write_text('#include "tile.h"\n')
            (folder / "k.asc").write_text(f"#define TILE {i}\n")
            file = folder / "unit.cpp"
            file.write_text('#include "inner.h"\nextern "C" int size() { return N + BIAS; }\n')
            with patch.dict(os.environ, HR_NATIVE_INTERMEDIATES=str(directory)):
                return Path(ascend_build._host_object(src, src, file, [flag]))

        first = compile_one(1, 256)
        correct = first.read_bytes()
        with patch.object(subprocess, "run", wraps=subprocess.run) as call:
            self.assertEqual(first, compile_one(2, 256))
            self.assertFalse(any("-c" in item.args[0] for item in call.call_args_list))
        self.assertNotEqual(first, compile_one(3, 512))
        self.assertNotEqual(first, compile_one(4, 256, "-DBIAS=3"))
        first.write_bytes(b"incomplete")
        self.assertEqual(compile_one(5, 256).read_bytes(), correct)

    def test_cache_is_bound_to_frozen_native_sources_and_macro_target(self):
        self.builder._compile = self.simulate
        job = snapshot()
        linked, root = self.builder.prepare(job)
        row = extensions.manifests(linked)["joint_op"]
        self.assertEqual(len(job.files), 3)
        self.assertEqual(len(linked.files), 4)
        self.assertEqual(extensions.checked_image(self.ws, row, build_root=root), ELF)
        source = dict(job.report(), native_build=self.builder.receipt(job, linked, root), artifacts={"a.run": row})
        self.assertTrue(verified_build(source))
        self.assertFalse(verified_build(dict(source, native_build=dict(source["native_build"], module="other"))))
        self.assertFalse(verified_build(dict(source, artifacts={"a.run": dict(row, module="other")})))
        self.assertEqual(self.builder.prepare(job), (linked, root))
        _, second = self.builder.prepare(snapshot("another_kernel"))
        self.assertNotEqual(root, second)
        self.assertEqual(self.compiles, ["joint_op", "another_kernel"])
        (root / (row["sha256"] + ".so")).write_bytes(ELF + b"changed")
        with self.assertRaises(Rejected):
            self.builder.prepare(job)

    def test_no_ambient_import_or_edited_builder(self):
        with patch.object(self.builder, "_compile") as compiler:
            for path in ("csrc/setup.py", "csrc/Makefile", "csrc/unknown.so", "kernel.asc"):
                job = Snapshot("base", (File(path, b"", b"untrusted", "add"),))
                self.assertEqual((job, None), self.builder.prepare(job))
            job = snapshot(cpp=b"// incomplete source")
            self.assertEqual((job, None), self.builder.prepare(job))
            compiler.assert_not_called()
        with self.assertRaises(Rejected):
            extensions.checked_image(SimpleNamespace(native_root=self.root), ROW)
        self.assertEqual(bundle.image_abi(ROW), "pybind11-v1")
        with (patch.object(approved, "resolve", return_value=SimpleNamespace(abi="extension-v1")),
              self.assertRaisesRegex(ValueError, "approval")):
            live.authenticate("a.run", ROW)
        with patch.object(approved, "resolve", return_value=SimpleNamespace(abi="pybind11-v1")):
            for name in ("sys", "math", "zipimport"):
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    live.authenticate("a.run", dict(ROW, module=name))

    def test_new_abi_cannot_spoof_split_or_versioned_modules(self):
        spec = extensions._receipt(ROW)
        for bad in (dict(spec, tile=128), dict(spec, binding="something"), dict(spec, kind="other"),
                    dict(spec, program={}), dict(spec, module="../name"), dict(spec, entries=["apply", "apply"]),
                    {k: v for k, v in spec.items() if k != "binding"}):
            with self.assertRaises(Rejected):
                extensions.parse(json.dumps(bad))
        row = dict(ROW, module="math", entry="sqrt", entries=["sqrt"])
        self.assertIs(live.entry_point(math, row, "a.sqrt"), math.sqrt)
        for field in ("abi", "kind", "tile", "program_abi"):
            with patch.object(math, field, 1, create=True), self.assertRaises(ValueError):
                live.entry_point(math, row, "a.sqrt")
        with self.assertRaises(ValueError):
            live.entry_point(math, dict(row, entries=["abs"]), "a.sqrt")

    def test_target_architecture_comes_from_installed_cann(self):
        folder = self.root / "aarch64-linux" / "data" / "platform_config"
        folder.mkdir(parents=True)
        (folder / "Ascend950DT_9582.ini").write_text("[version]\nNpuArch=3510\n")
        (folder / "Ascend910B1.ini").write_text("[version]\nNpuArch=2201\n")
        for soc, arch in (("ascend950dt_9582", "dav-3510"), ("Ascend910B1", "dav-2201")):
            self.assertEqual(ascend_build.architecture(self.root, {"SOC_VERSION": soc}), arch)
        with self.assertRaises(ValueError):
            ascend_build.architecture(self.root, {"SOC_VERSION": "unknown"})
        self.assertEqual(ascend_build.architecture(self.root, {"RSI_NPU_ARCH": "dav-3510"}), "dav-3510")

    def test_split_packer_works_standalone_without_runtime_imports(self):
        packer = self.root / "pack.py"
        packer.write_bytes(self.builder.packer)
        runtime = runpy.run_path(str(packer))
        row, payload = runtime["pack"](ELF, b"dev", symbol="f", blocks=2, module="rsi_fc", kind="fc", abi=1, entry="op")
        self.assertEqual(bundle.unpack(payload, row), (ELF, b"dev"))
        with self.assertRaises(ValueError):
            runtime["pack"](b"bad", b"dev", symbol="f", blocks=2, module="rsi_fc", kind="fc", abi=1, entry="op")

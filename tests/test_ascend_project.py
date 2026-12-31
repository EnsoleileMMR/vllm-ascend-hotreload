"""Verify the project route without importing Torch or pretending to execute a device kernel."""
import json
import os
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_auto_ascend_build import ELF
from vllm_ascend_hotreload.live import approved, bundle
from vllm_ascend_hotreload.managed import ascend_project, ascend_split, changes, checkout, extensions, native_build
from vllm_ascend_hotreload.managed.planner import Rejected
from vllm_ascend_hotreload.managed.restart import File, Snapshot

PROJECT = ascend_project.Project("csrc/attention/pack_rows")
PATH = "vllm_ascend/ops/caller.py"
BASE = b'''import torch

def forward(x):
    pack = getattr(torch.ops._C_ascend, "pack_rows", None)
    if pack is not None:
        return pack(x)
    return x
'''
NATIVE = {
    "definition": b'''
this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
this->Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
this->Attr("aiv_limit").AttrType(REQUIRED).Int(0);
this->AICore().AddConfig("ascend950");
OP_ADD(PackRows);
''',
    "adapter": b'''#include "../../aclnn_torch_adapter/op_api_common.h"
namespace vllm_ascend {
inline at::Tensor packRows(const at::Tensor& x) {
    auto y = at::empty_like(x);
    const int64_t budget = 1;
    EXEC_NPU_CMD(aclnnPackRows, x, budget, y);
    return y;
}
}
''',
    "kernel": b'''#include "kernel_operator.h"
#include "pack_rows_tiling_data.h"
#include "tile.h"
extern "C" __global__ __aicore__ void pack_rows(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PackRowsTilingData);
    GET_TILING_DATA(data, tiling);
    if (TILING_KEY_IS(0)) { copy(x, y, data.n, TILE); }
}
''',
    "shape": b'#include "register/op_impl_registry.h"\n',
    "schema": b'''#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(PackRowsTilingData)
TILING_DATA_FIELD_DEF(int32_t, n);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PackRows, PackRowsTilingData)
}
''',
    "layout": b'#pragma once\n#include <cstdint>\nstruct PackRowsTilingData { int32_t n; };\n',
    "tiling": b'''#include "pack_rows_shape.h"
#include "pack_rows_tiling.h"
namespace optiling {
ge::graphStatus Tile(gert::TilingContext* context) {
    PackRowsTilingData data;
    data.set_n(1);
    context->GetWorkspaceSizes(1)[0] = 0;
    context->SetTilingKey(0);
    context->SetBlockDim(1);
    auto* raw = context->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(PackRows).Tiling(Tile);
}
''',
}
TILE = PROJECT.root + "/op_kernel/tile.h"


class ProjectBuild(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.baseline = {PROJECT.paths[k]: v for k, v in NATIVE.items()}
        self.baseline.update({PATH: BASE, TILE: b"#define TILE 64\n"})
        self.grep = b"git-base:" + PATH.encode() + b"\0"
        self.workspace = SimpleNamespace(
            store=Path(tmp.name).resolve() / "store", base="git-base",
            _git=lambda cmd, *args: b"tree" if cmd == "rev-parse" else self.grep)
        read = patch.object(native_build, "_baseline", side_effect=lambda ws, paths: {
            p: self.baseline[p] for p in paths if p in self.baseline})
        read.start()
        self.addCleanup(read.stop)
        can_split = patch.object(ascend_split, "can_build", return_value=False)
        self.can_split = can_split.start()
        self.addCleanup(can_split.stop)
        self.builder = native_build.NativeBuilder.builtin(self.workspace)
        self.stages = []
        self.builder._compile = self.compiler

    def compiler(self, stage, files, inputs, root, *, module, project, split_symbol=None):
        self.assertTrue(project)
        self.stages.append({f.path: f.after for f in files})
        row = {"module": module, "entries": [PROJECT.name], "kind": "pybind11", "binding": "pybind11",
               "abi": 1, "sha256": sha256(ELF).hexdigest(), "inputs": inputs}
        payload = ELF
        if split_symbol:
            row, payload = bundle.pack(ELF, b"candidate Device", symbol=split_symbol, blocks=1,
                                       module=module, entry=PROJECT.name, kind="ascend_split",
                                       binding="ascend-split", abi=1)
            row["inputs"] = inputs
        root.mkdir(0o700)
        approved._create(root / (row["sha256"] + ".json"), json.dumps(row).encode())
        approved._create(root / (row["sha256"] + extensions.suffix(row)), payload)

    def snap(self, edits):
        return Snapshot("tree", tuple(File(p, self.baseline[p], data) for p, data in edits.items()))

    def build(self, edits, **kwargs):
        snap = self.snap(edits)
        linked, root = self.builder.prepare(snap, **kwargs)
        self.assertEqual((linked, root), self.builder.prepare(snap, **kwargs))
        receipt = self.builder.receipt(snap, linked, root)
        rows, bundle = changes.analyze_group(linked)
        self.assertEqual([(e.path, e.qualname) for e, _ in rows], [(PATH, "forward")])
        source = dict(snap.report(), native_build=receipt, artifacts=bundle["artifacts"])
        self.assertTrue(native_build.verified_build(source))
        row = extensions.manifests(linked)[PROJECT.module]
        self.assertEqual(row["inputs"], {p: sha256(v).hexdigest() for p, v in
                                        {**self.baseline, **edits}.items() if p != PATH})
        return source

    def test_header_only_routes_guarded_lookup_and_preserves_rollback_source(self):
        source = self.build({TILE: b"#define TILE 32\n"})
        self.assertEqual(len(self.stages), 1)
        stage = self.stages[0]
        self.assertEqual(stage[TILE], b"#define TILE 32\n")
        self.assertNotIn(PROJECT.paths["definition"], stage)
        self.assertNotIn(PATH, stage)
        self.assertNotIn(b"EXEC_NPU_CMD", stage[PROJECT.paths["adapter"]])
        self.assertNotIn(b"IMPL_OP_OPTILING", stage[PROJECT.paths["tiling"]])
        device = stage[PROJECT.paths["kernel"]]
        self.assertIn(source["native_build"]["device_symbol"].encode() + b"<<<blocks", device)
        self.assertNotIn(b"GM_ADDR tiling", device)
        self.assertEqual(self.baseline[PATH], BASE)
        self.assertEqual(list(source["artifacts"]), ["vllm_ascend.ops.caller._hr_pack_rows"])
        for field, value in (("project", "csrc/moe/pack_rows"), ("device_symbol", "old"),
                             ("recipe_sha256", "1" * 64), ("module", "old")):
            altered = deepcopy(source)
            altered["native_build"][field] = value
            self.assertFalse(native_build.verified_build(altered))
        altered = deepcopy(source)
        altered["native_build"]["linked"][-1]["target"] = "f" * 64
        self.assertFalse(native_build.verified_build(altered))

    def test_host_tiler_and_device_have_isolated_images_and_reusable_host(self):
        recipes = []
        for key, old, new in (("adapter", b"budget = 1;", b"budget = 4;"),
                              ("tiling", b"SetBlockDim(1)", b"SetBlockDim(2)"),
                              ("kernel", b"data.n, TILE", b"data.n, TILE / 2"),
                              ("kernel", b"data.n, TILE", b"data.n, TILE / 4")):
            recipes.append(self.build({PROJECT.paths[key]: NATIVE[key].replace(old, new)})["native_build"])
        self.assertEqual(len(self.stages), 4)
        self.assertEqual(len({r["device_symbol"] for r in recipes}), 4)
        self.assertEqual(len({r["key"] for r in recipes}), 4)
        host = PROJECT.paths["tiling"]
        self.assertEqual(self.stages[2][host], self.stages[3][host])
        self.assertIn(b"SetBlockDim(2)", self.stages[1][host])

    def test_split_build_separates_receipts_for_identical_inputs_and_checks_device(self):
        edits = {TILE: b"#define TILE 32\n"}
        merged = self.build(edits)["native_build"]
        self.can_split.return_value = True
        source = self.build(edits)
        split = source["native_build"]
        self.assertEqual(split["device_symbol"], merged["device_symbol"])
        self.assertNotEqual(split["recipe_sha256"], merged["recipe_sha256"])
        self.assertNotEqual(split["key"], merged["key"])
        self.assertEqual(len(self.stages), 2)
        self.assertNotIn(b"<<<", self.stages[-1][PROJECT.paths["kernel"]])
        self.assertIn(b"aclrtLaunchKernelWithHostArgs", self.stages[-1][PROJECT.paths["tiling"]])
        for key, value in (("symbol", "unknown"), ("blocks", 2), ("binary_sha256", "invalid")):
            altered = deepcopy(source)
            next(iter(altered["artifacts"].values()))["program"][key] = value
            self.assertFalse(native_build.verified_build(altered))
        self.assertFalse(native_build.verified_build(dict(source, native_build=merged)))

    def test_unresolved_callers_and_registration_never_reach_compilation(self):
        snap = self.snap({TILE: b"#define TILE 32\n"})
        with self.assertRaises(Rejected):
            self.builder.prepare(snap, allow_callers=False)
        for bad in (BASE.replace(b"pack(x)", b"pack.out(x)"), BASE.replace(b"pack(x)", b"pack(x) + pack(x)"),
                    BASE.replace(b"forward(x)", b"forward(x, torch)")):
            self.baseline[PATH] = bad
            with self.assertRaises(Rejected):
                self.builder.prepare(snap)
        self.baseline[PATH] = BASE
        self.grep += b"git-base:vllm_ascend/ops/other.py\0"
        with self.assertRaises(Rejected):
            self.builder.prepare(snap)
        self.assertFalse(self.stages)
        explicit = b"from hr_ascend_pack_rows import pack_rows\ndef forward(x): return pack_rows(x)\n"
        source = self.build({TILE: b"#define TILE 31\n", PATH: explicit}, allow_callers=False)
        self.assertNotIn(PATH, {f["path"] for f in source["native_build"]["linked"]})

    def test_dynamic_raw_scratch_uses_current_allocator_and_matching_launch_slot(self):
        tile, kernel = PROJECT.paths["tiling"], PROJECT.paths["kernel"]
        edits = {tile: NATIVE["tiling"].replace(b"[0] = 0", b"[0] = sizeof(float) * data.n"),
                 kernel: NATIVE["kernel"].replace(b"copy(x, y,", b"copy(x, y, workspace,")}
        self.build(edits)
        host, device = self.stages[-1][tile], self.stages[-1][kernel]
        self.assertIn(b"context.workspace > 0 && context.workspace <= INT64_MAX", host)
        self.assertIn(b"t0.options().dtype(at::kByte)", host)
        self.assertIn(b"recordStream(scratch.storage().data_ptr(), current)", host)
        self.assertIn(b"hr_run_pack_rows(p0, p1, p2, key,", host)
        self.assertIn(b"GM_ADDR workspace, uint32_t hr_key", device)
        self.assertIn(b"(uint8_t *)p2, hr_key", device)

    def test_incomplete_scratch_protocol_does_not_compile(self):
        tile, kernel = PROJECT.paths["tiling"], PROJECT.paths["kernel"]
        scratch = NATIVE["kernel"].replace(b"copy(x, y,", b"copy(x, y, workspace,")
        requested = NATIVE["tiling"].replace(b"[0] = 0", b"[0] = 256")
        for host, dev in ((NATIVE["tiling"], scratch),
                          (requested.replace(b"= 256;", b"= 256; context->GetWorkspaceSizes(1)[1] = 32;"), scratch),
                          (requested.replace(b"WorkspaceSizes(1)", b"WorkspaceSizes(2)"), scratch),
                          (requested, scratch.replace(b"y, workspace,", b"y, GetUserWorkspace(workspace),"))):
            with self.subTest(host=host, dev=dev), self.assertRaises(Rejected):
                self.builder.prepare(self.snap({tile: host, kernel: dev}))
        self.assertFalse(self.stages)

    def test_new_helper_header_and_existing_kernel_are_one_revision(self):
        path = PROJECT.paths["kernel"]
        helper = PROJECT.root + "/op_kernel/new_policy.hpp"
        kernel = b'#include "new_policy.hpp"\n' + NATIVE["kernel"].replace(b", TILE);", b", NEW_TILE);")
        add = File(helper, b"", b"#define NEW_TILE 32\n", "add")
        modify = File(path, self.baseline[path], kernel)
        for order in ((add, modify), (modify, add)):
            snap = Snapshot("tree", order)
            linked, root = self.builder.prepare(snap)
            receipt = self.builder.receipt(snap, linked, root)
            source = dict(snap.report(), native_build=receipt, artifacts=changes.analyze_group(linked)[1]["artifacts"])
            self.assertTrue(native_build.verified_build(source))
            header = next(row for row in source["files"] if row["path"] == helper)
            header.pop("operation")
            header["base"] = "a" * 64
            self.assertFalse(native_build.verified_build(source))
        self.assertEqual(len(self.stages), 1)
        self.assertEqual(self.stages[0][helper], add.after)
        with self.assertRaises(Rejected):
            self.builder.prepare(Snapshot("tree", (add, File(TILE, self.baseline[TILE], b"#define TILE 8\n"))))

    def test_unsupported_edits_cannot_hide_in_a_verified_project(self):
        edits = [(TILE, b"TORCH_LIBRARY_IMPL(legacy, m) {}"),
                 (PROJECT.paths["layout"], NATIVE["layout"].replace(b"int32_t", b"float")),
                 (PROJECT.paths["tiling"], NATIVE["tiling"].replace(b"[0] = 0", b"[0] = 8")),
                 (PROJECT.paths["kernel"], NATIVE["kernel"] + b"\nREGISTER_CUSTOM_OP(legacy);")]
        for path, data in edits:
            with self.subTest(path=path), self.assertRaises(Rejected):
                self.builder.prepare(self.snap({path: data}))
        self.assertFalse(self.stages)
        for path in (PROJECT.paths["definition"], PROJECT.root + "/op_host/custom.cpp"):
            snap = Snapshot("tree", (File(path, b"old", b"new"),))
            self.assertEqual((snap, None), self.builder.prepare(snap))

    def test_new_complete_project_uses_the_ordinary_python_import(self):
        after = b"from row_math_ext import pack_rows\ndef forward(x): return pack_rows(x)\n"
        files = tuple(File(p, b"", s, "add") for p, s in self.baseline.items() if p != PATH)
        self.baseline = {PATH: b"def forward(x): return x\n"}
        snap = Snapshot("tree", (*files, File(PATH, self.baseline[PATH], after)))
        linked, root = self.builder.prepare(snap, allow_callers=False)
        self.assertIsNotNone(root)
        self.assertEqual((linked, root), self.builder.prepare(snap, allow_callers=False))
        self.assertEqual(len(self.stages), 1)
        self.assertNotIn(PROJECT.paths["definition"], self.stages[0])
        receipt = self.builder.receipt(snap, linked, root)
        self.assertEqual(receipt["module"], "row_math_ext")
        self.assertEqual(receipt["project"], PROJECT.root)
        self.assertNotIn("linked", receipt)
        edits, bundle = changes.analyze_group(linked)
        self.assertEqual([e.qualname for e, _ in edits], ["forward"])
        source = dict(snap.report(), native_build=receipt, artifacts=bundle["artifacts"])
        self.assertTrue(native_build.verified_build(source))
        for change in ({"operation": "modify"}, {"base": "a" * 64}, {"target": "9" * 64}):
            altered = deepcopy(source)
            altered["files"][0].update(change)
            self.assertFalse(native_build.verified_build(altered))
        source["files"].pop()  # No Python call was included.
        self.assertFalse(native_build.verified_build(source))

    def test_incomplete_new_project_or_hidden_registration_never_compiles(self):
        files = tuple(File(p, b"", s, "add") for p, s in self.baseline.items() if p != PATH)
        caller = File(PATH, BASE, b"from other_ext import pack_rows\ndef forward(x): return pack_rows(x)\n")
        self.baseline = {PATH: BASE}
        with self.assertRaises(Rejected):
            self.builder.prepare(Snapshot("tree", files))
        for part in (files[1:], (*files[1:], File(files[0].path, b"base", files[0].after))):
            snap = Snapshot("tree", (*part, caller))
            self.assertEqual(self.builder.prepare(snap), (snap, None))
        for key in ("definition", "kernel"):
            bad = tuple(File(f.path, b"", f.after + b"\nTORCH_LIBRARY_IMPL(o, m) {}", "add")
                        if f.path == PROJECT.paths[key] else f for f in files)
            with self.assertRaises(Rejected):
                self.builder.prepare(Snapshot("tree", (*bad, caller)))
        self.assertFalse(self.stages)


class NativeCheckout(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.package = root / "wheel" / "vllm_ascend"
        self.package.mkdir(parents=True)
        (self.package / "__init__.py").write_bytes(b"raise AssertionError('no import')")
        self.native = self.package.parent / "csrc"
        self.dest = root / "edit"

    def write(self, name, data=b"source"):
        file = self.native / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)

    def test_native_tree_uses_only_regular_first_party_sources(self):
        files = ("torch_binding.cpp", "aclnn_torch_adapter/op_api_common.h", "attention/pack/op_kernel/pack.cpp")
        ignored = ("scripts/template.cpp", "build/cache.hpp", "third_party/kernel.h", "setup.py", "build.sh",
                   ".git/config", "register.so", "CMakeLists.txt")
        for path in (*files, *ignored):
            self.write(path)
        if os.name == "posix":
            (self.native / "linked.h").symlink_to(self.package / "__init__.py")
            (self.native / "linked").symlink_to(self.native / "attention")
        with patch.object(checkout, "_locate", return_value=self.package), patch.object(checkout, "_git") as git:
            report = checkout.initialize(self.dest)
        self.assertEqual(report["packages"]["vllm_ascend"]["native"]["files"], len(files))
        self.assertIn("csrc", next(c.args for c in git.call_args_list if c.args[1] == "add"))
        copied = self.dest / "csrc"
        self.assertEqual({p.relative_to(copied).as_posix() for p in copied.rglob("*") if p.is_file()}, set(files))
        (copied / files[-1]).write_bytes(b"new")
        self.assertEqual((self.native / files[-1]).read_bytes(), b"source")

    def test_absent_and_over_budget_native_sources_leave_python_usable(self):
        self.write("torch_binding.cpp")
        self.assertIsNone(checkout._snapshot_native(self.package, self.dest))
        self.write("aclnn_torch_adapter/op_api_common.h")
        with (patch.object(checkout, "_locate", return_value=self.package), patch.object(checkout, "_git") as git,
              patch.object(checkout, "_NATIVE_BYTES", 8)):
            report = checkout.initialize(self.dest)
        self.assertEqual(report["packages"]["vllm_ascend"]["native"]["files"], 0)
        self.assertNotIn("csrc", next(c.args for c in git.call_args_list if c.args[1] == "add"))
        self.assertFalse((self.dest / "csrc").exists())
        self.assertTrue((self.dest / "vllm_ascend/__init__.py").is_file())

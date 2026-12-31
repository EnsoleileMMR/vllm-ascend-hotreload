"""Complete native task, separate build caches, a single validated snapshot."""
import copy
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend_hotreload.live import approved
from vllm_ascend_hotreload.managed import extensions
from vllm_ascend_hotreload.managed.native_build import NativeBuilder, verified_build
from vllm_ascend_hotreload.managed.planner import Rejected, digest
from vllm_ascend_hotreload.managed.restart import File, Snapshot
from .test_auto_ascend_build import ELF


def pair(edit=b"one", extra=()):
    files = [File("vllm_ascend/ops/forward.py", b"def run(x): return x",
                  b"from packed import pack\nfrom gated import gate\ndef run(x): return gate(pack(x))\n")]
    for root, entry in [("a", "pack"), ("b", "gate")]:
        export = f'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{ m.def("{entry}", &call); }}'
        files.append(File(f"csrc/{root}/host.cpp", b"", export.encode(), "add"))
        files.append(File(f"csrc/{root}/device/k.asc", b"", edit if root=="a" else b"two", "add"))
    return Snapshot("base", (*files, *extra))


class MultiNative(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = SimpleNamespace(store=Path(temp.name).resolve()/"store", native_root=None)
        self.builder = NativeBuilder.builtin(self.work)
        self.jobs = []
        p = patch.object(self.builder, "_compile", self.compile)
        p.start()
        self.addCleanup(p.stop)

    def compile(self, stage, files, inputs, root, *, module):
        self.jobs.append(module)
        data = ELF + root.name.encode()
        key = sha256(data).hexdigest()
        row = {"module":module, "entries":["pack" if module=="packed" else "gate"], "inputs":inputs,
               "kind":"pybind11", "binding":"pybind11", "abi":1, "sha256":key}
        root.mkdir(0o700)
        approved._create(root/(key+".json"), json.dumps(row).encode())
        approved._create(root/(key+".so"), data)

    def test_independent_keys_and_full_authentication(self):
        snap = pair(extra=(File("csrc/config.h", b"", b"#define W 1024", "add"),))
        linked, roots = self.builder.prepare(snap)
        images = extensions.manifests(linked)
        self.assertEqual(set(roots), {"packed", "gated"})
        src = dict(snap.report(), native_build=self.builder.receipt(snap, linked, roots), artifacts=images)
        self.assertTrue(verified_build(src))
        for name, row in images.items():
            self.assertIn("csrc/config.h", row["inputs"])
            self.assertEqual(extensions.checked_image(self.work, row, build_root=roots),
                             ELF+roots[name].name.encode())
            with self.assertRaises(Rejected):
                extensions.checked_image(self.work, row, build_root={})
        for mutate in [lambda s:s["artifacts"].pop("gated"),
                       lambda s:s["artifacts"]["gated"]["inputs"].pop("csrc/config.h"),
                       lambda s:s["files"].pop(),
                       lambda s:s["native_build"]["units"]["packed"].update(key="0"*64),
                       lambda s:s["native_build"]["units"]["packed"].update(linked=[{}]),
                       lambda s:s["files"].append(File("csrc/hidden.cc", b"a", b"b").manifest())]:
            changed = copy.deepcopy(src)
            mutate(changed)
            changed["native_build"]["key"] = digest(changed["native_build"]["units"])
            self.assertFalse(verified_build(changed))

    def test_incremental(self):
        _, a = self.builder.prepare(pair())
        _, b = self.builder.prepare(pair(b"tuned"))
        self.assertEqual(self.jobs, ["gated", "packed", "packed"])
        self.assertNotEqual(a["packed"], b["packed"])
        self.assertEqual(a["gated"], b["gated"])

    def test_rejects_ambiguous_or_unbound_sources_before_build(self):
        for file in [File("csrc/other/k.asc", b"", b"extra", "add"),
                     File("csrc/b/nested/host.cpp", b"", pair().files[1].after, "add"),
                     File("csrc/b/binding.cpp", b"", pair().files[1].after, "add"),
                     File("csrc/unsafe.hpp", b"", b"TORCH_LIBRARY(demo, m) {}", "add")]:
            with self.assertRaises(Rejected):
                self.builder.prepare(pair(extra=(file,)))
        self.assertFalse(self.jobs)

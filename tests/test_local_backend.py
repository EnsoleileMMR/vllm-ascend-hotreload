"""Local backend imports at verified launch boundaries."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.managed import changes, restart, source


class BackendImport(unittest.TestCase):
    body = "class Layer:\n    def forward(self, x):\n        import torch_npu\n        return torch_npu.op(x)\n"

    def test_live_entry(self):
        path = "vllm_ascend/layer.py"
        updated = self.body.replace("op(x)", "fast(x)")
        edit, = source.analyze_all(path, self.body, updated, complete=True)
        prepare = source.method_factory(edit.identity(), edit.source)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "layer.py"
            f.write_text(self.body, encoding="utf-8")
            mod = types.ModuleType(edit.module)
            backend = types.ModuleType("torch_npu")
            backend.op, backend.fast = lambda x: x, lambda x: x + 1
            with patch.dict(sys.modules, {mod.__name__: mod, "torch_npu": None}):
                exec(compile(self.body, str(f), "exec"), vars(mod))
                method = mod.Layer().forward
                with self.assertRaisesRegex(ValueError, "not loaded"):
                    prepare(method)
                sys.modules["torch_npu"] = backend
                self.assertEqual(prepare(method)(method, 3), 4)
                self.assertEqual(method(3), 3)

    def test_no_backend_registration(self):
        for item in ("torch_npu._inductor", "torch_npu, other"):
            with self.assertRaises(source.Rejected):
                source.analyze_all("vllm_ascend/layer.py", self.body, self.body.replace("import torch_npu", "import " + item), complete=True)

    def test_paths_shared_within_resolution(self):
        before = b"class Layer:\n    def forward(self,x): return x\n    def compute(self,x): return x\n"
        after = before.replace(b"return x", b"return x + 1")
        update = restart.Snapshot("a"*40, (restart.File("vllm_ascend/layer.py", before, after),))
        with patch.object(changes, "call_paths", wraps=changes.call_paths) as walks:
            entries, _ = changes.analyze_group(update)
        self.assertEqual(len(entries), 2)
        for boundary in (changes._GRAPH, changes._STEP):
            self.assertEqual(sum(call.args[1] is boundary for call in walks.call_args_list), 2)


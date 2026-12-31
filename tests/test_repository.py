"""Check archived evidence and cross-directory references without an NPU."""
import ast
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Repository(unittest.TestCase):
    def test_archived_evidence(self):
        raw = subprocess.check_output([sys.executable, "-B", "audit_v4.py"], cwd=ROOT)
        reference = (ROOT / "docs/V4-results.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(raw), json.loads(reference))

    def test_registry_matches_documentation(self):
        from tools.registry_export import rows

        with (ROOT / "docs/bindings.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            self.assertEqual(list(reader), [list(map(str, row)) for row in rows()])

    def test_document_links(self):
        for directory in (ROOT, ROOT / "docs", ROOT / "benchmarks"):
            for doc in directory.glob("*.md"):
                # Triton launch syntax kernel[grid](...) is code, not a link.
                prose = re.sub(r"(?ms)^`{3}[^\n]*\n.*?^`{3}[ \t]*$", "", doc.read_text(encoding="utf-8"))
                prose = re.sub(r"`[^`\n]+`", "", prose)
                for link in re.findall(r"\]\(([^)]+)\)", prose):
                    if link.startswith(("https:", "http:", "#")):
                        continue
                    target = doc.parent / link.split("#")[0]
                    self.assertTrue(target.exists(), f"{doc.name}: missing {link}")

    def test_worker_and_job_modules(self):
        package = ROOT / "vllm_ascend_hotreload"
        tree = ast.parse((package / "product.py").read_text(encoding="utf-8"))
        worker, = [k.value.value for k in ast.walk(tree)
                   if isinstance(k, ast.keyword) and k.arg == "worker_extension_cls"]
        module, cls = worker.rsplit(".", 1)
        source = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        self.assertIn(cls, [n.name for n in ast.parse(source.read_text(encoding="utf-8")).body
                            if isinstance(n, ast.ClassDef)])
        shell = (ROOT / "run.sh").read_text(encoding="utf-8")
        jobs = re.search(r'case "\$job" in ([a-z0-9_|]+)\)', shell).group(1)
        for job in jobs.split("|") + ["integrity"]:
            self.assertTrue((ROOT / "benchmarks" / (job + ".py")).is_file(), job)

    def test_runtime_does_not_import_test_tools(self):
        for path in (ROOT / "vllm_ascend_hotreload").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], {"tests", "tools", "benchmarks"}, str(path))

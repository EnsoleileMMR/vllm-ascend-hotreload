"""Materialize an immutable, timing-only reference from the pinned upstream tree.

Run from the repository root, with a new output directory. Only the compatibility
fixes, monotonic clocks and extra receipt fields are applied to this side.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

REV = "9b231f89b1f27e05727900d163d6ec8569eafe1d"
PKG = "vllm_ascend_hotreload"


def annotate(path,items):
    raw=path.read_text(encoding="utf-8")
    for a,b in items:
        if raw.count(a)!=1:
            raise ValueError((path,a,raw.count(a)))
        raw=raw.replace(a,b)
    path.write_text(raw,encoding="utf-8")

def times(package):
    common = [
        ('from .plan import classify','from . import tx_metrics\nfrom .plan import classify'),
        ('async def ranks(', '@tx_metrics.event("rpc")\nasync def ranks('),
        ('async def verify(', '@tx_metrics.event("verify")\nasync def verify('),
        ('async def _batch(', '@tx_metrics.event("wave")\nasync def _batch('),
        ('async def _change(', '@tx_metrics.scope\nasync def _change('),
        ('    c.gate.open = False\n    try:\n        await asyncio.wait_for(c.gate.idle.wait()', '    c.gate.open = False\n    c.gate_closed_ns = tx_metrics.clock()\n    try:\n        await asyncio.wait_for(c.gate.idle.wait()'),
        ('        out["executor_fence_s"] =', '        out["admission_closed_ns"] = tx_metrics.clock() - c.gate_closed_ns\n        out["executor_fence_s"] ='),
        ('        for role in dispatch:\n            _check_execution(', '        judge_started = tx_metrics.clock()\n        for role in dispatch:\n            _check_execution('),
        ('        if not undo and definitions:\n            sealed =', '        out["judge_ns"] = tx_metrics.clock() - judge_started\n        if not undo and definitions:\n            sealed ='),
    ]
    annotate(package/'live/transaction.py', common)
    annotate(package/'managed/controller.py', [
        ('from .ipc import MAX_IN', 'from ..live import tx_metrics\nfrom .ipc import MAX_IN'),
        ('    async def handle(self, msg):', '    @tx_metrics.controller\n    async def handle(self, msg):')
    ])
    annotate(package/'live/worker.py',[
        ('from .graph import Graphs','from . import tx_metrics\nfrom .graph import Graphs'),
        ('    def run(self, action, data):','    @tx_metrics.compilation\n    def run(self, action, data):'),
        ('            return self._start_probe()', '            t = time.perf_counter_ns()\n            result = self._start_probe()\n            return {**result, "local_spans": {"probe_install": time.perf_counter_ns() - t}}'),
        ('            self.probes.close()','            t = time.perf_counter_ns()\n            self.probes.close()'),
        ('            return {"scores": self.scores, "graph": self.graphs.snapshot()}', '            took = time.perf_counter_ns() - t\n            return {"scores": self.scores, "graph": self.graphs.snapshot(), "local_spans": {"probe_clean": took}}'),
        ('            self.pending.seal()\n            return self.status()', '            t = time.perf_counter_ns()\n            self.pending.seal()\n            return {"local_spans": {"probe_clean": time.perf_counter_ns() - t}, **self.status()}'),
        ('                self.pending.install()\n                self.active = self.pending', '                ti = time.perf_counter_ns()\n                self.pending.install()\n                binding_elapsed = time.perf_counter_ns()-ti\n                self.active = self.pending'),
        ('            self.stage = "installed"\n            return {}', '            self.stage = "installed"\n            return {"local_spans": {"bind_including_probe": binding_elapsed}} if self.pending is not None else {}'),
        ('            if self.plan.recapture:\n                if self.pending is None:', '            tr = time.perf_counter_ns()\n            if self.plan.recapture:\n                if self.pending is None:'),
        ('            self.stage = "built"\n            return self.status()', '            self.stage = "built"\n            return {"local_spans": {"graph": time.perf_counter_ns() - tr if self.plan.recapture else 0}, **self.status()}')
    ])


def materialize(dest):
    dest.mkdir(parents=True, exist_ok=False)
    tracked = subprocess.check_output(["git","ls-tree","-r","--name-only",REV,"--",PKG]).decode().splitlines()
    # Use git archive once, without changing the checkout or a running deployment.
    import io
    import tarfile
    buf = io.BytesIO(subprocess.check_output(["git","archive","--format=tar",REV,PKG]))
    with tarfile.open(fileobj=buf) as archive:
        for m in archive:
            if m.isfile() and m.name in tracked:
                target = dest/m.name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.extractfile(m).read())
    package = dest/PKG
    source = Path(PKG)
    for name in ("live/tx_metrics.py", "live/discovery.py","live_scheduler.py","managed/pd_transfer.py"):
        (package/name).write_bytes((source/name).read_bytes().replace(b"\r\n",b"\n"))
    # The fixed A build predates the opt-out of request tracing. Timing was
    # enabled on both sides. Reproduce that exact file for offline audits.
    annotate(package/"live/tx_metrics.py", [
        ('        if not _enabled():\n            return await change(c, spec, undo, reject_rank, out, **options)\n', '')
    ])
    runtime = "live/graph_runtime.py"
    ref = (package/runtime).read_text(encoding="utf-8").split("def lifecycle(")[0]
    new = (source/runtime).read_text(encoding="utf-8")
    (package/runtime).write_text(ref+new[new.index("def _standalone_npu_pool("):], encoding="utf-8")
    times(package)
    summary = {}
    for path in package.rglob("*.py"):
        content = path.read_bytes().replace(b"\r\n",b"\n")
        compile(content, str(path), "exec")
        path.write_bytes(content)
        summary[path.relative_to(dest).as_posix()]=hashlib.sha256(content).hexdigest()
    (dest/"reference.json").write_text(json.dumps({"base": REV,"sha256":summary},sort_keys=True,indent=2))
    print(len(summary), "files compiled")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest",type=Path)
    materialize(cli.parse_args().dest)

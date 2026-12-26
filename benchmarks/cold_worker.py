"""Independent cold-B reference. Install once after load_model, before cache profiling / capture.

Use only via --worker-extension-cls benchmarks.cold_worker.ColdExtension in an isolated
benchmark. No admin routes, mutation RPC, hot-reload transactions or code received over HTTP.
"""

import json
import os
from pathlib import Path

from vllm_ascend_hotreload.live.sites import discover, python_binding
from vllm_ascend_hotreload.live.native import native_binding


def install(runner, spec):
    if set(spec) != {"kind", "site", "variant"}:
        raise ValueError("one fixed candidate is required")
    kind, site, variant = (spec[k] for k in ("kind", "site", "variant"))
    from vllm_ascend_hotreload.live import hc_native, packages
    if packages.signed(variant):
        result = packages.build(kind, site, variant, discover(runner).get(site))
    elif kind == "native" and site == hc_native.SITE:
        result = hc_native.prepare(site, variant)
    elif kind == "triton":
        from vllm_ascend_hotreload.triton_live import prepare
        result = prepare(site, variant)
    elif kind in ("python", "native"):
        target = discover(runner)[site]
        factory = python_binding if kind == "python" else native_binding
        result = factory(target, site, variant)
    else:
        raise ValueError("use native vLLM startup flags for scheduler limits")
    result.install()
    return result


class ColdExtension:
    def init_worker_extension(self):
        import torch
        path = Path(os.environ["RSI_COLD_SPEC"])
        spec = json.loads(path.read_text(encoding="utf8"))
        record = Path(os.environ["RSI_COLD_RESULTS"]) / f"cold-rank-{self.rank}.json"
        load = self.load_model

        def load_and_install(*args, **kwargs):
            result = load(*args, **kwargs)
            with torch.inference_mode():
                candidate = install(self.model_runner, spec)
            self._cold_candidate = candidate
            with record.open("x") as f:
                json.dump({"rank": self.rank, "pid": os.getpid(), "spec": spec,
                           "digest": candidate.digest, "initial": candidate.stats()}, f)
            return result

        self.load_model = load_and_install
        self._cold_record = record

    def destroy_worker_extension(self):
        if hasattr(self, "_cold_candidate"):
            with self._cold_record.with_suffix(".final.json").open("x") as f:
                json.dump(self._cold_candidate.stats(), f)

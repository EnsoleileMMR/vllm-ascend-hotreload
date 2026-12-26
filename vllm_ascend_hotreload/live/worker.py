"""One transaction participant per NPU Worker. RPC actions are versioned and ordered."""

import hashlib
import logging
import os
from pathlib import Path
import time

from .graph import Graphs
from . import hc_native, packages
from .sites import Binding, discover, python_binding
from .native import catalog, native_binding
from .plan import classify


def _metadata(items):
    import torch
    rows = []

    def collect(obj):
        if torch.is_tensor(obj):
            rows.append((obj.data_ptr(), tuple(obj.size()), tuple(obj.stride()), str(obj.dtype), str(obj.device)))
        elif isinstance(obj, (list, tuple, dict)):
            for child in obj.values() if isinstance(obj, dict) else obj:
                collect(child)

    for item in items:
        collect(item)
    return {"count": len(rows), "hash": hashlib.sha256(repr(rows).encode()).hexdigest()}


def _resources(runner):
    import torch
    from vllm.distributed.parallel_state import get_tp_group
    group = get_tp_group()
    return {"pid": os.getpid(), "model": id(runner.get_model()), "device": torch.npu.current_device(),
            "group": id(group.device_group), "world": group.world_size,
            "weights": _metadata(runner.get_model().parameters()),
            "kv": _metadata(runner.kv_caches)}


def _memory():
    import torch
    rss = Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0]
    return {"rss_kb": int(rss), "fds": len(os.listdir("/proc/self/fd")),
            "allocated": torch.npu.memory_allocated(), "reserved": torch.npu.memory_reserved(),
            "peak": torch.npu.max_memory_allocated()}


class Participant:
    def __init__(self, worker):
        self.worker = worker
        self.runner = r = worker.model_runner
        config = r.vllm_config
        self.compiled = int(config.compilation_config.mode.value) != 0
        self.sites = discover(r)
        self.graphs = Graphs(r)
        self.epoch = 0
        self.active = self.active_plan = None
        self.tx = self.pending = self.before = self.plan = None
        self.stage = "clean"
        self.capture_hits = 0
        self.recordings = None
        self.observer = None
        self.testing = os.getenv("RSI_LIVE_TESTING") == "1"
        self.graph_limit = int(os.getenv("RSI_LIVE_MAX_REBUILDS", "256"))
        self.rss_limit_kb = int(os.getenv("RSI_LIVE_MAX_RSS_MIB", "0")) * 1024
        if min(self.graph_limit, self.rss_limit_kb) < 0:
            raise ValueError("invalid resource limit")

    def status(self):
        a = self.active
        if isinstance(a, Binding):
            self._owner(a.site)
        return dict(epoch=self.epoch, stage=self.stage, compiled=self.compiled,
                    graph_limit=self.graph_limit, rss_limit_kb=self.rss_limit_kb,
                    active=None if a is None else {"site": a.site, "variant": a.variant,
                                                   "digest": a.digest, "stats": a.stats()},
                    capture_hits=self.capture_hits, recordings=self.recordings, graph=self.graphs.snapshot(),
                    resources=_resources(self.runner), memory=_memory())

    def describe(self, prefix, after=""):
        from vllm_ascend_hotreload.triton_live import variants, active_variants
        matches = {s: t.describe() for s, t in self.sites.items() if s.startswith(prefix)}
        page = [s for s in sorted(matches) if s > after]
        return {"total": len(matches), "sites": {s: matches[s] for s in page[:200]},
                "next_after": page[199] if len(page) > 200 else None,
                "triton_recipes": variants(), "loaded_owners": active_variants(), "native": list(catalog()),
                "native_kernels": {hc_native.SITE: list(hc_native.catalog())}}

    def _owner(self, site):
        expected = self.sites.get(site)
        current = discover(self.runner).get(site)
        if current is None or expected is None or current.owner is not expected.owner:
            raise ValueError("call owner missing, shared or replaced")
        return expected

    def _classify(self, spec):
        from vllm_ascend_hotreload.triton_live import active_variants, in_model as model_kernel
        site, kind, variant = spec["site"], spec["kind"], spec["variant"]
        signed = packages.signed(variant)
        if kind == "native" and site == hc_native.SITE:
            if site not in active_variants() or (not signed and variant not in hc_native.catalog()):
                raise ValueError("unavailable native kernel")
            in_model = True
        elif kind == "triton":
            owners = active_variants()
            if site not in owners or (not signed and variant not in owners[site]):
                raise ValueError("unregistered kernel")
            in_model = model_kernel(site)
        else:
            if site not in self.sites:
                raise ValueError("unknown, ambiguous or unsupported call target")
            in_model = self._owner(site).in_model
            if kind == "native" and not signed and variant not in catalog():
                raise ValueError("native package not pinned")
            if kind == "python" and not signed:
                python_binding(self.sites[site], site, variant, testing=self.testing)
        if signed:
            grant = packages.approved.resolve(kind, site, variant)
            if kind == "native" and (grant.abi in hc_native.KINDS) != (site == hc_native.SITE):
                raise ValueError("wrong approved native ABI for site")
        result = classify(kind, site, variant, in_model=in_model, graphs=self.graphs.plan,
                          compiled=self.compiled)
        if result.recapture:
            import torch
            if not callable(getattr(torch.npu, "is_current_stream_capturing", None)):
                raise ValueError("missing on-stream recording detection")
            if not self.graphs.breakable and not callable(getattr(self.graphs.manager, "_capture_stream", None)):
                raise ValueError("missing per-bucket recording hook")
        if result.recapture and self.graphs.rebuilds + 2 > self.graph_limit:
            raise ValueError("no remaining graph budget for a trial and its restoration")
        if result.recapture and self.graphs.plan and os.getenv("TASK_QUEUE_ENABLE") != "0":
            raise ValueError("live graph rebuild requires TASK_QUEUE_ENABLE=0")
        if self.rss_limit_kb and _memory()["rss_kb"] >= self.rss_limit_kb:
            raise ValueError("Worker RSS too high for a new trial")
        return result

    def _candidate(self, plan):
        if plan.kind == "native" and plan.site == hc_native.SITE and not packages.signed(plan.variant):
            return hc_native.prepare(plan.site, plan.variant)
        if packages.signed(plan.variant):
            return packages.build(plan.kind, plan.site, plan.variant, self.sites.get(plan.site))
        if plan.kind == "triton":
            from vllm_ascend_hotreload.triton_live import prepare
            return prepare(plan.site, plan.variant)
        target = self.sites[plan.site]
        if plan.kind == "native":
            return native_binding(target, plan.site, plan.variant)
        return python_binding(target, plan.site, plan.variant, testing=self.testing)

    def _start_probe(self):
        """Temporary logits observation, entirely outside graph capture."""
        import torch
        if self.observer:
            raise RuntimeError("probe already active")
        self.scores = []
        self.graphs.replays.clear()

        def record(logits):
            if logits is None:
                return logits
            values = logits.float().cpu()
            if not torch.isfinite(values).all().item():
                self.scores.append("nonfinite")
            else:
                self.scores.append(hashlib.sha256(values.numpy().tobytes()).hexdigest())
            return logits

        from .sites import Target
        self.observer = Binding(Target(self.runner.model, "compute_logits", False),
                                "logits", "probe", record)
        self.observer.install()
        return {}

    def _recapture(self):
        candidate = self.active
        hits = candidate.calls if candidate else 0
        with self.graphs.recordings(candidate) as counts:
            self.graphs.recapture()
        self.recordings = counts
        self.capture_hits = candidate.calls - hits if candidate else 0
        if candidate is not None and not self.graphs.breakable:
            shapes = {str(desc.num_tokens) for desc in self.graphs.plan}
            if (not counts or set(counts) != shapes or any(v <= 0 for v in counts.values())
                    or sum(counts.values()) > self.capture_hits):
                raise ValueError("missing on-stream recording evidence after rebuild")

    def run(self, action, data):
        import torch
        if action == "sites":
            return self.describe(data["prefix"], data.get("after", ""))
        if action == "plan":
            return self._classify(data).to_dict()
        torch.npu.synchronize()
        if action == "status":
            return self.status()
        if action == "audit":
            from .audit import weights
            return {"content": weights(self.runner.get_model())}
        if action == "probe":
            return self._start_probe()
        if action == "scores":
            self.observer.restore()
            self.observer = None
            return {"scores": self.scores, "graph": self.graphs.snapshot()}
        if action == "prepare":
            if self.tx or self.epoch != data["epoch"]:
                raise RuntimeError("stale or busy participant")
            undo = data["undo"]
            if undo != (self.active is not None):
                raise ValueError("rollback the active change first")
            if undo:
                # An expired or revoked grant must never prevent restoration.
                plan = self.active_plan
                if plan is None or data["spec"] != dict(kind=plan.kind, site=plan.site, variant=plan.variant):
                    raise ValueError("wrong rollback target")
            else:
                plan = self._classify(data["spec"])
            patch = None if undo else self._candidate(plan)
            self.plan, self.before, self.pending = plan, self.active, patch
            self.tx, self.stage = data["tx"], "prepared"
            self.old_capture_hits = self.capture_hits
            self.old_recordings = self.recordings
            return {"digest": patch.digest if patch else "base", "plan": plan.to_dict()}
        if action == "abort" and self.tx is None:
            return self.status()
        if self.tx is None or data["tx"] != self.tx:
            raise RuntimeError("unknown transaction")
        if action == "install" and self.stage == "prepared":
            if self.testing and data.get("reject_rank") == self.worker.rank:
                raise ValueError("injected rank rejection")
            self.stage = "installing"
            if self.pending is None:
                self.before.restore()
            else:
                self.pending.install()
            self.active = self.pending
            self.stage = "installed"
            return {}
        if action == "rebuild" and self.stage == "installed":
            self.stage = "building"
            self.capture_hits, self.recordings = 0, None
            if self.plan.recapture:
                self._recapture()
            self.stage = "built"
            return self.status()
        if action == "commit" and self.stage == "built":
            self.active_plan = self.plan if self.active else None
            self.epoch += 1
        elif action == "abort":
            if self.stage != "prepared":
                if self.pending is not None:
                    self.pending.restore()
                elif self.before is not None and not self.before.installed:
                    self.before.install()
                self.active = self.before
            self.capture_hits = self.old_capture_hits
            self.recordings = self.old_recordings
            if data.get("building") and self.plan.recapture:
                # A restored candidate needs fresh evidence from the new graph.
                self._recapture()
        else:
            raise RuntimeError("action out of order")
        self.tx = self.before = self.pending = self.plan = None
        self.stage = "clean"
        return self.status()


class LiveExtension:
    def live_reload_action(self, action, data):
        import torch
        with torch.inference_mode():
            try:
                if not hasattr(self, "_live_participant"):
                    self._live_participant = Participant(self)
                start = time.monotonic()
                result = self._live_participant.run(action, data)
                return dict(rank=self.rank, ok=True, ms=round((time.monotonic() - start)*1000, 3), **result)
            except Exception as exc:
                logging.getLogger(__name__).exception("Hot reload %s failed on rank %s", action, self.rank)
                return dict(rank=self.rank, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])

"""One transaction participant per NPU Worker. RPC actions are versioned and ordered."""

from dataclasses import replace
import hashlib
import logging
import os
from pathlib import Path
import time

from .activation import MAX_PROBE_ROWS, capture_requests, first_wave, hints
from .graph import Graphs
from .family import FamilyBinding, validate_family
from .definitions import Definitions
from . import agent_hook, hc_native, packages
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
    status = Path("/proc/self/status").read_text()
    rss = int(status.split("VmRSS:")[1].split()[0])
    return {"rss_kb": rss, "fds": len(os.listdir("/proc/self/fd")),
            "rss_anon_kb": int(status.split("RssAnon:")[1].split()[0]) if "RssAnon:" in status else None,
            "resident_sources": len(packages._sources),
            "allocated": torch.npu.memory_allocated(), "reserved": torch.npu.memory_reserved(),
            "peak": torch.npu.max_memory_allocated()}


class Participant:
    role = "worker"

    def __init__(self, worker):
        from uuid import uuid4
        # A UniProc executor and its driver can share an interpreter. A PID
        # alone cannot distinguish that from two remote PID namespaces.
        self.inventory_owner = uuid4().hex
        self.worker = worker
        self.runner = r = worker.model_runner
        config = r.vllm_config
        self.compiled = int(config.compilation_config.mode.value) != 0
        self.sites = discover(r)
        self.graphs = Graphs(r)
        self._init_code()
        self.graph_limit = int(os.getenv("RSI_LIVE_MAX_REBUILDS", "256"))
        self.rss_limit_kb = int(os.getenv("RSI_LIVE_MAX_RSS_MIB", "0")) * 1024
        if min(self.graph_limit, self.rss_limit_kb) < 0:
            raise ValueError("invalid resource limit")

    def _init_code(self):
        from .programs import Registry
        self.programs = Registry() if self.role == "worker" else None
        self.epoch = 0
        self.active = self.active_plan = None
        self.layers = []
        self._jit_standby = {}
        self.managed = bool(os.getenv("ASCEND_HOTRELOAD_SESSION"))
        self.tx = self.pending = self.before = self.plan = None
        self.stage = "clean"
        self.capture_hits = 0
        self.recordings = None
        self.observer = None
        self.service_probe = None
        self.testing = os.getenv("RSI_LIVE_TESTING") == "1"

    def _code_status(self):
        a = self.active
        self._check_binding(a)
        lineage = []
        if self.stage == "clean":
            for i, (patch, plan, _, _) in enumerate(self.layers):
                if isinstance(patch, Definitions):
                    successor = self.layers[i + 1][0] if i + 1 < len(self.layers) else a
                    if not isinstance(successor, Definitions) or not successor.covers(patch):
                        raise RuntimeError("underlying source revision drifted")
                    lineage.append(patch.digest)
                    continue
                stats = patch.stats()
                if not stats["current"] or stats.get("errors"):
                    raise RuntimeError("underlying publication drifted")
                self._check_binding(patch)
                lineage.append(patch.digest)
            if a is not None:
                lineage.append(a.digest)
        return dict(epoch=self.epoch, stage=self.stage, lineage=lineage, role=self.role, pid=os.getpid(),
                    receivers=[m.site for m in a.members] if isinstance(a, Definitions) else [],
                    active=None if a is None else {"site": a.site, "variant": a.variant,
                                                   "digest": a.digest, "stats": a.stats()})

    def status(self):
        from .extensions import residency
        history = [self.before, *(layer[0] for layer in self.layers)]
        memory = {**_memory(), **residency(self.active, rollback=history, staged=self.pending)}
        programs = self.programs.report(self.active, history, self.pending)
        code = self._code_status()
        if programs["omitted_bindings"] and code["active"]:
            from .programs import active_bindings, verify_bindings
            stats = code["active"]["stats"]
            joint = stats.get("joint") or {"binaries": stats.get("private_binaries", {})}
            try:
                programs["evidence"] = verify_bindings(active_bindings(self.active), joint)
            except ValueError as exc:
                # An early snapshot may precede the first launch. The controller
                # decides at the verification boundary when evidence is required.
                programs["evidence"] = {"error": str(exc)}
        return dict(**code, compiled=self.compiled, graph_limit=self.graph_limit,
                    programs=programs,
                    standby_jit=len(self._jit_standby),
                    rss_limit_kb=self.rss_limit_kb,
                    capture_hits=self.capture_hits, recordings=self.recordings, graph=self.graphs.snapshot(),
                    resources=_resources(self.runner), memory=memory)

    def describe(self, prefix, after=""):
        from vllm_ascend_hotreload.triton_live import variants, active_variants
        matches = [s for s in self.sites if s.startswith(prefix)]
        page = [s for s in sorted(matches) if s > after]
        return {"total": len(matches), "sites": {s: self.sites[s].describe() for s in page[:200]},
                "next_after": page[199] if len(page) > 200 else None,
                "triton_recipes": variants(), "loaded_owners": active_variants(), "native": list(catalog()),
                "native_kernels": {hc_native.SITE: list(hc_native.catalog())}}

    def _check_binding(self, patch):
        if isinstance(patch, Binding):
            self._owner(patch.site)
        elif isinstance(patch, Definitions):
            from .discovery import check_owners
            check_owners(self.runner, self.worker, patch.members)
        elif isinstance(patch, FamilyBinding):
            live = discover(self.runner)
            for member in patch.members:
                self._owner(member.site, live)

    def _owner(self, site, live=None):
        expected = self.sites.get(site)
        current = (discover(self.runner) if live is None else live).get(site)
        if current is None or expected is None or current.owner is not expected.owner:
            raise ValueError("call owner missing, shared or replaced")
        return expected

    def _classify(self, spec, *, resolved=None):
        from vllm_ascend_hotreload.triton_live import active_variants, in_model as model_kernel
        site, kind, variant = spec["site"], spec["kind"], spec["variant"]
        signed = packages.signed(variant)
        targets = ()
        dispatched = False
        driver = False
        recompile = False
        if "targets" in spec:
            validate_family(spec)
            if not self.managed or (self.graphs.breakable and not site.startswith("definitions.")):
                raise ValueError("model group requires managed eager execution or full graphs")
            targets = tuple(spec["targets"])
            if site.startswith("definitions."):
                from .discovery import resolve_signed
                bundle, thresholds = {}, set()
                live = resolve_signed(packages.approved.resolve(kind, site, variant), self, targets,
                                      bundle=bundle, thresholds=thresholds)
                if resolved is not None:
                    resolved.update(live)
                scopes = [entry.in_model for entry in live.values()]
                from .graph_runtime import CAPTURE_DRIVER, capture_only
                driver = bool(self.graphs.plan) and capture_only(live, self.runner)
                model_sites = [t for key, t in live.items() if t.in_model and not (driver and key == CAPTURE_DRIVER)]
                dispatched = bool(model_sites) and all(t.dispatch for t in model_sites)
                if (self.compiled and model_sites and not driver and not dispatched and self.graphs.plan
                        and not any(bundle.get(k) for k in ("artifacts", "executors", "private_methods", "owned_state"))
                        and self.active is None and set(live) == set(targets)):
                    from .aot import root_for
                    recompile = root_for(self.runner, live) is not None
            else:
                live = discover(self.runner)
                scopes = [self._owner(key, live).in_model for key in targets]
                if not all(scopes):
                    raise ValueError("model group contains a non-model target")
            in_model = any(scopes)
        elif kind == "native" and site == hc_native.SITE:
            if site not in active_variants() or (not signed and variant not in hc_native.catalog()):
                raise ValueError("unavailable native kernel")
            in_model = True
        elif kind == "triton":
            owners = active_variants()
            if site not in owners or (not signed and variant not in owners[site]):
                raise ValueError("unregistered kernel")
            in_model = model_kernel(site, runner=self.runner if self.graphs.plan else None)
        else:
            if site not in self.sites:
                raise ValueError("unknown, ambiguous or unsupported call target")
            in_model = self._owner(site).in_model
            if kind == "native" and not signed and variant not in catalog():
                raise ValueError("native package not pinned")
            if kind == "python" and not signed:
                if variant.startswith(agent_hook.PREFIX) and self.managed:
                    agent_hook.load(site, variant)
                else:
                    python_binding(self.sites[site], site, variant, testing=self.testing)
        if signed and not site.startswith("definitions."):
            grant = packages.approved.resolve(kind, site, variant)
            if kind == "native" and (grant.abi in ("extension-v1", "program-v1", "pybind11-v1") or
                                     (grant.abi in hc_native.KINDS) != (site == hc_native.SITE)):
                raise ValueError("wrong approved native ABI for site")
        if in_model:
            self.graphs.inventory.require_known_scope()
            if self.graphs.inventory.pieces and not recompile and (not driver or dispatched):
                raise ValueError("ACL pieces need a verified Python capture driver")
        result = classify(kind, site, variant, in_model=in_model, graphs=self.graphs.plan,
                          compiled=self.compiled and not (driver or recompile), dispatched=dispatched)
        if recompile:
            actions = list(result.actions)
            actions.insert(actions.index("recapture_plan"), "recompile_aot")
            result = replace(result, actions=tuple(actions))
        if targets:
            result = (result.definitions(targets, live, bundle, thresholds=thresholds) if site.startswith("definitions.")
                      else replace(result, targets=targets))
            if result.capture_targets:
                owners = self.graphs.inventory.capture_owners(live[key].owner for key in result.capture_targets)
                result = replace(result, capture_owners=owners)
        if self.managed and self.active is not None:
            existing = [self.active_plan, *(plan for _, plan, _, _ in self.layers)]
            occupied = {key for plan in existing for key in (plan.targets or (plan.site,))}
            if isinstance(self.active, Definitions):
                if (not site.startswith("definitions.") or not occupied.issubset(targets)
                        or len(site.split(".")) != 3
                        or not set(self.active_plan.capture_targets).issubset(result.capture_targets)):
                    raise ValueError("incomplete or incompatible definition successor")
            elif occupied.intersection(targets or (site,)):
                raise ValueError("site already published, undo it before replacing it")
            elif result.recapture:
                raise ValueError("overlapping graph ownership requires a joint recapture plan")
            if len(self.layers) >= 15:
                raise ValueError("per-worker publication budget reached")
        if result.recapture:
            import torch
            from .graph import queue_mode
            queue_mode(torch.npu)
            if self.managed and getattr(self.runner.vllm_config, "parallel_config", None) is not None:
                self.graphs.rendezvous()
            if not callable(getattr(torch.npu, "is_current_stream_capturing", None)):
                raise ValueError("missing on-stream recording detection")
            self.graphs.prepare_recapture()
            # Reserve one undo for every retained graph generation, as well as
            # installation and undo of this candidate.
            reserved = sum(p.recapture for _, p, _, _ in self.layers)
            reserved += int(bool(self.active_plan and self.active_plan.recapture))
            if self.graphs.rebuilds + reserved + 2 > self.graph_limit:
                raise ValueError("no remaining graph budget for a trial and its restoration")
        return result

    def _candidate(self, plan, resolved=None):
        if plan.targets:
            patch = packages.build_family(plan, resolved or discover(self.runner),
                                          prior=self.active.joint if isinstance(self.active, Definitions) else None,
                                          standby=self._jit_standby if self.managed else None,
                                          roots=(self.worker, self.runner) if self.role == "worker" else ())
            if isinstance(self.active, Definitions) and not patch.covers(self.active):
                raise ValueError("wrong predecessor code")
            if "recompile_aot" in plan.actions:
                from .aot import Revision, root_for
                root = root_for(self.runner, resolved)
                if (root is None or not isinstance(patch, Definitions) or self.active is not None
                        or self.graphs.inventory.active() != {"target"}
                        or any(r["kind"] != "full" and "acl_piece" not in r["fields"]
                               for r in self.graphs.inventory.rows.values())):
                    raise ValueError("AOT rebuild needs a single, verifiable compiled model")
                patch.aot = Revision(root, patch)
            return patch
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
        if plan.variant.startswith(agent_hook.PREFIX) and self.managed:
            return agent_hook.binding(self.worker, target, plan.site, plan.variant)
        return python_binding(target, plan.site, plan.variant, testing=self.testing)

    def _start_probe(self, rows=()):
        """Temporary logits observation, entirely outside graph capture."""
        import torch
        if self.observer:
            raise RuntimeError("probe already active")
        self.scores = []
        self.branch_calls = {}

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
        from contextlib import ExitStack
        with ExitStack() as probes:
            if rows:
                from .branch_calls import observe_branches
                probes.enter_context(observe_branches(self.pending or self.before, rows, self.branch_calls))
            if self.service_probe is None:
                probes.enter_context(self.graphs.replay_probe())
            else:
                self.graphs.replays.clear()
            self.observer.install()
            probes.callback(self.observer.restore)
            self.probes = probes.pop_all()
        return {}

    def _recapture(self):
        candidate = self.active
        if getattr(candidate, "aot", None):
            self.recordings = candidate.aot.capture(self.graphs, self.plan.probe_rows)
            self.capture_hits = sum(self.recordings.values())
            return
        hits = candidate.calls if candidate else 0
        with self.graphs.recordings(candidate) as counts:
            self.graphs.recapture()
        self.recordings = counts
        self.capture_hits = candidate.calls - hits if candidate else 0
        if candidate is not None:
            shapes = self.graphs.recording_labels(candidate)
            driver_only = getattr(candidate, "driver_calls", 0) == 1 and not candidate.capture_members
            covered = driver_only or all(v > 0 for v in counts.values())
            if not covered and getattr(candidate, "member_recordings", None):
                from .graph_runtime import capture_ok
                # A conditional branch can skip every edited method in one
                # bucket. Check the proof again on recovery as well as install.
                row = {"active": {"stats": candidate.stats()}, "graph": self.graphs.snapshot(),
                       "recordings": counts, "capture_hits": self.capture_hits}
                covered = capture_ok(row, [m.site for m in candidate.members], shapes,
                                     {m.site for m in candidate.members if m.target.in_model})
            if (not counts or set(counts) != shapes or not covered
                    or sum(counts.values()) > self.capture_hits):
                raise ValueError("missing on-stream recording evidence after rebuild")

    def _restore_graph(self):
        """Rebuild from the actual sealed parent. Never reuse its old capture receipt."""
        if self.active is None and getattr(self.graphs, "checkpoint", None):
            self.graphs.restore_trial()
            self.capture_hits, self.recordings = 0, None
            return
        if (self.active is None and getattr(self, "plan", None) and "recompile_aot" in self.plan.actions
                and self.graphs.inventory.pieces):
            self.capture_hits, self.recordings = 0, None
            self.graphs.recapture(switch_pieces=True)
            return
        if isinstance(self.active, Definitions):
            if self.active.aot:
                self._recapture()
                return
            if not self.active.capture_members and not self.active.capture_driver:
                self.capture_hits, self.recordings = 0, None
                self.graphs.recapture()
                return
            with self.active.observe_recovery():
                self._recapture()
        else:
            self._recapture()

    def run(self, action, data):
        if action == agent_hook.ACTION and self.managed:
            import torch
            torch.npu.synchronize()
            try:
                return agent_hook.run_action(self, data["variant"])
            finally:
                torch.npu.synchronize()
        if action in ("rebuild", "abort", "exercise"):
            return self._run(action, data)
        from ..live_scheduler import _inspection
        with _inspection():
            return self._run(action, data)

    def _run(self, action, data):
        if action == "boot_status" and self.managed:
            from ..managed.boot import inspect_worker
            return inspect_worker()
        import torch
        if action == "boot_targets" and self.managed:
            from ..managed.restart_reference import boot_targets
            return boot_targets(self.runner, self.worker, compiled=self.compiled, graphs=self.graphs.plan)
        if action == "source_targets":
            if data["identity"].get("kind") == "jit_consumers" and self.managed:
                from .dependencies import index
                aliases = {}
                matches = index.consumers(data["identity"]["symbols"], aliases_out=aliases)
                result = {"matches": matches, "jit_aliases": aliases}
                if data["identity"].get("include_tables"):
                    result["jit_tables"] = index.table_consumers(data["identity"]["symbols"] + matches)
                return result
            if data["identity"].get("kind") == "triton":
                from ..managed.triton_edit import find_kernels
                return {"matches": find_kernels(data["identity"], data["checkout"])}
            from ..managed.source import lookup_targets
            identity = data["identity"]
            if self.managed and "file_hash" in identity:
                from .discovery import Inventory, discover_definition
                index = Inventory.worker(self.runner, identity["module"], self.worker)

                def read(item):
                    row = discover_definition(self.runner, item, data["checkout"], worker=self.worker,
                                              compiled=self.compiled, graphs=self.graphs.plan, index=index)[1]
                    row["process"]["worker_owner"] = self.inventory_owner
                    return row

                if identity.get("kind") == "definition_group":
                    from ..managed.inventory import observe
                    return {"matches": [], "process": observe(identity, "worker", read)}
                return read(identity)
            return lookup_targets(self.sites, identity, data["checkout"])
        if action == "sites":
            result = self.describe(data["prefix"], data.get("after", ""))
            if data.get("resources") is True and self.managed:
                state = self.status()
                result["runtime"] = {k: state[k] for k in ("memory", "graph", "programs", "epoch", "stage")}
            return result
        if action == "plan":
            return self._classify(data).to_dict()
        if action == "status":
            return self.status()
        torch.npu.synchronize()
        if action == "audit":
            from .audit import weights
            return {"content": weights(self.runner.get_model())}
        if action == "probe":
            return self._start_probe((data or {}).get("rows", ()))
        if action == "scores":
            self.probes.close()
            self.observer = None
            result = {"scores": self.scores, "graph": self.graphs.snapshot(),
                      **({"branch_calls": self.branch_calls} if self.branch_calls else {})}
            if data.get("admit"):
                from .extensions import residency
                from .resource_budget import inspect_budget
                if self.tx is not None or self.stage != "clean":
                    raise RuntimeError("cannot collect during an active transition")
                self.programs.collect()
                result["budget"] = budget = inspect_budget(
                    self.programs.backlog(), {**_memory(), **residency()}, self.rss_limit_kb, torch.npu,
                    previous=getattr(self, "_last_admission", None))
                self._last_admission = budget.get("usage")
            return result
        return self.transition(action, data)

    def transition(self, action, data):
        """Shared staged switch, entered only after the owning process is drained."""
        programs = getattr(self, "programs", None)
        if programs is not None and action == "prepare" and not self.tx:
            if not data["undo"]:
                with programs.prepare(self, tx=data.get("tx")):
                    return self._transition(action, data)
            programs.collect()
        return self._transition(action, data)

    def _switch_graph(self, *, restoring):
        from contextlib import nullcontext
        programs = getattr(self, "programs", None)
        # During an overlay a candidate can still call its predecessors.
        # On restore, the removed version must not enter the next generation.
        owners = [self.active, *(layer[0] for layer in getattr(self, "layers", ()))]
        if not restoring:
            owners.append(self.before)
        guarded = programs is not None and (bool(programs.pinned) or any(
            getattr(p, "_programs", None) is not None for p in owners))
        if guarded:
            previous = self.graphs.rebuilds
            checkpoint = getattr(getattr(self.graphs, "checkpoint", None), "key", None)
        with programs.capture(owners) if programs is not None else nullcontext():
            if restoring:
                self._restore_graph()
            else:
                self._recapture()
            if guarded:
                graph = self.graphs.snapshot()
                restored = restoring and checkpoint and graph.get("restored_baseline") == checkpoint
                if (not graph["ready"] or graph["pending_retirements"] or graph["opaque_graph_handles"]
                        or not restored and self.graphs.rebuilds <= previous):
                    raise RuntimeError("cannot release programs without a verified graph transition")

    def _transition(self, action, data):
        if action == "prepare":
            if self.tx or self.epoch != data["epoch"]:
                raise RuntimeError("stale or busy participant")
            undo = data["undo"]
            if (undo and self.active is None) or (not undo and self.active is not None and not self.managed):
                raise ValueError("rollback the active change first")
            resolved = {}
            if undo:
                # An expired or revoked grant must never prevent restoration.
                plan = self.active_plan
                if plan is None or data["spec"] != plan.spec():
                    raise ValueError("wrong rollback target")
            else:
                plan = self._classify(data["spec"], resolved=resolved)
                if "probe_rows" in data:
                    rows = data["probe_rows"]
                    if (not self.managed or not plan.targets or not isinstance(rows, list)
                            or len(rows) > MAX_PROBE_ROWS
                            or not all(type(n) is int and n > 0 and (n <= 2048 or n in plan.probe_rows)
                                       for n in rows)
                            or rows != sorted(set(rows)) or not set(plan.probe_rows) < set(rows)):
                        raise ValueError("invalid probe expansion")
                    plan = replace(plan, probe_rows=tuple(rows))
            patch = None if undo else self._candidate(plan, resolved)
            candidates = hints(patch) if isinstance(patch, Definitions) else ()
            requests = capture_requests(patch) if data.get("first_wave") and plan.recapture else ()
            extra = None
            if data.get("first_wave") and not plan.probe_rows and candidates:
                extra = first_wave(candidates)
                if extra:
                    plan = replace(plan, probe_rows=tuple(extra))
            if (data.get("device_controls") and self.managed and isinstance(patch, Definitions)
                    and not plan.recapture and not self.graphs.plan and not self.compiled):
                from .device_probe import prepare
                patch.device_checks = prepare(patch, self.runner, plan.probe_rows)
            self.plan, self.before, self.pending = plan, self.active, patch
            self.tx, self.stage = data["tx"], "prepared"
            self.old_capture_hits = self.capture_hits
            self.old_recordings = self.recordings
            previous = self.layers[-1][0] if self.layers else None
            next_active = previous if undo else patch
            retain = False
            admission = {}
            if (data.get("trial_graphs") and not undo and self.managed and not self.compiled
                    and self.active is None and plan.recapture and isinstance(patch, Definitions)):
                from .graph_checkpoint import available
                retain = not getattr(patch.joint, "workspaces", None) and available(self.graphs, admission)
            return {"digest": next_active.digest if next_active else "base", "plan": plan.to_dict(),
                    **({"capture_requests": requests} if requests else {}),
                    **({"expanded_first_wave": True} if extra else {}),
                    **({"retainable": True} if retain else {}),
                    **({"graph_admission": admission} if admission else {}),
                    **({"device_controls": sorted(patch.device_checks)}
                       if getattr(patch, "device_checks", None) else {}),
                    **({"probe_candidates": candidates} if candidates else {})}
        if action == "abort" and self.tx is None:
            return self.status()
        if self.tx is None or data["tx"] != self.tx:
            raise RuntimeError("unknown transaction")
        if action == "install" and self.stage == "prepared":
            if self.testing and data.get("reject_rank") == self.worker.rank:
                raise ValueError("injected rank rejection")
            self.stage = "installing"
            if data.get("retain"):
                if not data.get("trial_graphs") or self.before is not None or not self.plan.recapture:
                    raise ValueError("invalid graph checkpoint request")
                self.graphs.save_trial(self.tx)
            if self.pending is None:
                self.before.restore()
                if getattr(self.before, "device_checks", None):
                    from .device_probe import recheck
                    self.device_restored = recheck(self.before, "restored")
                self.active = self.layers[-1][0] if self.layers else None
            else:
                if isinstance(self.pending, Definitions):
                    self._check_binding(self.pending)
                self.pending.install()
                self.active = self.pending
            self.stage = "installed"
            return {}
        if action == "rebuild" and self.stage == "installed":
            self.stage = "building"
            self.capture_hits, self.recordings = 0, None
            if self.plan.recapture:
                self._switch_graph(restoring=self.pending is None)
            self.stage = "built"
            return self.status()
        if (action == "exercise" and self.stage == "built" and self.managed
                and isinstance(self.pending, Definitions) and self.pending.device_checks):
            from .device_probe import exercise
            exercise(self.pending)
            return self.status()
        if action == "seal" and self.stage == "built" and isinstance(self.pending, Definitions):
            self.pending.seal()
            if self.pending.device_checks:
                from .device_probe import recheck
                recheck(self.pending, "unwrapped")
            return self.status()
        if action == "commit" and self.stage == "built":
            if isinstance(self.pending, Definitions) and not self.pending.sealed:
                raise RuntimeError("definition probes must be removed before commit")
            if self.pending is None:
                if (data.get("verified_trial") and isinstance(self.before, Definitions)
                        and self.before.sealed and self.before.joint):
                    self.before.joint.retire_trial()
                if self.layers:
                    previous, self.active_plan, old_hits, old_records = self.layers.pop()
                    if not self.plan.recapture:
                        self.capture_hits, self.recordings = old_hits, old_records
                    if previous is not self.active:
                        raise RuntimeError("publication lineage mismatch")
                else:
                    self.active_plan = None
            else:
                if self.plan.kind == "triton":
                    from ..triton_live import KernelPatch
                    if isinstance(self.pending, KernelPatch):
                        self.pending.finish_verification()
                if self.before is not None:
                    self.layers.append((self.before, self.active_plan, self.old_capture_hits, self.old_recordings))
                self.active_plan = self.plan
            # The legacy HTTP benchmark checks replay on its *external* request
            # after publication. Instrument only its active candidate lifetime.
            # Managed verification instead runs under closed admission.
            if self.service_probe is not None:
                self.service_probe.close()
                self.service_probe = None
            if self.active_plan and self.active_plan.recapture and not os.getenv("ASCEND_HOTRELOAD_SESSION"):
                from contextlib import ExitStack
                self.service_probe = ExitStack()
                self.service_probe.enter_context(self.graphs.replay_probe())
            self.epoch += 1
        elif action == "abort":
            if self.stage != "prepared":
                if self.pending is not None:
                    self.pending.restore()
                    if getattr(self.pending, "device_checks", None):
                        from .device_probe import recheck
                        self.device_restored = recheck(self.pending, "restored")
                elif self.before is not None and not self.before.installed:
                    self.before.install()
                self.active = self.before
            self.capture_hits = self.old_capture_hits
            self.recordings = self.old_recordings
            if (data.get("building") or self.stage in ("building", "built")) and self.plan.recapture:
                # A restored candidate needs fresh evidence from the new graph.
                self._switch_graph(restoring=True)
            elif data.get("retain") and getattr(self.graphs, "checkpoint", None):
                # A failed install never detached the original graph.
                if self.graphs.checkpoint.detached:
                    raise RuntimeError("graph changed before rebuild")
                self.graphs.checkpoint = None
        else:
            raise RuntimeError("action out of order")
        programs = getattr(self, "programs", None)
        removed = self.pending if action == "abort" else self.before if self.pending is None else None
        if programs is not None:
            programs.retire(removed, [self.active, *(layer[0] for layer in self.layers)])
        retired = None
        if isinstance(removed, Definitions) and removed.joint and getattr(removed.joint, "workspaces", None):
            retired = removed.joint.retire_workspace()
        self.tx = self.before = self.pending = self.plan = None
        self.stage = "clean"
        result = self.status()
        if retired:
            result["retired_workspace"] = retired
        restored = vars(self).pop("device_restored", None)
        if restored:
            result["device_restored"] = restored
        return result


class LiveExtension:
    def live_reload_action(self, action, data, ack=None):
        return worker_action(self, self, action, data, ack)


def worker_action(worker, owner, action, data, ack):
    """Keep adapter state on its owner, including when a wrapper delegates attributes."""
    labels = {"rsi_ack": ack} if ack is not None else {}
    if action == "kv_format" and ack and os.getenv("ASCEND_HOTRELOAD_SESSION"):
        from ..managed.kv_format import format_of
        try:
            runner = worker.model_runner
            fmt = format_of(runner.vllm_config, runner)
            return {"rank": worker.rank, "ok": True, "format": fmt, **labels}
        except Exception as exc:
            return {"rank": worker.rank, "ok": False, "error": type(exc).__name__, **labels}
    import torch
    with torch.inference_mode():
        try:
            if "_live_participant" not in vars(owner):
                owner._live_participant = Participant(worker)
            start = time.monotonic()
            result = owner._live_participant.run(action, data)
            return dict(rank=worker.rank, ok=True, ms=round((time.monotonic() - start)*1000, 3), **labels, **result)
        except Exception as exc:
            logging.getLogger(__name__).exception("Hot reload %s failed on rank %s", action, worker.rank)
            from .graph import PartialRecording
            if action == "rebuild" and isinstance(exc, PartialRecording):
                labels["outcome"] = "PARTIAL_HIT"
            return dict(rank=worker.rank, ok=False, error=f"{type(exc).__name__}: {exc}"[:300], **labels)

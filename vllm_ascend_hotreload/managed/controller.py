"""Single writer for one deployment. No business requests traverse this process."""

import asyncio
from collections import OrderedDict, deque
import os
import re

from ..live import tx_metrics
from .ipc import MAX_OUT, call, encode, private, request_fits
from .frontends import FrontendGroup
from .desired import SettingsBlocked, diff, native_manifest, view
from .planner import Plan, Rejected, digest, level
from .receipts import Records, valid_id

WRITES = ("trial", "apply", "rollback", "limits-reference", "restart-reference", "evaluate", "agent_worker")
_VERSION = {"max_level", "expected_revision"}
_PLAN = _VERSION | {"spec", "desired", "worktree", "file", "files", "site", "all_matches", "logprob_ref", "joint",
                    "restart_equivalent", "auto_resolve", "workload"}
_WRITE = {"request_id", "on_busy"}
_ALLOWED = {
    "agent_worker": {"variant", "request_id", "expected_revision", "agent_generation"},
    "status": set(), "sites": {"selector"}, "kv": {"selector"}, "kv-format": set(), "receipt": {"request_id"},
    "plan": _PLAN,
    "trial": _PLAN | _WRITE | {"plan_id", "benchmark", "coverage", "graph_scope", "compare_only"},
    "evaluate": _PLAN | _WRITE | {"keep_on_success", "command_digest"},
    "apply": _PLAN | _WRITE | {"plan_id", "trial_id", "require_gain"},
    "rollback": _VERSION | _WRITE | {"to"},
    "limits-reference": _WRITE | {"prior"},
    "restart-reference": _WRITE,
    "boot-check": set(), "verification-state": set(), "verification-explore": {"wave", "sites"},
    "verification-weights": set(), "verify-active": {"detail"}, "verify-last": {"detail"},
}


def _validate(msg):
    action = msg.get("action")
    if not isinstance(action, str) or action not in _ALLOWED:
        return "INVALID_ACTION"
    if msg.keys() - {"action"} - _ALLOWED[action] or ("site" in msg and "worktree" not in msg):
        return "INVALID_FIELDS"
    if "detail" in msg and type(msg["detail"]) is not bool:
        return "INVALID_FIELDS"
    if "compare_only" in msg and (msg["compare_only"] is not True or msg.get("auto_resolve") is not True
                                  or msg.get("benchmark", 0) != 0 or msg.keys() & {"logprob_ref", "workload"}):
        return "INVALID_FIELDS"
    if "graph_scope" in msg and msg["graph_scope"] != "rebuild":
        return "INVALID_FIELDS"
    modes = msg.keys() & {"auto_resolve", "restart_equivalent"}
    if "joint" in msg and (msg["joint"] is not True or msg.get("auto_resolve") is not True):
        return "INVALID_FIELDS"
    if modes and (len(modes) != 1 or msg[next(iter(modes))] is not True or "worktree" not in msg
                  or msg.keys() & {"site", "file", "files", "all_matches"}):
        return "INVALID_FIELDS"
    if "all_matches" in msg and (msg["all_matches"] is not True or "site" in msg or "worktree" not in msg):
        return "INVALID_FIELDS"
    if "file" in msg and ("worktree" not in msg or not isinstance(msg["file"], str)):
        return "INVALID_FIELDS"
    if "files" in msg:
        files = msg["files"]
        if ("worktree" not in msg or "file" in msg or "site" in msg or type(files) is not list
                or not 2 <= len(files) <= 8 or any(type(f) is not str for f in files) or len(set(files)) != len(files)):
            return "INVALID_FIELDS"
    if msg.keys() & {"logprob_ref", "workload"} and ("plan_id" in msg or "trial_id" in msg):
        return "INVALID_FIELDS"
    if "selector" in msg:
        sel = msg["selector"]
        if type(sel) is dict and "resources" in sel and action == "sites" and sel["resources"] is True:
            sel = {k: v for k, v in sel.items() if k != "resources"}
        if (type(sel) is not dict or sel.keys() - {"after", "prefix"}
                or any(not isinstance(x, str) or len(x) > 512 or not re.fullmatch(r"[\w.]*", x)
                       for x in sel.values())):
            return "INVALID_SELECTOR"
    if "require_gain" in msg and type(msg["require_gain"]) is not bool:
        return "INVALID_FIELDS"
    if "to" in msg and (type(msg["to"]) is not int or msg["to"] < 0):
        return "INVALID_FIELDS"
    if any(key in msg and not isinstance(msg[key], str) for key in ("plan_id", "trial_id", "site")):
        return "INVALID_FIELDS"
    return None


class Controller:
    def __init__(self, folder, workspace=None, *, pd_peer=None, restart=None, policy="strict"):
        if policy not in ("strict", "agent"):
            raise ValueError("unknown update policy")
        self.policy = policy
        self.native_pid = None
        self.folder = private(folder)
        self.records = Records(folder)
        self.plans = OrderedDict()
        self.agent_generation = 0
        self.lock = asyncio.Lock()
        self.uncertain = None
        self.workspace = workspace
        self.fixtures_only = os.getenv("ASCEND_HOTRELOAD_FULL_FIXTURES") == "1"
        self.restart = restart or {}
        self.companion = None
        if pd_peer:
            from .pd_control import Companion
            self.companion = Companion(self, pd_peer)
        self.history = deque(maxlen=128)
        self.transactions_started = 0

    async def discover(self):
        paths = sorted(self.folder.glob("api-*.sock"))
        states = await asyncio.gather(*(call(p, {"action": "snapshot"}, timeout=5) for p in paths),
                                      return_exceptions=True)
        return [(p, s if isinstance(s, dict) else {"code": "UNAVAILABLE"})
                for p, s in zip(paths, states)]

    async def request(self, path, state, action, body):
        if isinstance(path, FrontendGroup):
            return await path.read(action, body)
        return await call(path, {"action": action, "instance": state["instance"], "body": body}, timeout=1500)

    @tx_metrics.controller
    async def handle(self, msg, *, decision=None):
        if msg.get("action") == "agent_worker":
            if getattr(self, "policy", "strict") != "agent":
                return {"code": "AGENT_POLICY_REQUIRED"}
            if ("session" not in msg or type(msg.get("expected_revision")) is not int
                    or type(msg.get("agent_generation")) is not int
                    or not re.fullmatch("worker_hook_[a-f0-9]{64}", str(msg.get("variant")))):
                return {"code": "INVALID_FIELDS"}
        if msg.get("action") == "evaluate" and (
                decision is None or "session" not in msg or type(msg.get("expected_revision")) is not int
                or type(msg.get("keep_on_success")) is not bool
                or not re.fullmatch("[a-f0-9]{64}", str(msg.get("command_digest")))):
            return {"code": "INVALID_FIELDS"}
        if isinstance(msg.get("action"), str) and msg["action"].startswith("v3."):
            from ..atomic.control import handle
            return await handle(self, msg)
        if isinstance(msg.get("action"), str) and msg["action"].startswith("v2."):
            from vllm_ascend_hotreload.managed.tools import handle
            return await handle(self, msg)
        if "session" in msg:
            if msg["session"] != self.folder.name:
                return {"code": "STALE_SESSION", "reason": "deployment was relaunched, check status and re-plan"}
            # The session is a precondition. It never changes the operation
            # fingerprint or lets another launch inherit this receipt.
            msg = {k: v for k, v in msg.items() if k != "session"}
        if msg.get("action") == "pd_internal" and self.companion is not None:
            return await self.companion.handle(msg)
        if msg.keys() & {"joint", "graph_scope", "compare_only"} and msg.get("agent_directed") is not True:
            return {"code": "AGENT_POLICY_REQUIRED"}
        if "agent_directed" in msg:
            if getattr(self, "policy", "strict") != "agent":
                return {"code": "AGENT_POLICY_REQUIRED"}
            if msg["agent_directed"] is not True or msg.get("action") not in ("plan", "trial", "apply", "evaluate"):
                return {"code": "INVALID_FIELDS"}
            msg = {k: v for k, v in msg.items() if k != "agent_directed"}
        problem = _validate(msg)
        if problem:
            return {"code": problem}
        action = msg["action"]
        rid = msg.get("request_id")
        if action in WRITES or action == "receipt":
            if not valid_id(rid):
                return {"code": "INVALID_REQUEST_ID"}
            entry = self.records.get(rid)
            if entry:
                receipt = entry["result"]
                if receipt["code"] == "IN_PROGRESS" and not self.lock.locked():
                    receipt = {**receipt, "code": "RECOVERY_REQUIRED", "last_confirmed": "IN_PROGRESS"}
                if action == "receipt":
                    return receipt
                # The CLI refreshes the generation before each call. A retry
                # of the exact same script must return its old receipt.
                if action == "agent_worker" and "base_generation" in receipt:
                    msg = {**msg, "agent_generation": receipt["base_generation"]}
                if entry["fingerprint"] != digest(msg):
                    return {"code": "REQUEST_CONFLICT", "request_id": rid}
                return {**receipt, "replayed": True}
            if action == "receipt":
                return {"code": "UNKNOWN_REQUEST"}
        if action == "verify-last":
            # Read the last immutable record even while a write owns the gate
            # or after quarantine. This never touches the worker collective.
            return await self._verify(msg, await self.discover())
        reserved = self.companion and self.companion.active
        if action == "status":
            registry = await self.discover()
            members = [state for _, state in registry]
            code = "STARTING" if not members else (members[0]["code"] if len(members) == 1 else "READ_ONLY")
            revision = members[0].get("revision") if len(members) == 1 else None
            if members and all(s["code"] == "API_ONLY" for s in members):
                try:
                    group = FrontendGroup(registry)
                    revision = group.state["revision"]
                    code = "GROUP_READY" if group.engines else "API_ONLY"
                except Rejected:
                    code, revision = "READ_ONLY", None
            if self.uncertain or getattr(self, "evaluating", None):
                code = "BUSY" if self.lock.locked() else "RECOVERY_REQUIRED"
            if reserved:
                code = "RECOVERY_REQUIRED" if self.companion.failed else "BUSY"
            active = [s["operation"] for s in members if self.uncertain
                      and isinstance(s.get("operation"), dict)
                      and s["operation"].get("request_id") == self.uncertain]
            from .capabilities import report
            return {"code": code, "frontends": members, "pending_recovery": self.uncertain,
                    "runtime": report(self, members, code, revision),
                    **({"evaluation": self.evaluating} if getattr(self, "evaluating", None) else {}),
                    "policy": getattr(self, "policy", "strict"),
                    "fixtures_only": self.fixtures_only,
                    **({"native_pid": self.native_pid, "agent_generation": getattr(self, "agent_generation", 0)}
                       if getattr(self, "policy", "strict") == "agent" else {}),
                    **({"workspace": str(self.workspace.root), "auto_resolve": True}
                       if getattr(self, "workspace", None) else {}),
                    **({"restart": {k: v for k, v in self.restart.items() if not k.startswith("_")}}
                       if getattr(self, "restart", None) else {}),
                    "operation": active[0] if len(active) == 1 else None,
                    "transactions_started": self.transactions_started, "session": self.folder.name,
                    "spec": view(members[0]) if revision is not None else None, "revision": revision}
        if reserved:
            return {"code": "RECOVERY_REQUIRED" if self.companion.failed else "BUSY"}
        if self.uncertain:
            return {"code": "RECOVERY_REQUIRED", "request_id": self.uncertain}
        if self.lock.locked():
            return {"code": "BUSY"}
        async with self.lock:
            if action == "verify-active":
                return await self._verify(msg, await self.discover())
            try:
                if action == "evaluate":
                    from .evaluation import run
                    return await run(self, msg, decision)
                from .definition_plan import Delivery
                transfer = Delivery(getattr(self, "workspace", None))
                try:
                    result = await self._dispatch(msg, transfer)
                finally:
                    if not self.uncertain and transfer.path is not None:
                        try:
                            transfer.close()
                        except (OSError, ValueError):
                            # A durable commit must remain queryable. Never
                            # replace its outcome or touch a different file.
                            import logging
                            logging.getLogger(__name__).exception("Local signed transfer retained")
                if action in WRITES and result.get("code") == "NOOP":
                    # Never let retrying a no-op after another publication turn
                    # that old request into a write against a different state.
                    result["request_id"] = rid
                    self.records.save(rid, digest(msg), result)
                return result
            except Rejected as exc:
                if self.uncertain:
                    return {"code": "RECOVERY_REQUIRED", "request_id": self.uncertain}
                if isinstance(exc, SettingsBlocked):
                    return {"code": exc.code, "reason": str(exc), "blocked_settings": exc.blocked}
                if hasattr(exc, "report"):
                    if getattr(self, "policy", "strict") == "agent" and exc.code == "PLAN_UNRESOLVED":
                        return {"code": "AGENT_DECISION_REQUIRED", "planner_code": exc.code,
                                "reason": str(exc), "source": {**exc.report, "strategy": "agent"}}
                    return {"code": exc.code, "reason": str(exc), "source": exc.report}
                return {"code": exc.code, "reason": str(exc)}
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                return {"code": "RECOVERY_REQUIRED" if self.uncertain else "UNAVAILABLE", "request_id": rid}

    async def _verify(self, msg, members):
        if len(members) != 1 or members[0][1].get("code") == "API_ONLY":
            return {"code": "UNSUPPORTED" if members else "STARTING",
                    "reason": "active LIGHT requires a single managed API"}
        path, state = members[0]
        if not state.get("instance"):
            return {"code": "UNAVAILABLE"}
        action = msg["action"]
        if action == "verify-active" and state["code"] != "READY":
            return {"code": state["code"], "reason": "service is not ready for a verification window"}
        try:
            reply = await self.request(path, state, action, {"detail": msg.get("detail", False)})
            return {**reply, "session": self.folder.name}
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            return {"code": "UNAVAILABLE", "reason": "no verification acknowledgement"}

    async def _dispatch(self, msg, transfer=None, *, publication_id=None, staged=None, defer_rollback=False):
        action = msg["action"]
        diagnostics = {}
        members = await self.discover()
        if not members:
            return {"code": "STARTING"}
        if action == "kv-format":
            first = members[0][1]
            if (len(members) != first.get("topology", {}).get("api")
                    or any(s["code"] not in ("READY", "API_ONLY", "READ_ONLY")
                           or any(s.get(key) != first.get(key) for key in ("connector", "topology", "features"))
                           for _, s in members)):
                return {"code": "UNAVAILABLE", "reason": "need a complete, consistent frontend inventory"}
            return await self.request(members[0][0], first, action, {})
        if all(s["code"] == "API_ONLY" for _, s in members):
            path = FrontendGroup(members)
            state = path.state
        elif len(members) != 1:
            return {"code": "UNSUPPORTED", "reason": "all frontend barriers required",
                    "frontends": [s for _, s in members]}
        else:
            path, state = members[0]
        if state["code"] != "READY":
            return state
        # Match the endpoint fence before creating a write intent. A refused
        # legacy hook/action must not strand a healthy V3 session in recovery.
        if state.get("atomic_mode") and action in WRITES:
            raise Rejected("INCOMPATIBLE_HISTORY", "this session uses protocol 3 for writes")
        if state.get("history_policy") != "single":
            transfer = None
        if self.fixtures_only and action in ("apply", "agent_worker"):
            raise Rejected("FIXTURE_ONLY", "this deployment only accepts reversible trials")
        if action == "verification-explore" and not self.fixtures_only:
            raise Rejected("FIXTURE_ONLY", "discovery requires a dedicated FULL service")
        if action in ("verification-state", "verification-explore", "verification-weights"):
            if isinstance(path, FrontendGroup):
                return {"code": "UNSUPPORTED", "reason": "this FULL audit requires a single managed API"}
            return await self.request(path, state, action, {k: v for k, v in msg.items() if k != "action"})
        if action == "boot-check":
            from .boot import report
            if self.restart.get("mode") != "cold_boot":
                raise Rejected("COLD_START_REQUIRED", "start a new service with --boot-worktree DIR")
            if isinstance(path, FrontendGroup) and not path.engines:
                raise Rejected("UNSUPPORTED", "no all-Worker inspection adapter")
            return report(await self.request(path, state, action, {}), self.restart, state["topology"])
        paired = state["features"].get("kv_transfer")
        if paired and (not self.companion or not isinstance(path, FrontendGroup) or not path.engines):
            raise Rejected("PAIR_UNAVAILABLE", "a supported all-core peer is required")
        if action in ("sites", "kv"):
            return await self.request(path, state, action, msg.get("selector", {}))

        expected = msg.get("expected_revision", state["revision"])
        if type(expected) is not int or expected != state["revision"]:
            raise Rejected("STALE_REVISION", "compare against status and re-plan")
        if action == "agent_worker":
            if msg["agent_generation"] != self.agent_generation:
                raise Rejected("STALE_REVISION", "another Worker action ran")
            if paired or (isinstance(path, FrontendGroup) and not path.engines):
                raise Rejected("UNSUPPORTED", "no independent all-Worker drain for this topology")
            return await self._agent_action(path, state, msg)
        cap = msg.get("max_level", "L4")
        level(cap)
        on_busy = msg.get("on_busy", "refuse")
        if on_busy not in ("refuse", "drain"):
            raise Rejected("INVALID_BUSY_POLICY", "use refuse or drain")
        if msg.get("require_gain") and (action != "apply" or "trial_id" not in msg):
            raise Rejected("UNVERIFIED_TRIAL", "--require-gain requires --trial")
        benchmark = msg.get("benchmark", 0)
        if type(benchmark) is not int or (benchmark != 0 and (action != "trial" or not 3 <= benchmark <= 15)):
            raise Rejected("INVALID_BENCHMARK", "use between 3 and 15 samples per trial phase")
        plan = None
        source = None
        frozen, parent = None, {}
        policy = getattr(self, "restart", {})
        approved = policy.get("mode") in ("approved_cold_target", "cold_directory")
        ref = msg.get("logprob_ref")
        workload, expected_output = msg.get("workload"), None
        if "workload" in msg:
            from .workload import validate
            validate(workload)
        if "logprob_ref" in msg:
            from .reference import validate
            validate(ref)
        if action == "restart-reference":
            if policy.get("mode") == "cold_boot" and policy.get("blockers"):
                return {"code": "COLD_START_REQUIRED", "reason": "this revision requires fresh processes "
                        "and cannot authorize a live swap", "source": {"snapshot": policy["snapshot"],
                        "blockers": policy["blockers"], "next_action": "boot-check"}}
            if ((isinstance(path, FrontendGroup) and not path.engines) or paired or not self.restart.get("calibratable")
                    or expected != 0 or self.transactions_started):
                raise Rejected("COLD_START_REQUIRED", "use a fresh local --boot-worktree and --restart-profile")
            if isinstance(path, FrontendGroup):
                path.restart = self.restart
            spec = {}
        elif action == "limits-reference":
            from ..live.reference import valid_prior
            if isinstance(path, FrontendGroup) or paired:
                raise Rejected("UNSUPPORTED", "scheduler reference requires one independent local engine")
            if expected != 0 or self.transactions_started:
                raise Rejected("COLD_START_REQUIRED", "use a fresh deployment launched with the desired limits")
            if not valid_prior(msg.get("prior")):
                raise Rejected("INVALID_PRIOR", "supply exact prior active request and scheduled token limits")
            spec = {"prior": msg["prior"]}
        elif action == "rollback":
            target = state["rollback_target"]
            if publication_id is not None and target != publication_id:
                raise Rejected("STALE_REVISION", "active publication changed during evaluation")
            if target is None:
                raise Rejected("NO_HISTORY", "no active change to roll back")
            prior = self.records.get(target)
            if not prior or "plan" not in prior["result"]:
                raise Rejected("UNKNOWN_REVISION", "missing publication record")
            published = prior["result"]["plan"]
            ref = published.get("logprob_ref")
            workload = published.get("workload")
            if workload is not None:
                from .workload import previous_output
                expected_output = previous_output(prior["result"], "apply")
            if paired:
                if await self.companion.plan(path) != published["runtime"].get("pair"):
                    raise Rejected("STALE_PLAN", "P/D peer or KV format changed since publication")
                engine = prior["result"]["evidence"]["engine"]
                path.previous_pd = engine["pd"]["before"]["signature"]
            if msg.get("to", published["base_revision"]) != published["base_revision"]:
                raise Rejected("UNSUPPORTED_REVISION", "only the latest publication can be undone")
            if max(map(level, published["runtime"]["levels"])) > level(cap):
                raise Rejected("LEVEL_EXCEEDED", "rollback exceeds requested limit")
            spec = {"target_request_id": target}
        else:
            if sum(k in msg for k in ("spec", "trial_id", "plan_id", "worktree", "desired")) != 1:
                raise Rejected("INVALID_CANDIDATE", "provide exactly one candidate, plan, or trial")

            async def lookup(identity):
                return await self.request(path, state, "source_targets", identity)

            def running_source():
                # A consumed rollback leaves a running, resolvable parent. Its old
                # receipt describes a longer historical path than the live one.
                active = state.get("active_definition") or state.get("rollback_target")
                if not active:
                    return None
                record = self.records.get(active)
                if not record or record["result"].get("code") != "COMMITTED":
                    raise Rejected("UNKNOWN_REVISION", "missing active publication")
                current = record["result"]["plan"]
                if state.get("active_definition"):
                    lineage = state["active_lineage"]
                    if not 1 <= len(lineage) <= 2 or lineage[-1] != current["spec"]["variant"]:
                        raise Rejected("UNKNOWN_REVISION", "inconsistent active lineage")
                    current = {**current, "_live_lineage": lineage}
                return current

            if "desired" in msg:
                desired, source = native_manifest(msg["desired"])
                spec = diff(desired, state)
                if source:
                    if not self.workspace:
                        raise Rejected("NATIVE_NOT_ENROLLED", "use hr serve --native-dir DIR for development builds")
                    await asyncio.to_thread(self.workspace.publish_native, source)
                if spec is None:
                    return {"code": "NOOP", "revision": state["revision"], "spec": view(state)}
            elif "worktree" in msg:
                options = {}
                if approved and msg.keys() & {"site", "file", "files", "all_matches", "joint"}:
                    raise Rejected("INVALID_SCOPE", "a cold target requires a complete worktree")
                if approved or msg.get("restart_equivalent") or msg.get("auto_resolve"):
                    from .definition_plan import resolve
                    options["grouped"] = True
                    options["delivery"] = transfer
                    if msg.get("coverage") == "diff" and self.workspace is not None:
                        from .restart import freeze
                        frozen = await asyncio.to_thread(freeze, self.workspace, msg["worktree"],
                                                         complete=bool(msg.get("auto_resolve")))
                        options["frozen"] = frozen
                    if approved:
                        options["approval"] = policy
                    if state.get("active_definition") or state.get("rollback_target"):
                        options["current"] = running_source()
                else:
                    from .source_plan import resolve

                proposal = await resolve(self.workspace, msg, state["revision"], lookup, **options)
                if proposal["code"] != "OK":
                    return proposal
                spec, source = proposal["spec"], proposal["source"]
                if proposal.get("native_build_stats"):
                    diagnostics["native_build_stats"] = proposal["native_build_stats"]
            elif "trial_id" in msg:
                record = self.records.get(msg["trial_id"])
                if record and record["result"].get("agent_generation", 0) != getattr(self, "agent_generation", 0):
                    raise Rejected("STALE_PLAN", "a Worker action ran after the trial")
                if (action != "apply" or not record or record["result"]["code"] != "TRIAL_RESTORED"
                        or record["result"].get("compare_only")):
                    raise Rejected("UNVERIFIED_TRIAL", "need a successfully restored trial")
                if msg.get("require_gain") and record["result"].get("performance", {}).get("verdict") != "IMPROVEMENT":
                    raise Rejected("GAIN_NOT_PROVEN", "no improvement established with this candidate")
                proof = record["result"]["plan"].copy()
                expected_id = proof.pop("plan_id")
                if digest(proof) != expected_id:
                    raise Rejected("PLAN_MISMATCH", "invalid trial evidence")
                plan = Plan(encode(proof), expected_id)
            elif "plan_id" in msg:
                plan = self.plans.get(msg["plan_id"])
                if not plan:
                    raise Rejected("UNKNOWN_PLAN", "plan expired or belongs to another service")
            if plan:
                spec = plan.check(state, cap)
                saved = plan.as_dict()
                source = saved["source"]
                ref = saved.get("logprob_ref")
                workload = saved.get("workload")
                if workload is not None and "trial_id" in msg:
                    from .workload import previous_output
                    expected_output = previous_output(record["result"], "trial")
                if source and source.get("scope") == "native_artifact":
                    await asyncio.to_thread(self.workspace.publish_native, source)
            elif "worktree" not in msg and "desired" not in msg:
                spec = msg["spec"]
                if type(spec) is not dict:
                    raise Rejected("INVALID_CANDIDATE", "expected a change spec")
            whole_jit = source and source.get("scope") == "triton_worktree"
            if whole_jit or (isinstance(spec.get("site"), str) and spec["site"].startswith("definitions.")):
                if not whole_jit and (not source or source.get("scope") != "complete_worktree"):
                    raise Rejected("INVALID_SCOPE", "use a complete --restart-equivalent worktree")
                if state.get("publications") or state.get("rollback_target"):
                    parent = running_source() or {}
                    if (not source.get("parent_lineage")
                            or "_live_lineage" in parent and source["parent_lineage"] != parent["_live_lineage"]
                            or source["parent_lineage"][-1] !=
                            parent.get("spec", {}).get("variant")):
                        raise Rejected("ACTIVE_REVISION", "restore the launch baseline before replacing the whole tree")
                elif source.get("parent_lineage"):
                    raise Rejected("STALE_PLAN", "active source revision changed")
                if plan:
                    from .restart import freeze
                    frozen = await asyncio.to_thread(freeze, self.workspace, str(self.workspace.root), complete=True)
                    if frozen.id != source["snapshot"]:
                        raise Rejected("STALE_WORKSPACE", "source changed after planning, create a new plan")
                    if source.get("auto_resolve"):
                        # Previously absent API, scheduler and Worker references
                        # can appear between a trial and a later publication.
                        from .definition_plan import resolve
                        refresh = {"auto_resolve": True, "worktree": str(self.workspace.root)}
                        if source.get("joint_requested"):
                            refresh["joint"] = True
                        active = parent if source.get("parent_lineage") else None
                        check = await resolve(self.workspace, refresh, state["revision"], lookup, grouped=True,
                                              approval=policy if approved else None, current=active, frozen=frozen,
                                              delivery=transfer)
                        if check.get("spec") != spec or digest(check.get("source")) != digest(source):
                            raise Rejected("STALE_PLAN", "runtime bindings changed after discovery")
                if approved:
                    if paired or benchmark or ref is not None or workload is not None:
                        raise Rejected("UNSUPPORTED", "use an independent deployment with one validation policy")
                    from .restart_reference import authorized
                    pin = await asyncio.to_thread(authorized, policy, source["snapshot"], spec["targets"])
                    if pin != source.get("approved_pin") or not spec["site"].endswith("." + pin):
                        raise Rejected("STALE_PLAN", "cold approval changed after planning")
            if getattr(self, "policy", "strict") != "agent":
                from ..live.agent_hook import PREFIX
                entries = spec.get("changes", []) if spec.get("kind") == "batch" else [spec]
                if isinstance(entries, list) and any(
                    isinstance(item, dict) and str(item.get("variant", "")).startswith(PREFIX)
                    for item in entries
                ):
                    raise Rejected("AGENT_POLICY_REQUIRED", "Worker hooks require --policy agent")
            if not request_fits(spec, len(encode(spec)) + 1024):
                raise Rejected("REQUEST_TOO_LARGE", "reduce the number or size of selected edits")
            runtime = await self.request(path, state, "plan", spec)
            if runtime["code"] != "OK":
                return runtime
            if (benchmark and isinstance(path, FrontendGroup)
                    and (paired or runtime["plan"].get("scope") != "engine_group")):
                raise Rejected("UNSUPPORTED", "benchmark needs an isolated local engine group")
            if paired:
                if runtime["plan"].get("scope") != "engine_group":
                    raise Rejected("UNSUPPORTED", "paired verification requires a Worker or scheduler plan")
                runtime["plan"]["pair"] = await self.companion.plan(path)
            fresh = Plan.create(state, spec, runtime["plan"], cap if plan is None else saved["max_level"],
                                source=source, logprob_ref=ref, workload=workload)
            if spec.get("targets") and spec["site"].startswith("definitions."):
                from ..live.family import local_targets
                # A controller receipt must contain both the plan and the
                # complete live inventory of every participant it changes.
                owners = fresh.as_dict()["modify"]
                cost = len(fresh.snapshot)
                for engine in (True, False):
                    keys = local_targets(spec["targets"], engine)
                    count = sum(name.startswith("engine") == engine for name in owners)
                    cost += count * (len(encode(keys)) + 4 * len(keys))  # two per-receiver counters
                if cost > MAX_OUT:
                    raise Rejected("RECEIVER_BUDGET", "the full receiver evidence cannot fit the receipt")
            if plan and plan.id != fresh.id:
                raise Rejected("STALE_PLAN", "runtime dependencies changed")
            plan = fresh
            self.plans[plan.id] = plan
            if len(self.plans) > 512:
                self.plans.popitem(last=False)
            if action == "plan":
                return {"code": "PLANNED", **plan.as_dict(), **diagnostics}

        if on_busy == "refuse" and state["requests"]:
            return {"code": "BUSY", "requests": state["requests"]}
        rid = msg["request_id"]
        body = {**spec, "request_id": rid, "instance": state["instance"], "expected_epoch": expected,
                "max_level": cap, "on_busy": on_busy}
        if msg.get("compare_only"):
            if (paired or isinstance(path, FrontendGroup) or (source or {}).get("scope") != "complete_worktree"
                    or source.get("validation") != "unchanged_baseline" or source.get("owner", "worker") != "worker"):
                raise Rejected("INVALID_SCOPE", "comparison requires a single Worker group with a baseline")
            body["compare_only"] = True
        if "graph_scope" in msg:
            body["graph_scope"] = msg["graph_scope"]
        if "coverage" in msg:
            from ..live.coverage import MODES, eligible
            if action != "trial" or msg["coverage"] not in MODES or workload is None:
                raise Rejected("INVALID_COVERAGE", "coverage requires a trial with a workload")
            if not eligible(plan.as_dict()["runtime"]) or (source or {}).get("strategy") != "swap_definition":
                raise Rejected("UNSUPPORTED", "coverage requires an L0 Python definition trial")
            body["coverage"] = msg["coverage"]
        if benchmark:
            body["benchmark"] = benchmark
        if ref is not None:
            body["logprob_ref"] = ref
        if workload is not None:
            body["workload"] = workload
            if expected_output is not None:
                body["expected_output"] = expected_output
        if not request_fits(body, len(encode(body)) + (2048 if paired else 1024)):
            raise Rejected("REQUEST_TOO_LARGE", "reduce the reference or candidate size before submitting")
        fingerprint = digest(msg)
        verify = None
        if action in ("trial", "apply", "rollback"):
            publication = published if action == "rollback" else plan.as_dict()
            contract = publication.get("verification") or {}
            if contract.get("mode") == "LIGHT":
                from ..verifier.application import confirm as light_confirm, reverses

                def verify(engine):
                    if not light_confirm(engine, trial=action == "trial", contract=contract):
                        return False
                    proof = engine["verification"]["plan"]
                    return (proof["spec"] == publication["spec"] and proof["undo"] == (action == "rollback")
                            and (action != "rollback" or reverses(engine, prior["result"]["evidence"])))

                if isinstance(path, FrontendGroup):
                    path.verify_publication = verify
            elif (contract.get("mode") == "FULL" and not paired
                  and not publication["spec"]["site"].startswith(("api.", "engine.", "scheduler."))
                  and publication["runtime"].get("scope") != "frontend_group"):
                from ..verifier.session import publication as full_publication
                previous = prior["result"]["evidence"] if action == "rollback" else None

                def verify(engine):
                    return full_publication(engine, publication, action, previous)

                if isinstance(path, FrontendGroup):
                    path.verify_publication = verify
            if (publication.get("source") or {}).get("scope") == "complete_worktree":
                from .restart_reference import verified
                previous = prior["result"]["evidence"] if action == "rollback" else None

                def verify(engine):
                    return verified(engine, publication, action, previous, compare_only=bool(msg.get("compare_only")))

                if isinstance(path, FrontendGroup):
                    path.verify_publication = verify
                    path.verify_pending = lambda result: verified(result, publication, action, previous, pending=True)
        if staged is not None:
            if action != "apply" or isinstance(path, FrontendGroup) or not verify:
                raise Rejected("UNSUPPORTED", "candidate requires a single verified API")
            self.transactions_started += 1
            return await self.request(path, state, "v2.install", dict(staged, body=body))
        intent = {"code": "IN_PROGRESS", "request_id": rid, "base_revision": expected}
        self.records.save(rid, fingerprint, intent)
        self.transactions_started += 1
        self.uncertain = rid
        if isinstance(path, FrontendGroup):
            def decide(decision):
                intent["decision"] = decision
                self.records.save(rid, fingerprint, {**intent, "plan": plan.as_dict() if plan else None})
            try:
                reply = await path.execute(action, body, decide)
            except (Exception, asyncio.CancelledError):
                if paired:
                    await self.companion.isolate(path)
                raise
        else:
            route = "v2.reverse" if defer_rollback and action == "rollback" else action
            reply = await self.request(path, state, route, body)
        code = reply["code"]
        want = {"trial": "TRIAL_RESTORED", "apply": "COMMITTED", "rollback": "ROLLED_BACK",
                "limits-reference": "REFERENCE", "restart-reference": "REFERENCE"}[action]
        if code == want and action == "restart-reference":
            from .restart_reference import confirmed
            if not confirmed(reply, self.restart):
                code = "RECOVERY_REQUIRED"
        if code == want and verify and not verify(reply.get("engine", reply)):
            code = "RECOVERY_REQUIRED"
        if code == want and action == "limits-reference":
            from ..live.reference import confirmed
            if not confirmed(reply, msg["prior"]):
                code = "RECOVERY_REQUIRED"
        if code == want and paired:
            from .pd_probe import confirmed
            if not confirmed(reply.get("engine", {}).get("pd"), path.link, action,
                             getattr(path, "previous_pd", None)):
                code = "RECOVERY_REQUIRED"
        if code == want and workload is not None:
            from .workload import confirmed
            if not confirmed(workload, reply.get("engine", reply), action, state["topology"].get("dp", 1),
                             expected_output, benchmark):
                code = "RECOVERY_REQUIRED"
        elif code == want and benchmark and not isinstance(path, FrontendGroup):
            from .evaluator import confirmed_group
            if not confirmed_group(reply.get("benchmark"), benchmark, 1, single=True,
                                   operator_only=reply.get("operator_only"), unexercised=reply.get("unexercised")):
                code = "RECOVERY_REQUIRED"
        if code == want and ref is not None:
            from .reference import confirmed
            if not confirmed(ref, reply.get("engine", reply).get("logprob", {}), action,
                             state["topology"].get("dp", 1)):
                code = "RECOVERY_REQUIRED"
        if code == want and (
            reply.get("instance") != state["instance"] or reply.get("request_id") != rid
            or reply.get("epoch") != expected + int(action in ("apply", "rollback"))
            or (action == "trial" and reply.get("baseline_restored") is not True)
        ):
            code = "RECOVERY_REQUIRED"
        if code not in (want, "BUSY", "REJECTED", "STALE_INSTANCE"):
            code = "RECOVERY_REQUIRED"
        if defer_rollback and action == "rollback" and code == "REJECTED":
            from ..verifier.application import recovered_decision
            code = ("RESTORED_AFTER_ERROR" if recovered_decision(
                reply, rid, state["instance"], expected, undo=True) else "RECOVERY_REQUIRED")
        if code == "RECOVERY_REQUIRED" and paired:
            await self.companion.isolate(path)
        if "coverage" in body:
            from ..live.coverage import checked
            engine = reply.get("engine", reply)
            engine["phase_coverage"] = checked(engine, plan.as_dict())
            if body["coverage"] == "diff":
                from ..live.diff_coverage import locate
                engine["diff_coverage"] = await asyncio.to_thread(locate, engine, source, frozen, parent.get("source"))
        result = {"code": code, "request_id": rid, "base_revision": expected,
                  "revision": reply.get("epoch"), "evidence": reply, **diagnostics}
        if "decision" in intent:
            result["decision"] = intent["decision"]
        if plan:
            result["plan"] = plan.as_dict()
        if code == "TRIAL_RESTORED":
            result["baseline_restored"] = True
            if getattr(self, "agent_generation", 0):
                result["agent_generation"] = self.agent_generation
            if msg.get("compare_only"):
                result["compare_only"] = True
            else:
                result["trial_id"] = rid
        if code == "ROLLED_BACK":
            result["restored_revision"] = published["base_revision"]
        if code == "REFERENCE":
            result.update(pin=reply["pin"], profile=reply["evidence"]["deployment"])
        measured = reply.get("engine", reply).get("benchmark")
        if measured is not None:
            result["performance"] = {k: v for k, v in measured.items()
                                     if k not in ("before", "candidate", "restored")}
        self.records.save(rid, fingerprint, result)
        if code in ("COMMITTED", "ROLLED_BACK"):
            self.history.append({"revision": result["revision"], "request_id": rid, "outcome": code,
                                 "change": plan.as_dict()["spec"] if plan else spec})
        if code != "RECOVERY_REQUIRED":
            self.uncertain = None
        from .capabilities import record
        record(self, [s for _, s in members], result)
        return result

    async def _agent_action(self, path, state, msg):
        """Fence all ranks, but don't claim a publication or automatic undo."""
        from .engine_group import lead

        rid = msg["request_id"]
        fingerprint = digest(msg)
        body = {"variant": msg["variant"], "request_id": rid, "instance": state["instance"],
                "expected_epoch": state["revision"]}
        base = {"request_id": rid, "base_generation": self.agent_generation}
        self.records.save(rid, fingerprint, {"code": "IN_PROGRESS", **base})
        self.uncertain = rid
        self.transactions_started += 1
        grouped = isinstance(path, FrontendGroup)
        if grouped:
            try:
                await path.phase("fence", epoch=state["revision"], policy="drain")
            except Rejected as exc:
                reply = {"code": "BUSY", "reason": str(exc)}
            else:
                reply = await lead(path, "agent_worker", body, write=True)
        else:
            reply = await self.request(path, state, "agent_worker", body)
        code = reply.get("code")
        if code == "WORKER_ACTION_RETURNED" and reply.get("request_id") == rid:
            self.agent_generation += 1
            self.plans.clear()
        elif code not in ("BUSY", "REJECTED", "STALE_INSTANCE"):
            code = "RECOVERY_REQUIRED"
        if grouped and code != "RECOVERY_REQUIRED":
            await path.phase("cancel")
        result = {"code": code, **base, "agent_generation": self.agent_generation,
                  "verified": False, "managed_transaction": False, "evidence": reply}
        self.records.save(rid, fingerprint, result)
        if code != "RECOVERY_REQUIRED":
            self.uncertain = None
        return result

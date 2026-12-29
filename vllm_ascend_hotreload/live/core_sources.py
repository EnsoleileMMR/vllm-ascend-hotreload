"""Use the shared function transaction on live EngineCore scheduler objects."""
from types import SimpleNamespace

from . import packages
from .discovery import process, resolve_signed
from .family import source_owner, validate_family
from .plan import classify
from .worker import Participant


class SchedulerOwner(Participant):
    """Serialized by the EngineCore utility loop. No device or per-step hook."""

    role = "engine"

    def __init__(self, core):
        self.core = core
        self.worker = SimpleNamespace(rank=getattr(core, "engine_index", 0))
        self._init_code()

    def status(self):
        return self._code_status()

    def _check_binding(self, patch):
        if patch and any(member.target.owner is not self.core.scheduler for member in patch.members):
            raise ValueError("scheduler identity changed")

    def _classify(self, spec, *, resolved=None):
        validate_family(spec)
        if (not self.managed or not spec["site"].startswith("definitions.") or source_owner(spec) == "worker"
                or len(spec["site"].split(".")) != 3 or len(self.layers) >= 15):
            raise ValueError("expected a complete scheduler definition set")

        def lookup(identity):
            sites = {}
            roots = [("engine", self.core), ("engine.scheduler", self.core.scheduler)]
            info = process("engine", identity, roots, resolved=sites)
            return sites, {"process": info}

        targets = tuple(spec["targets"])
        grant = packages.approved.resolve("python", spec["site"], spec["variant"])
        effects = []
        live = resolve_signed(grant, self, targets, owner_lookup=lookup, effects=effects)
        if resolved is not None:
            resolved.update(live)
        plan = classify("python", spec["site"], spec["variant"], in_model=False, graphs=False)
        return plan.definitions(targets, live, engine=True, effects=effects)


def run(core, state, payload, drained):
    phase, data = payload["phase"], payload["body"]
    result = {"rank": getattr(core, "engine_index", 0)}
    touched = False
    try:
        if phase not in ("status", "plan") and not drained:
            raise RuntimeError("scheduler is not drained")
        if state.observing or state.schedule_patch or state.history:
            raise ValueError("scheduler has an active observer, wrapper or configuration")
        if state.source_owner is None:
            state.source_owner = SchedulerOwner(core)
        owner = state.source_owner
        if phase == "plan":
            if owner.stage != "clean":
                raise RuntimeError("a previous scheduler update is incomplete")
            value = owner._classify(data).to_dict()
        elif phase == "status":
            if data.get("tool_inventory"):
                from .tool_window import inspect
                value = inspect(owner, data)
            else:
                value = owner.status()
        else:
            fn = getattr(state.original_schedule, "__func__", None)
            touched = any(p and fn in p.changes for p in
                          (owner.active, owner.pending, owner.before, getattr(owner.parent_probe, "patch", None)))
            value = owner.transition(phase, data)
        return {**result, "ok": True, **value}
    except Exception as exc:
        return {**result, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:260]}
    finally:
        # Keep the scheduler's existing ownership check in sync with our own
        # reversible __code__ write. It still detects any unrelated mutation.
        if touched and phase in ("install", "seal", "collect", "abort", "recover_close", "active-open", "active-close",
                                 "tool-open", "tool-close"):
            state.original_code = fn.__code__

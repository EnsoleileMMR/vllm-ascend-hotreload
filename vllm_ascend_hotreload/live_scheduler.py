"""Opt-in L0 and L4 utilities for the EngineCoreProc that owns the live scheduler.

Register as a vllm.general_plugins entry point and set RSI_LIVE_SCHEDULER=1
before launch. The single engine owner calls
client.engine_core.call_utility_async("rsi_scheduler", payload). For writes,
first await client.pause_generation(mode="wait", clear_cache=False), keep
exclusive ownership through verification, then resume only if consistent.
The epoch and bounded undo history are local to this EngineCore lifetime.

Admission and step budgets are live attributes. The independent long-prefill
cap is read from the shared EngineCore scheduler configuration on each step.
Buffer sizes, graph plans and KV pool geometry retain their startup values.
The L0 schedule dispatch sits inside the budget observer. Binding or restoring
a schedule wrapper changes its own generation and preserves all L4 metrics.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
import os


_LIMITS = ("max_num_active_reqs", "max_num_scheduled_tokens")
_PREFILL = "long_prefill_token_threshold"
_FIELDS = (*_LIMITS, _PREFILL)
_HISTORY_LIMIT = 32
_inspecting = ContextVar("rsi_inspecting", default=False)


@contextmanager
def _inspection():
    """Control RPCs may read the same methods we are measuring in inference."""
    token = _inspecting.set(True)
    try:
        yield
    finally:
        _inspecting.reset(token)


def _limits(scheduler) -> tuple[int, int]:
    return scheduler.max_num_active_reqs, scheduler.max_num_scheduled_tokens


def _settings(scheduler) -> tuple[int, int, int]:
    return (*_limits(scheduler), getattr(scheduler.scheduler_config, _PREFILL, 0))


def _capacity(scheduler) -> tuple[int, int]:
    config = scheduler.scheduler_config
    return (
        config.max_num_active_seqs if config.max_num_active_seqs is not None else config.max_num_seqs,
        config.max_num_scheduled_tokens
        if config.max_num_scheduled_tokens is not None
        else config.max_num_batched_tokens,
    )


def step_idle(core) -> bool:
    """Called in a serialized engine utility, never inside model execution."""
    queue = core.batch_queue
    if queue:
        return False
    missing = object()
    deferred = getattr(core, "deferred_step", missing)
    if deferred is not missing:
        return deferred is None

    # Some engines finish the deferred sample inside step_with_batch_queue
    # and append its future before returning to the utility loop. Absence
    # of a field alone does not prove this. Check the actual bound step.
    from types import MethodType
    step = getattr(core, "step_fn", None)
    name = "step" if queue is None else "step_with_batch_queue"
    if (type(step) is not MethodType or step.__self__ is not core
            or step.__func__ is not getattr(type(core), name, None)):
        return False
    code = step.__func__.__code__
    names = code.co_names
    if "deferred_step" in names or "update_from_output" not in names:
        return False
    if queue is None:
        return "_wait_for_output" in names and "execute_model" in names
    return ("deferred_scheduler_output" in code.co_varnames and "sample_tokens" in names
            and "appendleft" in names and "batch_queue" in names)


@_inspection()
def _drained(core) -> bool:
    # Both abort and wait cause PAUSED_NEW. A paused scheduler also excludes
    # some waiting requests from has_work(), including streaming sessions.
    scheduler = core.scheduler
    if getattr(scheduler, "connector", None) is not None:
        from .managed.pd_transfer import idle, supported
        if not supported(core) or not idle(scheduler) or getattr(core, "_rsi_receive", None) is not None:
            return False
    if not (
        getattr(core, "_rsi_wait_requested", False)
        and core.reject_new_requests
        and scheduler.pause_state.name == "PAUSED_NEW"
        and core._checkpoint_state.name == "RUNNING"
        and core.is_running()
        and not core.model_executor.is_sleeping
    ):
        return False
    future = core._rsi_wait_result
    if future is not None and (not future.done() or future.cancelled() or future.exception() is not None):
        return False
    return not (
        core.has_work()
        or not step_idle(core)
        or scheduler.requests
        or scheduler.num_waiting_for_streaming_input
        or any(scheduler.get_request_counts())
    )


@dataclass
class _Metrics:
    steps: int = 0
    peak_active_reqs: int = 0
    peak_scheduled_tokens: int = 0
    total_scheduled_tokens: int = 0
    admission_limit_hits: int = 0
    token_limit_hits: int = 0
    peak_prefill_tokens: int = 0
    peak_contended_prefill_tokens: int = 0
    prefill_limit_hits: int = 0
    prefill_limit_violations: int = 0
    limit_violations: int = 0
    observation_errors: int = 0

    def _prefills(self, scheduler, output, threshold: int, eligible: int) -> bool:
        # schedule() returns *after* _update_after_schedule increments each
        # request's num_computed_tokens. Intersect the step with the original
        # prompt, including the last chunk even when is_prefill_chunk is false.
        counts = getattr(output, "num_scheduled_tokens", None)
        if counts is None and not threshold and not scheduler.requests:
            return False  # Aggregate-only adapters without request metadata.
        if not counts or sum(counts.values()) != output.total_num_scheduled_tokens:
            raise ValueError("inconsistent per-request token counts")
        cfg = scheduler.scheduler_config
        cap = threshold if eligible > 1 and cfg.enable_chunked_prefill else 0
        if cap and scheduler.adaptive_long_prefill_threshold:
            cap = max(cap, cfg.max_num_batched_tokens // eligible)
        violations = 0
        for rid, count in counts.items():
            req = scheduler.requests[rid]
            start = req.num_computed_tokens - count
            if start < 0 or count < 0:
                raise ValueError("invalid request token range")
            prefill = min(count, req.num_prompt_tokens - start)
            if prefill <= 0:
                continue
            self.peak_prefill_tokens = max(self.peak_prefill_tokens, prefill)
            if eligible > 1:
                self.peak_contended_prefill_tokens = max(self.peak_contended_prefill_tokens, prefill)
                self.prefill_limit_hits += int(prefill == cap)
                violations += int(0 < cap < prefill)
        self.prefill_limit_violations += violations
        return bool(violations)

    def observe(self, scheduler, output, limits: tuple[int, int, int], eligible: int) -> None:
        # Never interfere with inference if the instrumentation API changes.
        try:
            tokens = output.total_num_scheduled_tokens
            if not tokens:
                return
            active = len(scheduler.running) + scheduler.num_waiting_for_streaming_input
            self.steps += 1
            self.peak_active_reqs = max(self.peak_active_reqs, active)
            self.peak_scheduled_tokens = max(self.peak_scheduled_tokens, tokens)
            self.total_scheduled_tokens += tokens
            self.admission_limit_hits += int(active == limits[0])
            self.token_limit_hits += int(tokens == limits[1])
            over_budget = active > limits[0] or tokens > limits[1]
            self.limit_violations += int(over_budget)
            if self._prefills(scheduler, output, limits[2], eligible) and not over_budget:
                self.limit_violations += 1
        except Exception:
            self.observation_errors += 1


class _LiveLimits:
    """Serialized by the engine utility loop, never the API server's lock."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.config = scheduler.scheduler_config
        self.has_prefill_cap = hasattr(self.config, _PREFILL)
        self.capacity = _capacity(scheduler)
        self.current = (*self.capacity, _settings(scheduler)[2])
        self.epoch = 0
        self.history: list[tuple[int, int, int]] = []
        self.metrics = _Metrics()
        self.quarantined = False
        self.schedule_generation = 0
        self.schedule_patch = None
        self.source_owner = None
        self.original_schedule = self.dispatch = scheduler.schedule
        self.original_code = getattr(self.original_schedule, "__code__", None)

        @wraps(self.original_schedule)
        def observe(*args, **kwargs):
            # vLLM computes eligibility before moving waiting requests into
            # RUNNING. A single remaining request can use the entire budget.
            try:
                eligible = sum(scheduler.get_request_counts())
            except Exception:
                self.metrics.observation_errors += 1
                eligible = 0
            output = self.dispatch(*args, **kwargs)
            self.metrics.observe(scheduler, output, self.current, eligible)
            return output

        # The legacy HTTP benchmark explicitly reads live step counts. Named
        # deployments arm this only for limit verification or a schedule patch.
        self.observer = observe
        self.observer_code = observe.__code__
        self.had_schedule = "schedule" in vars(scheduler)
        self.previous_schedule = vars(scheduler).get("schedule")
        self.observing = False
        if not os.getenv("ASCEND_HOTRELOAD_SESSION"):
            self._observe(True)

    def _observe(self, enabled):
        if self.observing == enabled:
            return
        if enabled:
            self.scheduler.schedule = self.observer
        elif self.had_schedule:
            self.scheduler.schedule = self.previous_schedule
        else:
            del self.scheduler.schedule
        self.observing = enabled

    def _owns_method(self):
        current = getattr(self.scheduler, "schedule", None)
        if self.observing:
            return current is self.observer
        if self.had_schedule != ("schedule" in vars(self.scheduler)):
            return False
        original = self.original_schedule
        return current is original or (
            getattr(original, "__self__", None) is self.scheduler
            and getattr(current, "__self__", None) is self.scheduler
            and getattr(original, "__func__", None) is not None
            and original.__func__ is getattr(current, "__func__", None)
        )

    def _validate(self, core, target: tuple[int, int, int]) -> str | None:
        active, tokens, threshold = target
        if any(type(n) is not int for n in target):
            return "INVALID_LIMIT"
        if not 1 <= active <= self.capacity[0] or not 1 <= tokens <= self.capacity[1]:
            return "CAPACITY"
        if target == self.current:
            return "UNCHANGED"
        scheduler = self.scheduler
        config = scheduler.scheduler_config
        if threshold != self.current[2]:
            if not hasattr(config, _PREFILL) or not config.enable_chunked_prefill:
                return "PREFILL_UNSUPPORTED"
            if not 0 <= threshold < min(tokens, scheduler.max_model_len, config.max_num_batched_tokens):
                return "PREFILL_RANGE"
            cls = getattr(config, "scheduler_cls", None)
            if isinstance(cls, type):
                cls = f"{cls.__module__}.{cls.__qualname__}"
            if (getattr(config, "async_scheduling", False) or getattr(scheduler, "_balance_enabled", False)
                    or cls not in (None, "vllm.v1.core.sched.scheduler.Scheduler")):
                return "PREFILL_SCHEDULER"
            if (getattr(config, "long_prefill_token_threshold_adaptive", None) is not False
                    or getattr(scheduler, "adaptive_long_prefill_threshold", None) is not False):
                return "ADAPTIVE_PREFILL"
            if getattr(scheduler, "num_prefill_lookahead", 0) or getattr(scheduler, "is_encoder_decoder", False):
                return "PREFILL_UNSUPPORTED"
            # Older schedulers can classify long requests for separate
            # concurrency quotas. This utility only targets the per-step cap.
            if (getattr(config, "max_num_partial_prefills", 1) != 1
                    or getattr(config, "max_long_partial_prefills", 1) != 1):
                return "PARTIAL_PREFILL_QUOTA"
        if tokens != self.current[1]:
            # A non-chunkable request larger than the step budget could
            # otherwise remain permanently queued. Keep runner shapes fixed.
            floor = config.max_num_seqs if config.enable_chunked_prefill else scheduler.max_model_len
            if tokens < max(floor, config.max_num_seqs):
                return "TOKEN_BUDGET"
        if tokens != self.current[1] or threshold != self.current[2]:
            mm = core.vllm_config.model_config.multimodal_config
            if (config.disable_chunked_mm_input and (mm is not None or getattr(config, "is_multimodal_model", False))
                    and not getattr(mm, "language_model_only", False)):
                return "UNSPLITTABLE_MEDIA"
            if scheduler.need_mamba_block_aligned_split:
                return "MAMBA_ALIGNMENT"
        if len(self.history) >= _HISTORY_LIMIT:
            return "HISTORY_FULL"
        return None

    def _write(self, target: tuple[int, int, int]) -> None:
        if _limits(self.scheduler) != target[:2]:
            self.scheduler.max_num_active_reqs, self.scheduler.max_num_scheduled_tokens = target[:2]
        # Preserve the exact shared object held by Scheduler and EngineCore.
        # A normal step budget change never touches its startup capacity.
        if getattr(self.config, _PREFILL, 0) != target[2]:
            self.config.long_prefill_token_threshold = target[2]
        actual = _settings(self.scheduler)
        if actual != target or any(type(n) is not int for n in actual):
            raise RuntimeError("scheduler did not retain requested settings")

    @_inspection()
    def handle(self, core, payload: dict) -> dict:
        scheduler = core.scheduler
        drained = _drained(core)
        invalid_binding = False
        if self.schedule_patch is not None:
            from .live.schedule_patch import _Patch
            invalid_binding = type(self.schedule_patch) is not _Patch

        def reply(code, ok=False, **extra):
            return dict(
                ok=ok,
                code=code,
                epoch=self.epoch,
                depth=len(self.history),
                drained=drained,
                capacity=dict(zip(_LIMITS, self.capacity)),
                metrics=asdict(self.metrics),
                schedule_generation=self.schedule_generation,
                schedule_patch=None if invalid_binding or self.schedule_patch is None else self.schedule_patch.status(),
                **dict(zip(_FIELDS, _settings(scheduler))),
                **extra,
            )

        if self.quarantined or invalid_binding:
            self.quarantined = True
            return reply("QUARANTINED")
        if self.source_owner is not None and self.source_owner.stage == "clean" and self.source_owner.active:
            if not self.source_owner.active._owned():
                self.quarantined = True
                return reply("QUARANTINED")
        settings = _settings(scheduler)
        shared_config = (
            getattr(core.vllm_config, "scheduler_config", None) is self.config
            and getattr(getattr(scheduler, "vllm_config", None), "scheduler_config", None) is self.config
        )
        if (
            scheduler is not self.scheduler
            or not self._owns_method()
            or getattr(self.observer, "__code__", None) is not self.observer_code
            or getattr(self.observer, "__wrapped__", None) is not self.original_schedule
            or getattr(self.original_schedule, "__code__", None) is not self.original_code
            or type(self.schedule_generation) is not int or self.schedule_generation < 0
            or self.schedule_generation % 2 != int(self.schedule_patch is not None)
            or self.dispatch is not (self.schedule_patch or self.original_schedule)
            or (self.schedule_patch is not None and not self.schedule_patch.current)
            or scheduler.scheduler_config is not self.config
            or self.has_prefill_cap != hasattr(self.config, _PREFILL)
            or (self.has_prefill_cap and not shared_config)
            or _capacity(scheduler) != self.capacity
            or settings != self.current
            or any(type(n) is not int for n in settings)
        ):
            self.quarantined = True
            return reply("QUARANTINED")

        if payload == {"action": "status"}:
            return reply("OK", True)
        action = payload.get("action") if type(payload) is dict else None
        if action == "source_phase" and os.getenv("ASCEND_HOTRELOAD_SESSION"):
            from .live.core_sources import run
            return reply("OK", True, owners=[run(core, self, payload, drained)])
        if action == "end_verification" and os.getenv("ASCEND_HOTRELOAD_SESSION"):
            if not drained:
                return reply("NOT_DRAINED")
            if not self.schedule_patch:
                self._observe(False)
            return reply("DONE", True)
        if action in ("schedule_plan", "schedule_apply", "schedule_restore"):
            from .live.schedule_patch import change
            if action == "schedule_apply" and drained:
                self._observe(True)
            return reply(*change(self, payload, drained))
        if action not in ("plan", "apply", "rollback", "reset_metrics"):
            return reply("INVALID_ACTION")
        fields = payload.keys() - {"action", "expected_epoch"}
        if action in ("plan", "apply"):
            if not fields or not fields.issubset(_FIELDS):
                return reply("INVALID_FIELDS")
        elif fields:
            return reply("INVALID_FIELDS")
        epoch = payload.get("expected_epoch")
        if type(epoch) is not int or epoch != self.epoch:
            return reply("STALE")
        if action in ("plan", "apply"):
            target = tuple(payload.get(name, value) for name, value in zip(_FIELDS, self.current))
            reason = self._validate(core, target)
            if reason:
                return reply(reason)
            if action == "plan":
                keys = _FIELDS if _PREFILL in fields else _LIMITS
                return reply("PLANNED", True, target=dict(zip(keys, target)))
        if not drained:
            return reply("NOT_DRAINED")
        if action == "reset_metrics":
            self._observe(True)
            self.metrics = _Metrics()
            return reply("RESET", True)
        if action == "rollback":
            if not self.history:
                return reply("NO_HISTORY")
            target = self.history[-1]

        try:
            self._write(target)
        except Exception:
            try:
                self._write(self.current)
            except Exception:
                self.quarantined = True
                return reply("QUARANTINED")
            return reply("WRITE_REJECTED")

        if action == "rollback":
            self.history.pop()
        else:
            self.history.append(self.current)
        self.current = target
        self.metrics = _Metrics()
        self.epoch += 1
        return reply("ROLLED_BACK" if action == "rollback" else "COMMITTED", True)


def _rsi_scheduler(core, payload: dict, *, group=False) -> dict:
    if (os.getenv("ASCEND_HOTRELOAD_SESSION") and type(payload) is dict
            and payload.get("action") == "source_inventory"):
        from .live.discovery import process
        observation = process("engine", payload["identity"], [("engine", core), ("engine.scheduler", core.scheduler)])
        return {"ok": True, "code": "OK", "processes": [{**observation, "dp": getattr(core, "engine_index", 0)}]}
    config = core.vllm_config
    parallel = config.parallel_config
    paired = False
    if group and core.scheduler.connector is not None:
        from .managed.pd_transfer import supported
        paired = supported(core)
    if (
        (parallel.data_parallel_size != 1 and not (group and os.getenv("ASCEND_HOTRELOAD_SESSION")))
        or parallel.pipeline_parallel_size != 1
        or getattr(parallel, "nnodes", 1) != 1
        or config.speculative_config is not None
        or (core.scheduler.connector is not None and not paired)
        or core.scheduler.ec_connector is not None
    ):
        return {"ok": False, "code": "UNSUPPORTED_ENGINE", "drained": False}
    if type(payload) is dict and str(payload.get("action", "")).startswith("kv_"):
        from .live.quota_control import engine
        return engine(core, payload)
    state = getattr(core, "_rsi_live_limits", None)
    if state is None:
        state = core._rsi_live_limits = _LiveLimits(core.scheduler)
    return state.handle(core, payload)


def _install(core_class) -> None:
    if getattr(core_class, "rsi_scheduler", None) is _rsi_scheduler:
        return
    if hasattr(core_class, "rsi_scheduler"):
        raise RuntimeError("EngineCoreProc.rsi_scheduler is already registered")
    if os.getenv("ASCEND_HOTRELOAD_SESSION"):
        from .managed.collectives import utility
        if hasattr(core_class, "rsi_group"):
            raise RuntimeError("EngineCoreProc.rsi_group is already registered")
        core_class.rsi_group = utility
    pause = core_class.pause_generation

    @wraps(pause)
    @_inspection()
    def record_pause(self, mode="abort", clear_cache=True):
        self._rsi_wait_requested = False
        result = pause(self, mode=mode, clear_cache=clear_cache)
        self._rsi_wait_result = result
        self._rsi_wait_requested = mode == "wait"
        return result

    core_class.pause_generation = record_pause
    core_class.rsi_scheduler = _rsi_scheduler


def register() -> None:
    if os.getenv("ASCEND_HOTRELOAD_SESSION"):
        import logging
        try:
            from vllm import plugins
            from .managed.endpoint import enable_default_loader
            if "VLLM_PLUGINS" not in os.environ:
                enable_default_loader(plugins)
            from vllm.v1.engine.core import EngineCoreProc
            _install(EngineCoreProc)
            from .managed.worker_rpc import install
            install()
            from vllm.v1.worker import worker_base
            from .live import lifecycle
            lifecycle.install(worker_base)
        except Exception:
            os.environ["RSI_LIVE_SCHEDULER"] = "0"
            logging.getLogger(__name__).exception("Unavailable reload adapter, preserving native service")
        return
    if os.getenv("RSI_LIVE_SCHEDULER") == "1":
        from vllm.v1.engine.core import EngineCoreProc

        _install(EngineCoreProc)

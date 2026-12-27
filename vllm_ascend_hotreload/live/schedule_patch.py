"""L0 dispatch for a synchronous schedule method on an already-loaded EngineCore.

Scheduling mutates queues and KV ownership before returning. A signed wrapper
gets one call to the original and an immutable view of that step. Only the
original SchedulerOutput reaches the engine. These guards catch programming
errors. Signed Python still has full EngineCore privileges.
"""

import ast
from asyncio import CancelledError
from hashlib import sha256
import inspect
import sys
from threading import get_ident
from typing import NamedTuple

from . import approved, packages


SITE = "engine.scheduler.schedule"
_ASYNC = "vllm.v1.core.sched.async_scheduler"


def _supported_owner(state):
    """AsyncScheduler overlaps execution. Its inherited schedule() is still a normal method."""
    if getattr(state.scheduler, "_balance_enabled", False):
        return False
    cls = getattr(state.config, "scheduler_cls", None)
    if isinstance(cls, type):
        cls = f"{cls.__module__}.{cls.__qualname__}"
    if not getattr(state.config, "async_scheduling", False):
        return cls in (None, "vllm.v1.core.sched.scheduler.Scheduler")
    if cls not in (None, _ASYNC + ".AsyncScheduler"):
        return False
    # Inspect the module already used to create the live scheduler. Depending
    # on patch order, its actual base can be the upstream or Ascend class.
    # Never import or re-resolve a replacement class during a transaction.
    module = sys.modules.get(_ASYNC)
    owner = type(state.scheduler)
    base = getattr(module, "Scheduler", None)
    if (owner is not getattr(module, "AsyncScheduler", None) or not isinstance(base, type)
            or owner.__bases__ != (base,) or "schedule" in vars(owner)):
        return False
    return (f"{base.__module__}.{base.__qualname__}" in (
                "vllm.v1.core.sched.scheduler.Scheduler",
                "vllm_ascend.patch.platform.patch_balance_schedule.BalanceScheduler",
            )
            and inspect.ismethod(state.original_schedule)
            and state.original_schedule.__self__ is state.scheduler
            and state.original_schedule.__func__ is vars(base).get("schedule"))


class _Step(NamedTuple):
    total_num_scheduled_tokens: int
    num_scheduled_requests: int


def _candidate(variant):
    """Authenticate and validate syntax without running module initialization."""
    grant = approved.resolve("python", SITE, variant)
    approved._check_entry("python", grant.payload)
    module = ast.parse(grant.payload.decode("utf-8"))
    for node in module.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            continue
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and all(isinstance(t, ast.Name) and t.id != "replace" for t in node.targets)):
            continue
        if not isinstance(node, ast.FunctionDef) or node.name != "replace":
            raise ValueError("schedule modules may only define constants and replace")
        if (node.returns or getattr(node, "type_params", ())
                or any(isinstance(n, ast.arg) and n.annotation for n in ast.walk(node))
                or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.AsyncFunctionDef, ast.Await))
                       for n in ast.walk(node))):
            raise ValueError("expected an unannotated synchronous schedule wrapper")
    return grant


class _Patch:
    def __init__(self, state, variant, grant):
        self.state = state
        self.original = state.original_schedule
        self.generation = state.schedule_generation + 1
        self.variant = variant
        self.digest = grant.digest if grant else sha256(
            (SITE + ":observe:" + inspect.getsource(_Patch)).encode()
        ).hexdigest()
        self.replace = self.entry = packages._module(grant).replace if grant else None
        self.replace_code = getattr(self.replace, "__code__", None)
        self.owner = get_ident()
        self.busy = False
        self.calls = self.errors = self.original_calls = self.original_errors = 0
        self.blocked_calls = self.fallbacks = self.bypassed = 0
        self.last_error = None

    @property
    def current(self):
        s = self.state
        return (s.schedule_patch is self and s.dispatch is self and s.schedule_generation == self.generation
                and getattr(s.scheduler, "schedule", None) is s.observer and self.original is s.original_schedule
                and self.replace is self.entry and getattr(self.replace, "__code__", None) is self.replace_code)

    def status(self):
        return dict(site=SITE, variant=self.variant, digest=self.digest, stats=dict(
            current=self.current, installed=self.state.schedule_patch is self, calls=self.calls,
            errors=self.errors, disabled=bool(self.errors), original_calls=self.original_calls,
            original_errors=self.original_errors, blocked_calls=self.blocked_calls,
            fallbacks=self.fallbacks, bypassed=self.bypassed, last_error=self.last_error,
        ))

    def _error(self, code):
        self.last_error = code
        self.errors += 1

    def _block(self, code):
        self.blocked_calls += 1
        self._error(code)
        raise RuntimeError(code)

    def _run(self, args, kwargs):
        self.original_calls += 1
        try:
            return self.original(*args, **kwargs)
        except BaseException:
            self.original_errors += 1
            raise

    def __call__(self, *args, **kwargs):
        if self.busy or not self.current or get_ident() != self.owner:
            self._block("INVALID_DISPATCH")
        if self.errors:
            # Never call a failed candidate again, including during drain.
            self.bypassed += 1
            return self._run(args, kwargs)
        self.calls += 1
        if self.replace is None:
            return self._run(args, kwargs)
        # Only expose the live vLLM signature schedule(throttle_prefills=False).
        # Passing through a future mutable argument could let a candidate edit
        # engine state before the identity check in once().
        if (len(args) + len(kwargs) > 1 or (args and type(args[0]) is not bool)
                or (kwargs and type(kwargs.get("throttle_prefills")) is not bool)):
            self._error("UNSUPPORTED_ARGUMENTS")
            self.fallbacks += 1
            return self._run(args, kwargs)

        self.busy = active = True
        attempted = False
        output = view = failure = None

        def once(*a, **kw):
            nonlocal attempted, output, view, failure
            if not active or get_ident() != self.owner or not self.current:
                self._block("EXPIRED_CALL")
            if attempted or self.errors:
                self._block("DUPLICATE_CALL")
            if (len(a) != len(args) or any(x is not y for x, y in zip(a, args))
                    or kw.keys() != kwargs.keys() or any(kw[k] is not v for k, v in kwargs.items())):
                self._block("CHANGED_ARGUMENTS")
            attempted = True
            try:
                output = self._run(args, kwargs)
            except BaseException as exc:
                failure = exc
                raise
            view = _Step(int(output.total_num_scheduled_tokens), len(getattr(output, "num_scheduled_tokens", {})))
            return view

        try:
            try:
                result = self.replace(once, *args, **kwargs)
                active = False
                if result is not view or view is None:
                    if inspect.iscoroutine(result):
                        result.close()
                    if not self.errors and failure is None:
                        if inspect.isawaitable(result) or inspect.isasyncgen(result) or inspect.isgenerator(result):
                            self._error("ASYNC_RESULT")
                        else:
                            self._error("CHANGED_RESULT" if attempted else "MISSING_CALL")
            except (Exception, CancelledError):
                if failure is None and not self.errors:
                    self._error("WRAPPER_EXCEPTION")
                active = False
            # A wrapper may have caught an exception from the real scheduler.
            # Its side effects are unknown. Propagate the error without retry.
            if failure is not None:
                raise failure
            if self.errors:
                self.fallbacks += 1
            return output if attempted else self._run(args, kwargs)
        finally:
            # A retained callback must not retain requests or the step output.
            active = self.busy = False
            output = view = failure = args = kwargs = None


def change(state, payload, drained):
    """Called under the EngineCore utility loop after the shared identity checks."""
    if payload.keys() != {"action", "variant", "generation"}:
        return "INVALID_FIELDS", False
    generation, variant, action = payload["generation"], payload["variant"], payload["action"]
    if type(generation) is not int or generation != state.schedule_generation:
        return "STALE", False
    if type(variant) is not str or (variant != "observe" and not packages.signed(variant)):
        return "INVALID_VARIANT", False
    if action != "schedule_plan" and not drained:
        return "NOT_DRAINED", False
    if action == "schedule_restore":
        if state.schedule_patch is None or state.schedule_patch.variant != variant:
            return "NOT_INSTALLED", False
        # Restoration depends only on the retained original, even after revocation.
        state.dispatch = state.original_schedule
        state.schedule_patch = None
        state.schedule_generation += 1
        return "ROLLED_BACK", True
    if state.schedule_patch is not None:
        return "ALREADY_INSTALLED", False
    if (not _supported_owner(state)
            or any(test(state.original_schedule) for test in
                   (inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction))):
        return "UNSUPPORTED_SCHEDULER", False
    try:
        grant = None if variant == "observe" else _candidate(variant)
        if action == "schedule_plan":
            return "PLANNED", True
        patch = _Patch(state, variant, grant)
    except Exception:
        return "INVALID_CANDIDATE", False
    state.schedule_patch = state.dispatch = patch
    state.schedule_generation = patch.generation
    return "COMMITTED", True

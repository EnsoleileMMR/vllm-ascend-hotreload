"""Positive evidence from managed Worker construction and graph capture.

Keep only names, never frames, arguments, results, tensors or model objects.
A root calling a symbol does not prove that its result survived. Treat it as
a possible dependency. A missing symbol never removes a static dependency.
"""

from contextlib import contextmanager
from functools import wraps
import os
import sys

from ..managed.ipc import MANAGED
from ..managed.restart import _GRAPH
from .discovery import _mapping

_STATE = "_ascend_hotreload_lifecycle"
_REQUIRED = {"init_device", "load_model", "initialize_from_config"}
_CAPTURE = _GRAPH - {"forward"}
_LIMIT = 16384


class _History:
    def __init__(self):
        self.startup = {}
        self.capture = {}
        self.completed = set()
        self.errors = set()


def _name(qualname):
    # Before 3.11, code objects only provide co_name. Keep all same-name
    # definitions in that module in scope rather than guessing the owner.
    return qualname if sys.version_info >= (3, 11) else qualname.rsplit(".", 1)[-1]


_monitor = getattr(sys, "monitoring", None)
_TOOLS = (3, 4)  # Unreserved CPython monitoring slots.
_TOOL_NAME = "ascend-hotreload-lifecycle"


@contextmanager
def _monitoring(history, enter, roots):
    """Observe interpreter-wide Python calls, including existing thread pools."""
    api = _monitor
    for slot in _TOOLS:
        if api.get_tool(slot) is not None or api.get_events(slot):
            continue
        try:
            api.use_tool_id(slot, _TOOL_NAME)
            break
        except ValueError:
            continue
    else:
        history.errors.add("monitor_busy")
        yield
        return

    def start(code, offset):
        if roots is None or roots or code.co_name in _CAPTURE:
            enter(sys._getframe(1))

    def finish(code, offset, result):
        if roots and code.co_name in _CAPTURE:
            roots.discard(id(sys._getframe(1)))

    callbacks = {api.events.PY_START: start}
    if roots is not None:
        callbacks.update({api.events.PY_RETURN: finish, api.events.PY_UNWIND: finish})
    previous = {}
    try:
        try:
            for event, callback in callbacks.items():
                previous[event] = api.register_callback(slot, event, callback)
            api.set_events(slot, sum(callbacks))
        except (ValueError, RuntimeError, PermissionError):
            history.errors.add("monitor_unavailable")
        yield
    finally:
        if api.get_tool(slot) == _TOOL_NAME:
            if api.get_events(slot) != sum(callbacks):
                history.errors.add("monitor_changed")
            # Python 3.12/3.13 free_tool_id alone leaves events and callbacks.
            api.set_events(slot, 0)
            for event, original in previous.items():
                if api.register_callback(slot, event, original) is not callbacks[event]:
                    history.errors.add("monitor_changed")
            api.free_tool_id(slot)
        else:
            history.errors.add("monitor_changed")


@contextmanager
def _profile(history, enter, roots):
    """Python 3.10/3.11 fallback. Observe only the initiating thread."""
    if sys.getprofile() is not None:
        history.errors.add("profiler_busy")
        yield
        return

    def collect(frame, event, arg):
        if event == "call":
            enter(frame)
        elif roots and event == "return":
            roots.discard(id(frame))

    try:
        sys.setprofile(collect)
    except (RuntimeError, PermissionError):
        history.errors.add("profiler_unavailable")
        yield
        return
    try:
        yield
    finally:
        if sys.getprofile() is collect:
            sys.setprofile(None)
        else:
            history.errors.add("profiler_changed")


@contextmanager
def observe(worker, stage):
    """Observe startup, or the capture subtree of compile_or_warm_up_model."""
    if worker is None or not os.getenv(MANAGED):
        yield
        return
    history = _mapping(worker).setdefault(_STATE, _History())
    if type(history) is not _History:
        yield
        return

    # Ignore ordinary dummy inference before/after capture. Include inputs
    # prepared outside the recording stream. Recapture already wraps capture().
    roots = set() if stage == "compile_or_warm_up_model" else None
    entries = history.capture if roots is not None or stage == "capture_model" else history.startup
    boundary = stage

    def enter(frame):
        nonlocal boundary
        if history.errors:
            return
        code = frame.f_code
        module = frame.f_globals.get("__name__")
        if type(module) is not str or not module.startswith(("vllm.", "vllm_ascend.")):
            return
        if roots is not None:
            if code.co_name in _CAPTURE:
                if not roots:
                    boundary = code.co_name
                roots.add(id(frame))
            elif not roots:
                return
        key = module, getattr(code, "co_qualname", code.co_name)
        if key not in entries:
            if len(entries) >= _LIMIT:
                history.errors.add("symbol_limit")
                return
            entries[key] = boundary

    hook = _monitoring if _monitor is not None else _profile
    with hook(history, enter, roots):
        yield
    history.completed.add(stage)


def _wrap(wrapper, stage):
    # load_model and compile_or_warm_up_model are delegated via __getattr__
    # in vLLM V1. Resolve the current worker only when vLLM makes the call.
    original = getattr(wrapper, stage, None)
    if original is None:
        def original(self, *args, **kwargs):
            return wrapper.__getattr__(self, stage)(*args, **kwargs)

    @wraps(original)
    def call(self, *args, **kwargs):
        if not os.getenv(MANAGED):
            return original(self, *args, **kwargs)
        with observe(self.worker, stage):
            return original(self, *args, **kwargs)

    call.__name__ = stage
    return call


def _observe_constructor(cls):
    original = cls.__init__
    if getattr(original, _STATE, False):
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        with observe(self, "worker_constructor"):
            return original(self, *args, **kwargs)

    setattr(initialize, _STATE, True)
    cls.__init__ = initialize


def install(worker_base):
    """Cover the resolved Worker and the executor's calls, not user extensions."""
    wrapper = worker_base.WorkerWrapperBase
    if not os.getenv(MANAGED) or getattr(wrapper, _STATE, False):
        return
    # A spawned Worker can load this plugin *inside* init_worker. Wrapping
    # init_worker itself would miss that first construction. Intercept only
    # worker_base's local resolver, which is called after plugin registration.
    resolve = worker_base.resolve_obj_by_qualname

    @wraps(resolve)
    def resolve_worker(*args, **kwargs):
        cls = resolve(*args, **kwargs)
        if os.getenv(MANAGED) and isinstance(cls, type) and issubclass(cls, worker_base.WorkerBase):
            _observe_constructor(cls)
        return cls

    worker_base.resolve_obj_by_qualname = resolve_worker
    for stage in sorted(_REQUIRED | {"get_kv_cache_spec", "compile_or_warm_up_model"}):
        setattr(wrapper, stage, _wrap(wrapper, stage))
    setattr(wrapper, _STATE, True)


def check(worker, identity, graphs, info, has_sites):
    """Additional vetoes only. Never turn an unproven route into L0 or L2."""
    if worker is None or not os.getenv(MANAGED):
        return []
    history = _mapping(worker).get(_STATE)
    if type(history) is not _History:
        return [{"reason": "LIFECYCLE_EVIDENCE_INCOMPLETE", "missing": ["history"]}] if has_sites else []
    missing = (_REQUIRED | {"worker_constructor"}) - history.completed
    if graphs and not history.capture:
        missing.add("capture")
    key = identity["module"], _name(identity["qualname"])
    stage = history.startup.get(key)
    captured = history.capture.get(key)
    issues = []
    if stage or captured:
        info["observed_lifecycle"] = {"startup": stage, "capture": captured}
    if stage and "startup" not in info.get("dependencies", {}):
        issues.append({"reason": "INITIALIZER_DEPENDENCY", "observed_in": stage})
    if graphs and captured and not info.get("graph_sensitive"):
        # An off-stream setup call cannot satisfy the per-descriptor recording
        # proof required for L2. Keep the existing, independently verified L2 path.
        issues.append({"reason": "CAPTURE_DEPENDENCY", "observed_in": captured})
    if has_sites and (missing or history.errors):
        issues.append({"reason": "LIFECYCLE_EVIDENCE_INCOMPLETE", "missing": sorted(missing),
                       "errors": sorted(history.errors)})
    return issues

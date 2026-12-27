"""Coexist with an operator's Worker extension without composing or replacing it.

vLLM's multiprocessing and single-process executors resolve named RPCs on
WorkerWrapperBase before delegating to the actual worker. Only the managed
config-file / preexisting-extension path needs this additional method.
"""

import os

from .ipc import MANAGED

WRAPPER_ENV = "ASCEND_HOTRELOAD_WORKER_WRAPPER"
_WRAPPER_METHOD = "ascend_hotreload.worker.v1"
_EXTENSION_METHOD = "live_reload_action"


def requested():
    return bool(os.getenv(MANAGED)) and os.getenv(WRAPPER_ENV) == "1"


def method():
    return _WRAPPER_METHOD if requested() else _EXTENSION_METHOD


def _dispatch(wrapper, action, data, ack):
    if (not requested() or not isinstance(ack, dict)
            or not isinstance(ack.get("call"), str) or not ack["call"]):
        raise ValueError("managed Worker acknowledgment required")
    from ..live.worker import worker_action
    # Bind to the real Worker. Do not resolve or modify a same-named user method.
    return worker_action(wrapper.worker, wrapper, action, data, ack)


def _wrapper():
    from vllm.v1.worker.worker_base import WorkerWrapperBase
    return WorkerWrapperBase


def install():
    if not requested():
        return
    wrapper = _wrapper()
    if hasattr(wrapper, _WRAPPER_METHOD):
        if getattr(wrapper, _WRAPPER_METHOD) is not _dispatch:
            raise RuntimeError("managed Worker RPC name already registered")
        return
    setattr(wrapper, _WRAPPER_METHOD, _dispatch)


def available(parallel):
    if not requested():
        from .profile import EXTENSION
        return parallel.worker_extension_cls == EXTENSION
    try:
        return getattr(_wrapper(), _WRAPPER_METHOD, None) is _dispatch
    except (ImportError, AttributeError):
        return False

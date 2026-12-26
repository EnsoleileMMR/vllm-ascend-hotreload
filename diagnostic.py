"""Optional stack traces for isolated integration tests, never enabled by the service."""
import faulthandler
import os
from pathlib import Path
import time

_handle=None

def trace(phase):
    global _handle
    root=os.environ.get("RSI_TRACE")
    if not root:return
    if _handle is None:
        _handle=open(Path(root)/f"trace-{os.getpid()}.txt","a",buffering=1)
        faulthandler.dump_traceback_later(25,repeat=True,file=_handle)
    print(time.monotonic(),phase,file=_handle)

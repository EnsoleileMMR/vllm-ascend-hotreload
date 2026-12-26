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
        import threading,sys,traceback
        # faulthandler caps dumps at 100 threads. Large NPU thread pools can
        # hide the dispatch thread, so sample that thread explicitly.
        origin=threading.get_ident()
        def sample():
            while True:
                time.sleep(12)
                f=sys._current_frames().get(origin)
                if f is None:return
                print("dispatch stack",time.monotonic(),file=_handle)
                traceback.print_stack(f,file=_handle)
                del f
        threading.Thread(target=sample,daemon=True).start()
    print(time.monotonic(),phase,file=_handle)

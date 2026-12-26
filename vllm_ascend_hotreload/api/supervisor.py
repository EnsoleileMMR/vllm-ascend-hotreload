"""Linux watchdog for the private RSI server. No signal to an unrelated session."""
import os
import select
import signal
import subprocess
import sys
import time


class Progress:
    def __init__(self):
        fd = os.environ.pop("RSI_PROGRESS_FD",None)
        self.fd = None if fd is None else int(fd)
        if self.fd is not None:
            os.set_inheritable(self.fd,False)
            os.set_blocking(self.fd,False)
        self.last = 0.

    def mark(self,phase):
        if self.fd is None:
            return
        if phase=="idle" and time.monotonic()-self.last<1:
            return
        os.write(self.fd,(phase+"\n").encode())
        self.last=time.monotonic()


def _signal_group(p,sig):
    # The child starts a new session; only its own process group is in scope.
    try:os.killpg(p.pid,sig)
    except ProcessLookupError:pass


def _retire(p,grace):
    _signal_group(p,signal.SIGTERM)
    end=time.monotonic()+grace
    while time.monotonic()<end:
        if p.poll() is not None:
            try:os.killpg(p.pid,0)
            except ProcessLookupError:return
        time.sleep(.1)
    _signal_group(p,signal.SIGKILL)
    p.wait(timeout=5)


def supervise(command, *, startup=600, operation=150, grace=35, restarts=1):
    if min(startup,operation,grace)<=0 or restarts not in (0,1):
        raise ValueError("invalid watchdog limits")
    stopping=False
    def shutdown(*args):
        nonlocal stopping
        stopping=True
    previous={sig:signal.signal(sig,shutdown) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        for attempt in range(restarts+1):
            if stopping:return 0
            read,write=os.pipe()
            try:
                try:
                    p=subprocess.Popen(command,start_new_session=True,pass_fds=(write,),
                        env={**os.environ,"RSI_PROGRESS_FD":str(write)})
                finally:os.close(write)
                phase="startup"
                deadline=time.monotonic()+startup
                timed_out=False
                try:
                    while not stopping and p.poll() is None:
                        if time.monotonic()>=deadline:
                            timed_out=True
                            print(f"RSI timeout phase={phase} attempt={attempt}",file=sys.stderr,flush=True)
                            break
                        if select.select([read],[],[],.2)[0]:
                            data=os.read(read,65536)
                            if data:
                                phase=data.decode("ascii").strip().splitlines()[-1]
                                deadline=time.monotonic()+operation
                            else:time.sleep(.1)
                finally:
                    _retire(p,grace)
                if stopping:return 0
                if not timed_out and p.returncode==0:return 0
                if phase=="startup" or attempt==restarts:
                    return 124 if timed_out else 1
                print("RSI restarting from durable checkpoint",file=sys.stderr,flush=True)
            finally:os.close(read)
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)


if __name__=="__main__":
    sys.exit(supervise([sys.executable,"-u","-m","vllm_ascend_hotreload.api.server",*sys.argv[1:]]))

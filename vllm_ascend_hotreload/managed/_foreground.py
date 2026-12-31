"""One POSIX foreground evaluation. Pipe EOF means the invoking CLI is gone."""
import json
import os
import select
import signal
import subprocess
import sys
import time


def run(command, timeout):
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=sys.stderr,
                                start_new_session=True)
    except OSError:
        return {"error": "spawn_failed"}
    deadline = time.monotonic() + timeout
    try:
        # Keep the leader waitable until its group has been cleaned up. This
        # prevents PID reuse between observing exit and signalling descendants.
        while not os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            left = deadline - time.monotonic()
            if left <= 0:
                return {"error": "timeout"}
            if select.select([0], [], [], min(left, 0.1))[0]:
                return {"error": "disconnected"}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return {"exit_code": proc.returncode}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[2:], float(sys.argv[1]))))

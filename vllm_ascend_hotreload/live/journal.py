"""Append-only local evidence. Never reissue a decision to a new process."""

import json
import os
from pathlib import Path
import stat
import time


class Journal:
    def __init__(self, directory, instance):
        self.instance = instance
        self.seq = 0
        self.path = None
        if not directory:
            return
        parent = Path(directory)
        st = parent.lstat()
        if (not parent.is_absolute() or not stat.S_ISDIR(st.st_mode)
                or st.st_uid != os.geteuid() or st.st_mode & 0o077):
            raise ValueError("journal needs an existing private directory")
        self.path = parent / (instance + ".jsonl")
        with self.path.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            self.inode = os.fstat(f.fileno()).st_ino
            os.fsync(f.fileno())
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def record(self, phase, request, **fields):
        if self.path is None:
            return
        item = dict(instance=self.instance, seq=self.seq, timestamp_ns=time.time_ns(),
                    request_id=request, phase=phase, **fields)
        line = (json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n").encode()
        with os.fdopen(os.open(self.path, os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK),
                       "ab", buffering=0) as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_ino != self.inode or st.st_nlink != 1:
                raise RuntimeError("journal replaced")
            if f.write(line) != len(line):
                raise OSError("incomplete journal write")
            os.fsync(f.fileno())
        self.seq += 1

"""Private service and checkpoint directory validation under the same Unix UID."""
import os
from pathlib import Path
import stat


def private(path: Path, *, create=False) -> Path:
    if not path.is_absolute():
        raise ValueError("management path must be absolute")
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise ValueError("private per-user management directory required")
    return path

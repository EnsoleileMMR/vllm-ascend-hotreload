"""Session-local durable operations and an explicitly offline receipt reader."""
import os
from pathlib import Path
import re
import stat
import uuid

from .ipc import MAX_OUT, decode, directory, encode, private
from .planner import digest


def valid_id(rid):
    return isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,72}", rid) is not None


class Records:
    """Fsync intent before contacting a frontend. Never repeat an uncertain operation."""

    def __init__(self, root, *, create=True):
        self.root = private(Path(root) / "transactions", create=create)

    def _path(self, rid):
        return self.root / (digest(rid) + ".json")

    def get(self, rid):
        try:
            fd = os.open(self._path(rid), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_size > MAX_OUT:
                raise ValueError("invalid receipt file")
            raw = stream.read(MAX_OUT + 1)
        if len(raw) > MAX_OUT:
            raise ValueError("oversized receipt")
        entry = decode(raw)
        if (type(entry) is not dict or type(entry.get("result")) is not dict
                or not isinstance(entry.get("fingerprint"), str)
                or not isinstance(entry["result"].get("code"), str)
                or entry["result"].get("request_id") != rid):
            raise ValueError("invalid transaction record")
        return entry

    def save(self, rid, fingerprint, result):
        dest = self._path(rid)
        tmp = self.root / (uuid.uuid4().hex + ".tmp")
        with tmp.open("xb") as output:
            output.write(encode({"fingerprint": fingerprint, "result": result}))
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, dest)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def archived(target, session, rid):
    """Never contact a live service, create paths, advance versions or replay a write."""
    if not isinstance(session, str) or not re.fullmatch(r"s-[a-z0-9_]{1,64}", session):
        raise ValueError("provide the original --session returned by status")
    if not valid_id(rid):
        raise ValueError("invalid request ID")
    try:
        folder = private(directory(target) / session)
        records = Records(folder, create=False)
        entry = records.get(rid)
    except FileNotFoundError:
        entry = None
    result = {"archived": True, "session": session, "request_id": rid}
    if entry is None:
        return {**result, "code": "UNKNOWN_REQUEST"}
    receipt = entry["result"]
    if receipt["code"] in ("IN_PROGRESS", "RECOVERY_REQUIRED"):
        # The outer evaluator can die after either inner write was durably
        # confirmed. Report those facts, never infer a live version or replay.
        info = receipt.get("evaluation")
        if type(info) is dict:
            related = {}
            for name, key in (("publication", info.get("publication")),
                              ("rollback", info.get("planned_rollback") or info.get("rollback"))):
                if valid_id(key):
                    row = records.get(key)
                    data = row["result"] if row else {"code": "UNKNOWN_REQUEST", "request_id": key}
                    related[name] = {k: data[k] for k in ("request_id", "code", "base_revision",
                                                          "revision", "restored_revision") if k in data}
            result.update(related_receipts=related, live_revision_verified=False)
        return {**result, "code": "RECOVERY_REQUIRED", "last_confirmed": receipt["code"], "receipt": receipt}
    return {**result, "code": "ARCHIVED_RECEIPT", "receipt": receipt}

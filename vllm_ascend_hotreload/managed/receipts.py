"""Session-local durable operations and an explicitly offline receipt reader."""
from collections.abc import MutableMapping
import os
from pathlib import Path
import re
import stat
import uuid
import zlib

from .ipc import MAX_OUT, decode, directory, encode, private
from .planner import digest


def valid_id(rid):
    return isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,72}", rid) is not None


class ReplyWindow(MutableMapping):
    """Bound the in-process replay index without retaining old Python object graphs.

    The active publication and in-flight reply stay as the original objects.
    Once a LIGHT response is no longer active, keep its exact private IPC
    representation. The session's durable idempotency records are independent.
    """

    def __init__(self):
        self._items = {}
        self._recent = set()

    def __getitem__(self, rid):
        fingerprint, status, reply = self._items[rid]
        if isinstance(reply, bytes):
            reply = decode(zlib.decompress(reply))
        return fingerprint, status, reply

    def __setitem__(self, rid, value):
        self._items[rid] = value
        self._recent.add(rid)

    def __delitem__(self, rid):
        del self._items[rid]
        self._recent.discard(rid)

    def __iter__(self):
        return iter(self._items)

    def __reversed__(self):
        return reversed(self._items)

    def __contains__(self, rid):
        return rid in self._items

    def __len__(self):
        return len(self._items)

    def archive(self, newest, protected):
        # At most the previous reply and a just-displaced owner in the
        # ordinary case. Never traverse the contents of the durable log.
        for rid in self._recent - protected - {newest}:
            fingerprint, status, reply = self._items[rid]
            self._recent.discard(rid)
            if not isinstance(reply.get("verification"), dict) or reply["verification"].get("mode") != "LIGHT":
                continue
            try:
                raw = encode(reply)
                if 4096 <= len(raw) <= MAX_OUT:
                    self._items[rid] = fingerprint, status, zlib.compress(raw, 1)
            except (ValueError, TypeError, OverflowError, RecursionError, zlib.error):
                # Compaction must not replace the outcome of a completed write.
                continue

    def inventory(self):
        sizes = [len(v) for _, _, v in self._items.values() if isinstance(v, bytes)]
        return {"entries": len(self), "packed": len(sizes), "packed_bytes": sum(sizes)}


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

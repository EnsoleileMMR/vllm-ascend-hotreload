"""One writer, one live engine, one durable head. No pickle or runtime object snapshots."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

from pydantic import TypeAdapter

from .protocol import Apply, Receipt, Rollback

VALIDATE = TypeAdapter(Apply)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checksum(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@contextmanager
def exclusive(root: Path):
    """Linux only. The CLI locks before constructing the LLM."""
    import fcntl
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "admin.sock"
        if os.path.lexists(path):
            meta = path.lstat()
            if not stat.S_ISSOCK(meta.st_mode) or meta.st_uid != os.getuid():
                raise PermissionError("unexpected socket path")
            path.unlink()
        yield
    finally:
        os.close(fd)


class Journal:
    """A checkpoint references only non-undone commits, bounded by the stack depth."""
    def __init__(self, path, profile, instance):
        self.instance = instance
        self.db = db = sqlite3.connect(path, timeout=2)
        try:
            db.execute("PRAGMA synchronous=FULL")
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise RuntimeError("invalid journal")
            db.execute("""CREATE TABLE IF NOT EXISTS events(
                instance TEXT, id TEXT, payload TEXT NOT NULL, result TEXT, started REAL,
                PRIMARY KEY(instance,id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS checkpoint(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), state TEXT NOT NULL,
                digest TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS approvals(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                revision INTEGER NOT NULL, digest TEXT NOT NULL)""")
            self.profile = profile
            self.refs = []
            self.epoch = 0
            self.active = []
            self.expected = None
            self._load()
            self.interrupted = 0
        except BaseException:
            db.close()
            raise

    def _load(self):
        row = self.db.execute("SELECT state,digest FROM checkpoint WHERE singleton=1").fetchone()
        count = self.db.execute(
            "SELECT count(*) FROM events WHERE json_extract(result,'$.code')='COMMITTED'"
        ).fetchone()[0]
        if row is None:
            if self.db.execute("SELECT 1 FROM events LIMIT 1").fetchone():
                raise RuntimeError("missing checkpoint or pre-recovery audit format")
            with self.db:
                self._save(0, [], None)
            return
        if checksum(row[0]) != row[1]:
            raise RuntimeError("damaged checkpoint")
        doc = json.loads(row[0])
        if doc["format"] != 1 or doc["profile"] != self.profile:
            raise RuntimeError("engine profile changed")
        self.epoch, self.refs, self.expected = doc["epoch"], doc["refs"], doc["state"]
        if (type(self.epoch) is not int or self.epoch != count or len(self.refs) > min(count,32)
                or (count - len(self.refs)) % 2 or (count > 0 and self.expected is None)):
            raise RuntimeError("checkpoint history mismatch")
        last = 0
        for instance, rid, digest in self.refs:
            row = self.get(rid, instance)
            if not row or not row[1] or checksum(row[0]) != digest:
                raise RuntimeError("missing committed change")
            d = VALIDATE.validate_json(row[0])
            r = Receipt.model_validate_json(row[1])
            if not (r.code == "COMMITTED" and r.instance == d.instance == instance
                    and r.request_id == d.request_id == rid and last < r.epoch <= count
                    and d.expected_epoch == r.epoch - 1):
                raise RuntimeError("invalid receipt chain")
            self.active.append(d)
            last = r.epoch

    def _save(self, epoch, refs, state):
        data = canonical(dict(format=1, profile=self.profile, epoch=epoch, refs=refs, state=state))
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?)", (data, checksum(data)))

    def accept_release(self, release):
        row = self.db.execute("SELECT revision,digest FROM approvals WHERE singleton=1").fetchone()
        if row and (not release or release.revision<row[0] or
                    (release.revision==row[0] and release.digest!=row[1])):
            raise ValueError("downgrade or conflicting approval")
        if release:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO approvals VALUES(1,?,?)",
                                (release.revision,release.digest))

    def recovered(self):
        # Only after the restored engine has passed all validation.
        with self.db:
            self.interrupted = self.db.execute("""UPDATE events SET result=json_object(
                'code','INTERRUPTED','instance',instance,'request_id',id,'recovered_epoch',?)
                WHERE result IS NULL AND instance<>?""", (self.epoch, self.instance)).rowcount

    def get(self, rid, instance=None):
        return self.db.execute("SELECT payload,result FROM events WHERE instance=? AND id=?",
                               (self.instance if instance is None else instance, rid)).fetchone()

    def begin(self, d):
        with self.db:
            self.db.execute("INSERT INTO events VALUES(?,?,?,NULL,?)",
                            (self.instance,d.request_id,canonical(d.model_dump()),time.time()))

    def finish(self, d, result, state):
        updated = list(self.refs)
        with self.db:
            cur = self.db.execute("""UPDATE events SET result=? WHERE instance=? AND id=?
                                AND payload=? AND result IS NULL""",
                                  (result.model_dump_json(),self.instance,d.request_id,canonical(d.model_dump())))
            if cur.rowcount != 1:
                raise RuntimeError("missing update intent")
            if result.code != "COMMITTED":
                return
            if d.expected_epoch != self.epoch or result.epoch != self.epoch + 1:
                raise RuntimeError("journal generation mismatch")
            if isinstance(d, Rollback):
                if updated.pop()[1] != d.target_request_id:
                    raise RuntimeError("wrong undo target")
            else:
                updated.append([self.instance,d.request_id,checksum(canonical(d.model_dump()))])
            self._save(result.epoch, updated, state)
        self.refs, self.epoch = updated, result.epoch

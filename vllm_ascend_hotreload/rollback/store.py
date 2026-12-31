"""Private, content-addressed and authenticated checkpoint storage (controller only)."""
from contextlib import contextmanager
from hashlib import sha256
import hmac
import os
from pathlib import Path
import sqlite3
import stat

from ..contracts.directory import private
from ..contracts.wire import encode, decode
from ..contracts.messages import Invalid, require

ENV = "ASCEND_HOTRELOAD_CHECKPOINT_STORE"
SCHEMA = "hr.checkpoint/1"
LIMIT = 384 * 1024**2
MAX_DOCUMENT = 8 * 1024**2


def checksum(raw):
    return sha256(raw).hexdigest()


def root(folder=None):
    path = Path(os.environ[ENV]) if ENV in os.environ else folder.parent / "checkpoints"
    require(path.is_absolute() and path.resolve() == path, "invalid checkpoint path", "UNTRUSTED_SOURCE")
    try:
        return private(path, create=True)
    except (ValueError, OSError) as exc:
        raise Invalid("checkpoint directory must be private", "UNTRUSTED_SOURCE") from exc


def _file(path, flags):
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as exc:
        raise Invalid("untrusted checkpoint file", "UNTRUSTED_SOURCE") from exc
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid() or s.st_nlink != 1 or s.st_mode & 0o077:
        os.close(fd)
        raise Invalid("not a private regular file", "UNTRUSTED_SOURCE")
    return fd


class Store:
    def __init__(self, folder=None):
        self.path = root(folder)
        self.db = self.path / "objects.sqlite"
        with self.pin(write=True):
            key = self.path / "authority"
            if not key.exists() and not self.db.exists():
                with os.fdopen(_file(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb") as f:
                    f.write(os.urandom(32))
                    f.flush()
                    os.fsync(f.fileno())
            with os.fdopen(_file(key, os.O_RDONLY), "rb") as f:
                self.secret = f.read(33)
            require(len(self.secret) == 32, "invalid trust root", "UNTRUSTED_SOURCE")
            os.close(_file(self.db, os.O_RDWR | os.O_CREAT))
            with self.connect() as db:
                db.executescript("""
                    PRAGMA auto_vacuum=INCREMENTAL;
                    CREATE TABLE IF NOT EXISTS objects (oid TEXT PRIMARY KEY, data BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS copies (id TEXT PRIMARY KEY, doc BLOB NOT NULL, mac TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS refs (name TEXT PRIMARY KEY, id TEXT REFERENCES copies, mac TEXT);
                    CREATE TABLE IF NOT EXISTS links (id TEXT REFERENCES copies ON DELETE CASCADE,
                        oid TEXT REFERENCES objects, PRIMARY KEY(id,oid));
                    CREATE INDEX IF NOT EXISTS links_by_object ON links(oid);
                """)
            fd = os.open(self.path, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    @contextmanager
    def pin(self, *, write=False):
        import fcntl
        fd = _file(self.path / "lease", os.O_RDWR | os.O_CREAT)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_NB | (fcntl.LOCK_EX if write else fcntl.LOCK_SH))
            except BlockingIOError as exc:
                raise Invalid("checkpoint is in use", "CHECKPOINT_BUSY") from exc
            yield
        finally:
            os.close(fd)

    @contextmanager
    def connect(self, *, write=False):
        try:
            os.close(_file(self.db, os.O_RDWR))
            db = sqlite3.connect(self.db, timeout=0.2, isolation_level=None)
            try:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA foreign_keys=ON")
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
                if write:
                    db.commit()
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise Invalid("checkpoint metadata or storage error", "CHECKPOINT_CORRUPT") from exc

    def sign(self, tag, raw):
        return hmac.digest(self.secret, tag + raw, "sha256").hex()

    def ref(self, db, name):
        row = db.execute("SELECT id,mac FROM refs WHERE name=?", (name,)).fetchone()
        if row is None:
            return None
        require(isinstance(row[0], str) and isinstance(row[1], str) and row[1].isascii()
                and hmac.compare_digest(self.sign(b"name", encode([name, row[0]])), row[1]),
                "untrusted name binding", "UNTRUSTED_SOURCE")
        return row[0]

    def select(self, db, data):
        key = self.ref(db, data["name"]) if "name" in data else data["checkpoint_id"]
        require(key and db.execute("SELECT 1 FROM copies WHERE id=?", (key,)).fetchone(),
                "unknown checkpoint", "CHECKPOINT_NOT_FOUND")
        require(data.get("if_current", key) == key, "name has changed", "CHECKPOINT_CONFLICT")
        return key

    def names(self, db, key):
        names = [r[0] for r in db.execute("SELECT name FROM refs WHERE id=? ORDER BY name", (key,))]
        require(all(self.ref(db, name) == key for name in names), "invalid references", "UNTRUSTED_SOURCE")
        return names

    def doc(self, db, key):
        row = db.execute("SELECT doc,mac FROM copies WHERE id=?", (key,)).fetchone()
        require(row, "unknown checkpoint", "CHECKPOINT_NOT_FOUND")
        raw, signature = row
        require(isinstance(raw, bytes) and len(raw) <= MAX_DOCUMENT and checksum(raw) == key,
                "document digest mismatch", "CHECKPOINT_CORRUPT")
        require(isinstance(signature, str) and signature.isascii()
                and hmac.compare_digest(signature, self.sign(b"manifest", raw)),
                "untrusted checkpoint", "UNTRUSTED_SOURCE")
        info = decode(raw)
        require(info.get("schema") == SCHEMA, "incompatible checkpoint", "UNTRUSTED_SOURCE")
        inventory = set(info["base"].values()) | set(info["effective"].values())
        linked = {oid for oid, in db.execute("SELECT oid FROM links WHERE id=?", (key,))}
        require(linked == inventory, "source reference index mismatch", "CHECKPOINT_CORRUPT")
        return info

    @staticmethod
    def blob(db, oid):
        row = db.execute("SELECT data FROM objects WHERE oid=?", (oid,)).fetchone()
        require(row and isinstance(row[0], bytes) and checksum(row[0]) == oid,
                "missing or modified source", "CHECKPOINT_CORRUPT")
        return row[0]

    @staticmethod
    def measure(db):
        n, size = db.execute("SELECT count(*),coalesce(sum(length(data)),0) FROM objects").fetchone()
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        free = db.execute("PRAGMA freelist_count").fetchone()[0]
        block = db.execute("PRAGMA page_size").fetchone()[0]
        return dict(objects=n, unique_source_bytes=size, database_bytes=pages*block, reusable_bytes=free*block)

    def summary(self, db, key, doc):
        return dict(checkpoint_id=key, names=self.names(db, key), **{k: doc[k] for k in
            ("schema", "content_id", "created_ns", "origin", "reference_id", "files", "logical_bytes")})

    def listing(self):
        with self.pin(), self.connect() as db:
            rows = [self.summary(db, k, self.doc(db, k)) for k, in db.execute("SELECT id FROM copies ORDER BY id")]
            return dict(code="CHECKPOINT_LIST", checkpoints=rows, storage=self.measure(db))

    def write(self, data, doc, chunks):
        name = data["name"]
        with self.pin(write=True), self.connect(write=True) as db:
            old = self.ref(db, name)
            require(data.get("if_current") == old, "name changed or exists", "CHECKPOINT_CONFLICT")
            if old:
                self.doc(db, old)
            require(db.execute("SELECT count(*) FROM copies").fetchone()[0] < 512,
                    "release unused checkpoints", "QUOTA_EXCEEDED")
            logical = 0
            ids = set()
            for oid, block in chunks:
                require(checksum(block) == oid, "source digest mismatch", "CHECKPOINT_CORRUPT")
                if oid in ids:
                    continue
                ids.add(oid)
                logical += len(block)
                require(logical <= LIMIT, "source budget exceeded", "QUOTA_EXCEEDED")
                inserted = db.execute("INSERT OR IGNORE INTO objects VALUES (?,?)", (oid, block))
                if not inserted.rowcount:
                    self.blob(db, oid)
            require(set(doc["base"].values()) | set(doc["effective"].values()) == ids,
                    "source inventory is incomplete", "CHECKPOINT_CORRUPT")
            doc.update(schema=SCHEMA, logical_bytes=logical, files=len(doc["effective"]))
            raw = encode(doc)
            require(len(raw) <= MAX_DOCUMENT, "manifest too large", "QUOTA_EXCEEDED")
            key = checksum(raw)
            db.execute("INSERT INTO copies VALUES (?,?,?)", (key, raw, self.sign(b"manifest", raw)))
            db.executemany("INSERT INTO links VALUES (?,?)", ((key, oid) for oid in ids))
            db.execute("INSERT OR REPLACE INTO refs VALUES (?,?,?)",
                       (name, key, self.sign(b"name", encode([name, key]))))
            if old and not data.get("keep_old") and not self.names(db, old):
                self._drop(db, old)
            size = self.measure(db)
            require(size["database_bytes"]-size["reusable_bytes"] <= 2*1024**3, "library full", "QUOTA_EXCEEDED")
            return dict(code="CHECKPOINT_UPDATED" if old else "CHECKPOINT_CREATED", previous=old,
                        storage=size, **self.summary(db, key, doc))

    def _check_others(self, db, key):
        # The index is not signed. A missing edge on a *different* manifest
        # can turn a shared object into an apparently unreferenced one.
        for other, in db.execute("SELECT id FROM copies WHERE id<>?", (key,)):
            self.doc(db, other)

    def _drop(self, db, key):
        require(not self.names(db, key), "name still references this ID", "CHECKPOINT_IN_USE")
        self._check_others(db, key)
        members = db.execute("SELECT oid FROM links WHERE id=?", (key,)).fetchall()
        db.execute("DELETE FROM copies WHERE id=?", (key,))
        db.executemany("DELETE FROM objects WHERE oid=? AND NOT EXISTS "
                       "(SELECT 1 FROM links WHERE links.oid=objects.oid)", members)

    def release(self, data):
        with self.pin(write=True), self.connect(write=True) as db:
            key = self.select(db, data)
            self.doc(db, key)
            names = self.names(db, key)
            require("name" in data or not names, "release the owning name using if_current", "CHECKPOINT_IN_USE")
            retained = [n for n in names if n != data.get("name")]
            before = self.measure(db)
            if data.get("dry_run"):
                if not retained:
                    self._check_others(db, key)
                return dict(code="PREFLIGHT", checkpoint_id=key, retained_by=retained, storage=before)
            if "name" in data:
                db.execute("DELETE FROM refs WHERE name=? AND id=?", (data["name"], key))
            if not retained:
                self._drop(db, key)
            after = self.measure(db)
            return dict(code="CHECKPOINT_RELEASED", checkpoint_id=key, retained_by=retained, storage=after,
                        reclaimed_source_bytes=before["unique_source_bytes"]-after["unique_source_bytes"],
                        physical_shrink_bytes=max(0, before["database_bytes"]-after["database_bytes"]))

"""Stable, unframed version fingerprints and immutable checksummed records."""
from dataclasses import dataclass
import hashlib
import json


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


class Missing(ValueError):
    """A trustworthy decision cannot be derived from this archive."""


def require(value, reason):
    if not value:
        raise Missing(reason)


@dataclass(frozen=True)
class Record:
    data: bytes
    checksum: str

    @classmethod
    def seal(cls, value):
        data = encode(value)
        return cls(data, hashlib.sha256(data).hexdigest())

    def read(self):
        require(hashlib.sha256(self.data).hexdigest() == self.checksum, "verification record checksum mismatch")
        return json.loads(self.data)


def content(c):
    return c.active_digest if c.active_digest != "base" else c.engine_code.active_digest


def rollback_target(c):
    if not c or not c.history or getattr(c, "rollback_consumed", False):
        return None
    return c.history[-1][0]


def version(c):
    return dict(instance=c.instance, revision=c.epoch, worker=c.active_digest, engine=c.engine_code.active_digest,
                lineage=list(c.code_stack), engine_lineage=list(c.engine_code.code_stack),
                publications=digest(c.history), rollback_target=rollback_target(c))

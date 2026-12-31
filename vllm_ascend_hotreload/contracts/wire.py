"""Canonical management frames. The terminating newline is part of IDs."""
import hashlib
import json
import math
import re

MAX_IN = 24 * 1024
MAX_OUT = 8 * 1024 * 1024


def encode(obj) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"


def decode(raw):
    """Fail before dispatch if a JSON document has ambiguous or non-finite fields."""
    def mapping(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate JSON key")
        return value

    def number(s):
        value = float(s)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON value")
        return value

    return json.loads(raw, object_pairs_hook=mapping, parse_constant=number, parse_float=number)


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def valid_id(rid):
    return isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,72}", rid) is not None

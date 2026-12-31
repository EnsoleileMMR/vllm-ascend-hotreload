"""Small management-plane references. Never store a tensor or trust a candidate as its own oracle."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
import os
import time

from .model import digest, VERSION
from .workloads import model_key


def stamp(c, groups, settings, *, public=None):
    """Physical eligibility key. Never transfer a ticket across a changed epoch."""
    owners = []
    for role, rows in groups.items():
        for r in rows:
            g = r.get("graph", {})
            owners.append([role, r["rank"], r["pid"], r["epoch"], r["lineage"],
                           (r["active"] or {}).get("digest"), r.get("resources"),
                           [g.get(k) for k in ("kind", "descriptors", "shapes", "owners", "entries", "rebuilds")]])
    checkpoint = getattr(c, "_trial_buffers", None)
    if checkpoint is not None:
        # Requests can change scratch buffers without publishing a revision.
        # Include only the initial field evidence, not the per-trial nonce.
        owners.append(["trial_buffers", checkpoint["events"][0]["fields"]])
    return digest([VERSION, model_key(c), c.instance, c.epoch if public is None else public, owners,
                   [settings.get(k) for k in ("epoch", "max_num_active_reqs", "max_num_scheduled_tokens",
                                              "long_prefill_token_threshold")]])


@dataclass(frozen=True)
class Point:
    spec: str
    parent: str
    candidate: str
    model: str
    waves: tuple
    tokens: tuple
    tx: str
    recovery_id: str

    def record(self):
        payload = asdict(self)
        return {"id": digest(payload), **payload}


class References:
    """The bounded LRU may expire. A published layer's recovery point cannot."""

    def __init__(self, capacity=128, ttl=600, uses=32, clock=time.monotonic):
        if type(capacity) is not int or not 0 <= capacity <= 128 or not 0 < ttl <= 600 or not 0 < uses <= 32:
            raise ValueError("invalid LIGHT cache bounds")
        self.capacity, self.ttl, self.max_uses = capacity, ttl, uses
        self.clock = clock
        self.cache = OrderedDict()
        self.pins = {}
        self.expected = OrderedDict()

    def lookup(self, name, stamp_id):
        if not self.capacity:
            return None, "disabled"
        if name not in self.cache:
            return None, "cold"
        ticket, born, uses, tokens = self.cache[name]
        if ticket != stamp_id:
            return None, "state_changed"
        if self.clock() - born >= self.ttl or uses >= self.max_uses:
            return None, "refresh"
        self.cache.move_to_end(name)
        self.cache[name] = ticket, born, uses + 1, tokens
        return tokens, "hit"

    def remember(self, name, tokens):
        if name in self.expected and self.expected[name] != tokens:
            raise ValueError("parent token drift")
        self.expected[name] = tokens
        self.expected.move_to_end(name)
        if len(self.expected) > 128:
            self.expected.popitem(last=False)

    def verified(self, name, stamp_id, tokens):
        self.remember(name, tokens)
        if self.capacity:
            self.cache[name] = stamp_id, self.clock(), 0, tokens
            self.cache.move_to_end(name)
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)

    def pin(self, point):
        if point.spec in self.pins:
            raise ValueError("a parent reference is already pinned")
        self.pins[point.spec] = point
        self.cache.clear()

    def parent(self, spec, active, parent, model):
        point = self.pins.get(digest(spec))
        if point is None or (point.candidate, point.parent, point.model) != (active, parent, model):
            raise ValueError("missing or displaced parent recovery point")
        return point


def book(c):
    if not hasattr(c, "light_references"):
        c.light_references = References(int(os.getenv("ASCEND_HOTRELOAD_LIGHT_CACHE", "128")))
    return c.light_references

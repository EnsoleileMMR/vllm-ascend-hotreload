"""V3 immutable observations, bounded retention and eviction provenance."""
from collections import OrderedDict
from uuid import uuid4

from ...contracts.identity import Record
from ..reports import ReportStore


class Store(ReportStore):
    def __init__(self):
        super().__init__()
        self.compared = None
        self.evictions = OrderedDict()

    def evicted(self, key, reason):
        self.evictions[key] = reason
        while len(self.evictions) > 2 * self.report_limit:
            self.evictions.popitem(last=False)

    def retention(self, key=None):
        keys = list(self.reports)
        return dict(policy="FIFO", reports=len(keys), bytes=sum(len(r.data) for r in self.reports.values()),
                    max_reports=self.report_limit, max_bytes=self.byte_limit,
                    newer_reports=len(keys)-keys.index(key)-1 if key in self.reports else None,
                    evicted_by=self.evictions.get(key))

    def put(self, item, *, key=None):
        key = key or uuid4().hex
        self.samples[key] = Record.seal(dict(item, id=key))
        while len(self.samples) > 32 or sum(len(v.data) for v in self.samples.values()) > 8*1024**2:
            self.samples.popitem(last=False)
        return key

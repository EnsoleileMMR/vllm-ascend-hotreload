"""Sealed report and sample storage. No service, request routing or undo credentials."""
from collections import OrderedDict
from time import monotonic, time_ns
from uuid import uuid4

from ..contracts.identity import Record
from ..contracts.messages import Invalid, require


class ReportStore:
    """Small immutable reports only. Neither LRU owns the actual parent credential."""
    report_limit = 64
    byte_limit = 8 * 1024**2

    def __init__(self):
        self.samples = OrderedDict()
        self.reports = OrderedDict()
        self.latest = None
        self.published_sample = None

    def save_report(self, recent, report):
        key = report.setdefault("evidence_id", uuid4().hex)
        report["time_ns"] = time_ns()
        rec = Record.seal(report)
        self.reports[key] = rec
        size = sum(len(r.data) for r in self.reports.values())
        while len(self.reports) > self.report_limit or (len(self.reports) > 1 and size > self.byte_limit):
            count = len(self.reports)
            old, removed = self.reports.popitem(last=False)
            self.evicted(old, "REPORT_LIMIT" if count > self.report_limit else "BYTE_LIMIT")
            size -= len(removed.data)
        self.latest = (recent, rec)
        return rec.read()

    def evicted(self, key, reason):
        """V3 can retain a bounded reason without extending the report lifetime."""

    def reference(self, key):
        rec = self.samples.get(key)
        if rec is None:
            raise Invalid("unknown baseline", "NO_BASELINE")
        value = rec.read()
        require(value["id"] == key and value["expires"] >= monotonic(),
                "expired baseline", "STALE_EVIDENCE")
        return value

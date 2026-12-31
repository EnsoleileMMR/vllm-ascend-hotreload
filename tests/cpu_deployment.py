"""Build the real transaction controller for CPU simulations without Unix IPC.

The Linux tests still use the on-disk receipt store. Windows lacks the
per-user Unix credentials and directory fsync it requires. Model only that
storage boundary for the in-process simulations, keeping wire serialization.
"""
import os
from unittest.mock import patch

from vllm_ascend_hotreload.live import approved
from vllm_ascend_hotreload.managed import controller, ipc


class _MemoryRecords:
    def __init__(self, path):
        self.items = {}

    def save(self, rid, fingerprint, result):
        data = ipc.encode({"fingerprint": fingerprint, "result": result})
        if len(data) > ipc.MAX_OUT:
            raise ValueError("oversized receipt")
        self.items[rid] = data

    def get(self, rid):
        return ipc.decode(self.items[rid]) if rid in self.items else None


def deployment(session, workspace, **options):
    if os.name != "nt":
        return controller.Controller(session, workspace, **options)
    with patch.object(controller, "private", approved._private), patch.object(controller, "Records", _MemoryRecords):
        return controller.Controller(session, workspace, **options)

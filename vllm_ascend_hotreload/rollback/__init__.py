"""Single-parent recovery. The facade adapts the old V2 management API.

The V3 point, checks, evidence and history modules have no dependency on V2
or its observation stack. Load V2 I/O only when the caller requests it.
"""
from . import legacy
from .legacy import integrity as integrity

__all__ = ["status", "preflight", "integrity", "execute"]


def status(c, info=False):
    from ..live.definition_history import snapshot
    return legacy.status(c, snapshot(c), info)


async def preflight(c):
    from ..live import rollback_io as io
    return await legacy.preflight(c, status(c, True), io.inventory, (io.tx.Refused, io.tx.Uncertain))


async def execute(controller, path, transfer, state, data, precheck):
    from ..managed.tools import release, _isolate
    return await legacy.execute(controller, path, transfer, state, data, precheck, release=release, isolate=_isolate)

"""Only automatic expiry lacks a caller to save the final recovery receipt."""
import asyncio
import logging
from pathlib import Path
from time import time_ns

from ..contracts.directory import private
from ..contracts.wire import digest
from ..managed.receipts import Records


def _save(path, reply):
    store = Records(private(path.parent / "expired", create=True))
    store.save(reply["tx_id"], digest(reply), reply)


async def record(slot, reply):
    try:
        path = getattr(slot.c.journal, "path", None)
        if isinstance(path, Path):
            terminal = dict(reply, time_ns=time_ns(), instance=slot.c.instance, request_id=slot.tx_id,
                            action="expiry", tx_id=slot.tx_id, plan_id=slot.plan_id,
                            participant_count=len(slot.initial), revision=slot.start_revision)
            await asyncio.to_thread(_save, path, terminal)
    except Exception:
        logging.getLogger(__name__).exception("Expiry log unavailable for %s", slot.tx_id)

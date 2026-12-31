"""Runtime reads for the legacy LIGHT recovery path only."""
from ..contracts.identity import digest
from ..contracts.messages import require
from ..verifier import archive, tools
from . import definition_history, transaction as tx


async def inventory(c):
    definition_history.protect(c)
    doc = c.light_archive.read(c)
    require(doc is not None, "missing published evidence", "EVIDENCE_MISSING")
    groups = await tools.inventory(c)
    tx._healthy(c, groups["worker"])
    credential = tx.trial_state.resident(c)
    return groups["worker"], credential, digest(archive.physical(groups)) == digest(doc["facts"])

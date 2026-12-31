"""Own the admission fence, versions and receipts in the single API process."""
import asyncio
from collections import OrderedDict
import os
from types import SimpleNamespace
import uuid

from .reference import approval_store, profile, references
from .journal import Journal


class Controller:
    def __init__(self, client, gate, *, group=None):
        self.client, self.gate = client, gate
        self.group = group
        self.instance = uuid.uuid4().hex
        self.epoch = self.code_epoch = 0
        self.active_digest = "base"
        self.code_stack = []
        self.engine_code = SimpleNamespace(code_epoch=0, active_digest="base", code_stack=[])
        self.managed = bool(os.getenv("ASCEND_HOTRELOAD_SESSION"))
        self.golden = None
        self.baseline = self.startup_settings = self.limit_reference = None
        self.tp = client.vllm_config.parallel_config.tensor_parallel_size
        self.lock = asyncio.Lock()
        self.history = []
        from .definition_history import configured
        self.history_policy = configured() if self.managed else "multi"
        self.snapshot_parent = self.committed_tx = None
        self.rollback_consumed = False
        self.pending_publication = None
        self.light_points = {}
        if self.managed and self.history_policy == "single" and group is None:
            from ..verifier.archive import Registry
            self.light_archive = Registry()
        self.full_points = {}
        self.host = None
        self.schedule_generation = 0
        self.schedule_binding = None
        self.scheduler_state = self.quota = self.quota_reference = None
        self.profile = profile()
        self.limit_pins = references()
        self.limit_store = approval_store() if self.managed else None
        self.audit = os.getenv("RSI_LIVE_AUDIT_WEIGHTS") == "1"
        self.journal = Journal(os.getenv("RSI_LIVE_JOURNAL_DIR"), self.instance)
        from ..managed.receipts import ReplyWindow
        self.receipts = ReplyWindow() if self.history_policy == "single" else OrderedDict()
        self.quarantined = None
        self.testing = os.getenv("RSI_LIVE_TESTING") == "1"

    async def handle(self, action, body):
        from .transaction import handle
        return await handle(self, action, body)

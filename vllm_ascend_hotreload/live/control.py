"""Own the admission fence, versions and receipts in the single API process."""
import asyncio
from collections import OrderedDict
import os
import uuid

from .reference import references
from .journal import Journal


class Controller:
    def __init__(self, client, gate):
        self.client, self.gate = client, gate
        self.instance = uuid.uuid4().hex
        self.epoch = self.code_epoch = 0
        self.active_digest = "base"
        self.golden = None
        self.baseline = self.startup_settings = self.limit_reference = None
        self.tp = client.vllm_config.parallel_config.tensor_parallel_size
        self.lock = asyncio.Lock()
        self.history = []
        self.host = None
        self.schedule_generation = 0
        self.schedule_binding = None
        self.scheduler_state = self.quota = self.quota_reference = None
        self.profile = os.getenv("RSI_LIVE_PROFILE")
        self.limit_pins = references()
        self.audit = os.getenv("RSI_LIVE_AUDIT_WEIGHTS") == "1"
        self.journal = Journal(os.getenv("RSI_LIVE_JOURNAL_DIR"), self.instance)
        self.receipts = OrderedDict()
        self.quarantined = None
        self.testing = os.getenv("RSI_LIVE_TESTING") == "1"

    async def handle(self, action, body):
        from .transaction import handle
        return await handle(self, action, body)

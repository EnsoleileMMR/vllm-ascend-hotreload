"""MooncakeConnectorV1 evidence, collected inside the serialized EngineCore loop.

A scheduler with no running requests can still retain blocks for a remote
reader. Never call a connector's get-and-clear methods to inspect that state.
"""

from functools import wraps
import os

PRODUCER = "kv_producer"
CONSUMER = "kv_consumer"
CONNECTOR = "MooncakeConnectorV1"
PEER_ENV = "ASCEND_HOTRELOAD_PD_PEER"


def capable(info):
    value = info.get("connector") or {}
    return bool(os.getenv(PEER_ENV) and value.get("name") == CONNECTOR
                and value.get("role") in (PRODUCER, CONSUMER))


def supported(core):
    from .kv_format import connector
    cfg = connector(core.vllm_config)
    obj = core.scheduler.connector
    return (capable({"connector": cfg})
            and type(obj).__module__ == "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"
            and type(obj).__name__ == "MooncakeConnector" and obj.connector_scheduler is not None
            and core.scheduler.ec_connector is None)


def idle(scheduler):
    """Require both the vLLM request table and the connector's handoff lists."""
    connector = scheduler.connector
    pending = connector.connector_scheduler
    return not (
        scheduler.requests or scheduler._kv_transfer_req_ids or scheduler.finished_recving_kv_req_ids
        or scheduler.failed_recving_kv_req_ids or connector.has_pending_push_work()
        or pending._reqs_need_recv or pending._reqs_need_send or pending._reqs_in_batch
        or scheduler.num_waiting_for_streaming_input or any(scheduler.get_request_counts())
    )


class ReceiveEvidence:
    """Scope the observer to a single synthetic request on one selected D core."""

    def __init__(self, scheduler, tx, remote_id):
        self.tx = tx
        self.count = self.loaded = 0
        self.failed = False
        self.owner = s = scheduler
        self.existed = "_update_waiting_for_remote_kv" in vars(s)
        self.original = old = s._update_waiting_for_remote_kv

        @wraps(old)
        def observe(request):
            params = request.kv_transfer_params or {}
            matched = params.get("remote_request_id") == remote_id
            key = request.request_id
            success = (key in s.finished_recving_kv_req_ids and key not in s.failed_recving_kv_req_ids)
            local_tokens = params.get("num_computed_tokens")
            computed = request.num_computed_tokens
            result = old(request)
            if matched:
                self.count += 1
                if (not success or type(local_tokens) is not int or type(computed) is not int
                        or not 0 <= local_tokens < computed):
                    self.failed = True
                else:
                    self.loaded += computed - local_tokens
            return result

        self.observe = observe
        s._update_waiting_for_remote_kv = observe

    def finish(self, tx):
        s = self.owner
        if tx != self.tx or s._update_waiting_for_remote_kv is not self.observe:
            raise ValueError("KV evidence ownership changed")
        if self.existed:
            s._update_waiting_for_remote_kv = self.original
        else:
            del s._update_waiting_for_remote_kv
        return {"receives": self.count, "loaded": self.loaded, "failed": self.failed}


def utility(core, action, body):
    if not supported(core):
        raise ValueError("unsupported paired connector")
    s = core.scheduler
    current = getattr(core, "_rsi_receive", None)
    if action == "status":
        return {"idle": idle(s) and not core.batch_queue and getattr(core, "deferred_step", None) is None,
                "observing": current is not None}
    if core.vllm_config.kv_transfer_config.kv_role != CONSUMER:
        raise ValueError("only the decoder observes completed loads")
    if core.engine_index != body["dp"]:
        if current is not None:
            raise ValueError("unexpected receive on another core")
        return {"selected": False}
    if action == "arm" and current is None and idle(s):
        core._rsi_receive = ReceiveEvidence(s, body["tx"], body["remote_id"])
        return {"selected": True}
    if action == "finish" and current is not None:
        receipt = current.finish(body["tx"])
        core._rsi_receive = None
        return {"selected": True, **receipt}
    raise ValueError("out-of-order receive verification")

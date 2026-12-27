"""Check installed vLLM integration points without starting a model or touching KV data.

Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 in the target Python environment.
The test uses real vLLM response and scheduler implementations with synthetic
positions and scheduler state. A pass is not a device or connector transfer.
"""

import inspect
import json
from types import SimpleNamespace as NS

from vllm_ascend_hotreload.managed.ipc import decode
from vllm_ascend_hotreload.managed.pd_transfer import ReceiveEvidence
from vllm_ascend_hotreload.managed.reference import scores


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def stock_response():
    from vllm import SamplingParams
    from vllm.entrypoints.openai.completion.protocol import CompletionResponseChoice
    from vllm.logprobs import Logprob

    ids = [2, 21, 3, 9]
    rows = [None] + [
        {99: Logprob(logprob=-0.15, rank=1), token: Logprob(logprob=-1.25 - i, rank=4)}
        for i, token in enumerate(ids[1:])
    ]
    choice = CompletionResponseChoice(index=0, text="", prompt_token_ids=ids, prompt_logprobs=rows,
                                      token_ids=[5], finish_reason="length")
    wire = decode(choice.model_dump_json())
    values = scores(ids, wire["prompt_token_ids"], wire["prompt_logprobs"], wire=True)
    check(values == scores(ids, ids, rows) == [-1.25, -2.25, -3.25], "stock response moved the target token")
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, prompt_logprobs=1)
    check(params.prompt_logprobs == 1, "prompt scoring is unavailable")
    return len(values)


def receive_callback(failed):
    from vllm.v1.core.sched.scheduler import Scheduler

    uid = "pd-fixture"
    req = NS(request_id=uid, num_computed_tokens=128, num_tokens=129,
             kv_transfer_params={"remote_request_id": "prefill", "num_computed_tokens": 0})
    scheduler = NS(connector=object(), failed_recving_kv_req_ids={uid} if failed else set(),
                   finished_recving_kv_req_ids={uid}, kv_cache_manager=NS(cache_blocks=lambda r, n: None),
                   needs_kv_cache_zeroing=False, _mark_prefix_replay=lambda *a, **kw: 0,
                   _load_restores_replay_window=lambda r: True)
    original = Scheduler._update_waiting_for_remote_kv.__get__(scheduler)
    scheduler._update_waiting_for_remote_kv = original
    observer = ReceiveEvidence(scheduler, "tx", "prefill")
    scheduler._update_waiting_for_remote_kv(req)
    proof = observer.finish("tx")
    check(scheduler._update_waiting_for_remote_kv is original and not scheduler.finished_recving_kv_req_ids,
          "scheduler callback or queue was not restored")
    check(proof == {"receives": 1, "loaded": 0 if failed else 128, "failed": failed}, "invalid receipt")
    return proof


def check_interfaces():
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient

    methods = {
        AsyncLLM.add_request: ("request_id", "data_parallel_rank", "params"),
        AsyncLLM.abort: ("request_id", "internal"),
        AsyncLLM.reset_prefix_cache: ("reset_running_requests", "reset_connector"),
        AsyncMPClient.call_utility_all_async: ("method",),
        AsyncMPClient.get_engine_ranks: (),
    }
    for method, keys in methods.items():
        check(set(keys) <= inspect.signature(method).parameters.keys(), "incompatible " + method.__qualname__)
    return [method.__qualname__ for method in methods]


if __name__ == "__main__":
    print(json.dumps({"code": "CONTRACT_PASSED", "interfaces": check_interfaces(),
                      "positions": stock_response(), "successful_load": receive_callback(False),
                      "failed_load": receive_callback(True), "device_execution": False}, sort_keys=True))

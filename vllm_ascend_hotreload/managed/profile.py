"""Effective configuration discovery. Never change serving parameters to make a plan fit."""

import asyncio
import math
import os

EXTENSION = "vllm_ascend_hotreload.live.worker.LiveExtension"


async def lifecycle_blocker(client):
    """Inspect native lifecycle ownership on demand, never during normal generation."""
    checkpoint = getattr(client, "checkpoint_state", None)
    sleeping = getattr(client, "is_sleeping", None)
    try:
        if callable(checkpoint):
            state, error = await asyncio.wait_for(checkpoint(), 10)
            if getattr(state, "value", state) != "running" or error:
                return "checkpoint is not in the running state"
        if callable(sleeping) and await asyncio.wait_for(sleeping(), 10) is not False:
            return "engine is sleeping"
    except Exception:
        return "could not establish native engine lifecycle state"
    return None


def _startup_settings(cfg):
    """Only scalar configuration values observed on the frontend, never a model path or connector."""
    result = {}
    for owner, name, key in (
        ("model_config", "max_model_len", "max_model_len"),
        ("model_config", "enforce_eager", "enforce_eager"),
        ("scheduler_config", "async_scheduling", "async_scheduling"),
        ("cache_config", "enable_prefix_caching", "enable_prefix_caching"),
        ("cache_config", "block_size", "block_size"),
        ("cache_config", "cache_dtype", "kv_cache_dtype"),
        ("cache_config", "mamba_ssm_cache_dtype", "mamba_ssm_cache_dtype"),
        ("cache_config", "kv_cache_memory_bytes", "kv_cache_memory_bytes"),
        ("cache_config", "gpu_memory_utilization", "gpu_memory_utilization"),
        ("cache_config", "kv_offloading_size", "kv_offloading_size"),
    ):
        val = getattr(getattr(cfg, owner, None), name, None)
        if type(val) is bool or (type(val) is int and val > 0) or (type(val) is str and val):
            result[key] = val
        elif type(val) is float and math.isfinite(val) and val > 0:
            result[key] = val
    return result


def profile(client, args):
    cfg = client.vllm_config
    p = cfg.parallel_config
    topology = {
        "api": max(getattr(args, "api_server_count", None) or 1, getattr(p, "_api_process_count", None) or 1),
        "tp": p.tensor_parallel_size,
        "dp": p.data_parallel_size,
        "pp": p.pipeline_parallel_size,
        "pcp": getattr(p, "prefill_context_parallel_size", 1),
        "dcp": getattr(p, "decode_context_parallel_size", 1),
        "nodes": getattr(p, "nnodes", 1),
        "ep": bool(getattr(p, "enable_expert_parallel", False)),
    }
    flags = {
        "prefix_cache": bool(cfg.cache_config.enable_prefix_caching),
        "kv_transfer": cfg.kv_transfer_config is not None,
        "speculative": cfg.speculative_config is not None,
        "lora": cfg.lora_config is not None,
        "async_scheduling": bool(getattr(getattr(cfg, "scheduler_config", None), "async_scheduling", False)),
        "dev_mode": os.getenv("VLLM_SERVER_DEV_MODE", "0") not in ("0", "false", "False", ""),
    }
    # Capabilities of the existing, proven single-EngineCore transaction adapter.
    # Every restriction here is local to this adapter, never vllm serve.
    reasons = []
    from .worker_rpc import available
    if not available(p):
        reasons.append("worker_extension_unavailable")
    if os.getenv("RSI_LIVE_SCHEDULER") != "1":
        reasons.append("scheduler_utility_unavailable")
    if topology["api"] > 1:
        reasons.append("needs_all_frontend_fence")
    if any(topology[key] != 1 for key in ("dp", "pp", "pcp", "dcp", "nodes")) or topology["ep"]:
        reasons.append("needs_group_coordinator")
    if flags["prefix_cache"] and not callable(getattr(client, "reset_prefix_cache", None)):
        reasons.append("prefix_cache_reset_unavailable")
    for key in ("kv_transfer", "speculative", "lora", "dev_mode"):
        if flags[key]:
            reasons.append("unverified_" + key)
    scheduler = getattr(cfg, "scheduler_config", None)
    limits = {}
    if scheduler is not None:
        for key, fallback in (("max_num_active_reqs", "max_num_seqs"),
                              ("max_num_scheduled_tokens", "max_num_batched_tokens"),
                              ("long_prefill_token_threshold", "long_prefill_token_threshold")):
            attr = "max_num_active_seqs" if key == "max_num_active_reqs" else key
            val = getattr(scheduler, attr, None)
            if val is None:
                val = getattr(scheduler, fallback, None)
            if type(val) is int:
                limits[key] = val
    port = getattr(args, "port", None)
    from .kv_format import connector
    from .pd_transfer import capable
    from .reference import scoring_blocker
    blocker = scoring_blocker(cfg)
    if blocker:
        flags["prompt_scoring_blocker"] = blocker
    if capable({"connector": connector(cfg)}):
        flags["paired"] = True
    return {"topology": topology, "features": flags, "restrictions": reasons, "startup_limits": limits,
            "startup_settings": _startup_settings(cfg),
            "serving_port": port if type(port) is int else None, "connector": connector(cfg)}

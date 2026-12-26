"""Optional independent cold-start evidence for changes in scheduling semantics."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import re


def references():
    pins = set(filter(None, os.getenv("RSI_LIVE_LIMITS_REFS", "").split(",")))
    if pins and (not os.getenv("RSI_LIVE_PROFILE") or len(pins) > 32
                 or any(not re.fullmatch("[0-9a-f]{64}", pin) for pin in pins)):
        raise ValueError("invalid scheduler reference configuration")
    return pins


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _hash(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def reference(c, workers, prior, desired, answers):
    """The operator's deployment ID must bind weights, tokenizer, image and extension build."""
    cfg = c.client.vllm_config
    model = cfg.model_config
    hf = getattr(model, "hf_config", None)
    metadata = {
        "workload": "limits-v1-61-1377-seed1729-top3-greedy6",
        "deployment": c.profile,
        "model": _hash(json.loads(hf.to_json_string(use_diff=False)) if hf else None),
        "dtype": str(getattr(model, "dtype", None)), "max_model_len": model.max_model_len,
        "tp": c.tp, "shapes": workers[0]["graph"]["shapes"],
        "async_scheduling": getattr(getattr(cfg, "scheduler_config", None), "async_scheduling", None),
        "versions": {k: _version(k) for k in ("vllm", "vllm-ascend", "torch", "torch-npu")},
        "prior": prior, "desired": desired, "output": answers["output"],
    }
    return {"pin": _hash(metadata), "evidence": metadata}

"""Deployment fingerprint shared by checkpoints and observation baselines."""
from functools import lru_cache
import os

from .identity import digest


@lru_cache(maxsize=1)
def _versions():
    # Inventory is confined to the first management operation. Importing an
    # accelerator stack here would also change lazy registration and JIT state.
    from importlib import metadata

    versions = {}
    for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton", "triton-ascend"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def model_key(c, versions=_versions):
    config = c.client.vllm_config
    model = config.model_config
    fields = ("model", "tokenizer", "revision", "tokenizer_revision", "dtype", "quantization", "max_model_len",
              "seed", "tokenizer_mode", "runner_type", "code_revision", "enforce_eager")
    return digest({"model": [str(getattr(model, name, None)) for name in fields],
                   "tp": c.tp, "dp": getattr(getattr(c, "group", None), "dp", 1),
                   "runtime": versions(),
                   "hf": str(getattr(getattr(model, "hf_config", None), "_commit_hash", None)),
                   "backend": [os.getenv(k) for k in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_ATTENTION_BACKEND")],
                   "stack": os.getenv("ASCEND_HOTRELOAD_LIGHT_PROFILE", "")})

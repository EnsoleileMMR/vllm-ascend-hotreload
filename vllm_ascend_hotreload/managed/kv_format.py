"""Read-only P/D format evidence. Never export addresses, connector options or prompts."""

import os
import re

from .planner import digest
from .profile import lifecycle_blocker
from .worker_rpc import available

_FIELDS = ("model_dtype", "kv_dtype", "attention_backends", "block_size", "kernel_block_sizes",
           "layout", "cache_groups", "architecture")
_SAFE = re.compile(r"^[a-zA-Z0-9_+.-]{1,160}$")


def _label(value):
    if value is None:
        return None
    if isinstance(value, type):
        value = value.__module__ + "." + value.__qualname__
    else:
        value = getattr(value, "name", value)
    label = str(value).removeprefix("torch.")
    return label if _SAFE.fullmatch(label) else None


def _positive(value):
    return value if type(value) is int and value > 0 else None


def _architecture(model):
    config = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    if config is None:
        return None
    fields = {k: _positive(getattr(config, k, None)) for k in (
        "num_hidden_layers", "num_key_value_heads", "num_attention_heads", "head_dim",
        "hidden_size", "vocab_size", "kv_lora_rank", "qk_rope_head_dim")}
    fields["model_type"] = _label(getattr(config, "model_type", None))
    if not all(fields[k] for k in ("model_type", "hidden_size", "num_hidden_layers")):
        return None
    return digest(fields)


def format_of(config, runner=None):
    cache = config.cache_config
    model = getattr(config, "model_config", None)
    dtype = _label(getattr(model, "dtype", None))
    configured = _label(getattr(cache, "cache_dtype", None))
    actual = _label(getattr(runner, "kv_cache_dtype", None))
    backing = getattr(runner, "kv_cache_config", None)
    layout = (_label(getattr(backing, "kv_cache_layout", None))
              or _label(getattr(cache, "kv_cache_layout", None)))
    backend = _label(getattr(getattr(config, "attention_config", None), "backend", None))
    backends = set()
    for items in getattr(runner, "attn_groups", ()) or ():
        for item in items:
            value = getattr(item, "backend", None)
            if value is not None:
                backends.add(_label(value if isinstance(value, (str, type)) else type(value)))
    sizes = [_positive(size) for size in getattr(runner, "kernel_block_sizes", ()) or ()]
    groups = []
    for group in getattr(backing, "kv_cache_groups", ()) or ():
        spec = getattr(group, "kv_cache_spec", None)
        if spec is not None:
            groups.append({"kind": _label(type(spec)), "dtype": _label(getattr(spec, "dtype", None)),
                           "head_size": _positive(getattr(spec, "head_size", None)),
                           "block_size": _positive(getattr(spec, "block_size", None)),
                           "layers": len(getattr(group, "layer_names", ()) or ())})
    return {"model_dtype": dtype, "kv_dtype": actual or (dtype if configured == "auto" else configured),
            "layout": layout, "block_size": _positive(getattr(cache, "block_size", None)),
            "kernel_block_sizes": sizes if sizes and None not in sizes else None,
            "attention_backends": sorted(backends) if backends and None not in backends else None,
            "cache_groups": groups or None, "architecture": _architecture(model),
            "requested_kv_dtype": configured, "requested_backend": backend}


def connector(config):
    kv = config.kv_transfer_config
    if kv is None:
        return None
    return {"name": _label(getattr(kv, "kv_connector", None)),
            "role": _label(getattr(kv, "kv_role", None))}


def record(info, instance, fmt, *, workers=0, reason=None):
    item = {"schema": 1, "instance": instance, "topology": info["topology"],
            "connector": info["connector"], "format": fmt, "workers_observed": workers,
            "source": "workers" if workers else "configuration", "reason": reason}
    return {"code": "KV_FORMAT", "fingerprint": digest(item), **item}


async def snapshot(client, info, instance):
    """Use only a metadata RPC. Do not create a Participant, synchronize or touch KV contents."""
    from .collectives import AllCores
    config = client.vllm_config
    configured = format_of(config)

    def fallback(reason):
        return record(info, instance, configured, reason=reason)

    if not info.get("connector"):
        return {"code": "NO_KV_TRANSFER", "reason": "this engine has no configured KV connector"}
    if (not available(config.parallel_config) or info["topology"]["pp"] != 1
            or os.getenv("RSI_LIVE_SCHEDULER") != "1"):
        return fallback("worker format reader unavailable")
    if await lifecycle_blocker(client):
        return fallback("engine is not running")
    try:
        group = AllCores(client, info["topology"])
        rows = await group.workers("kv_format", {})
    except Exception as exc:
        return fallback("could not verify every engine: " + type(exc).__name__)
    if not rows or not all(r.get("ok") is True and isinstance(r.get("format"), dict) for r in rows):
        return fallback("one or more Worker reports are unavailable")
    if not all(r["format"] == rows[0]["format"] for r in rows):
        return fallback("Worker formats differ within this engine")
    return record(info, instance, rows[0]["format"], workers=len(rows))


def validate(report):
    if type(report) is not dict or report.get("code") != "KV_FORMAT" or report.get("schema") != 1:
        raise ValueError("expected a kv-format report")
    fields = {k: v for k, v in report.items() if k not in ("fingerprint", "code")}
    if (report.get("fingerprint") != digest(fields) or type(report.get("connector")) is not dict
            or type(report.get("topology")) is not dict or type(report.get("format")) is not dict
            or not isinstance(report.get("instance"), str) or not report["instance"]):
        raise ValueError("invalid or incomplete kv-format report")
    topology = report["topology"]
    if not all(_positive(topology.get(k)) for k in ("dp", "tp", "pp", "pcp")):
        raise ValueError("incomplete topology")
    expected = topology["dp"] * topology["tp"] * topology["pp"] * topology["pcp"]
    if (report.get("source") not in ("configuration", "workers") or
            type(report.get("workers_observed")) is not int or
            report["workers_observed"] != (expected if report["source"] == "workers" else 0)):
        raise ValueError("unexpected Worker count")
    return report["format"]


def compare(prefill, decode):
    """Conservatively compare two captures. No topology equality requirement."""
    p, d = validate(prefill), validate(decode)
    if prefill["instance"] == decode["instance"]:
        raise ValueError("provide snapshots of two distinct engines")
    conflicts, unresolved, differences = [], [], {}
    for index, (side, node) in enumerate((("prefill", prefill), ("decode", decode))):
        role = node["connector"].get("role")
        if not role:
            unresolved.append(side + ".role")
        elif role not in (("kv_producer", "kv_both") if not index else ("kv_consumer", "kv_both")):
            conflicts.append(side + ".role")
        if node["source"] != "workers":
            unresolved.append(side + ".worker_evidence")
    name = prefill["connector"].get("name")
    if not name or name != decode["connector"].get("name"):
        unresolved.append("connector")
    for field in _FIELDS:
        a, b = p.get(field), d.get(field)
        if not a or not b:
            unresolved.append(field)
        elif a != b:
            differences[field] = {"prefill": a, "decode": b}
            if field in ("model_dtype", "kv_dtype", "architecture"):
                conflicts.append(field)
            else:
                # Layout conversions, kernel pages and block ratios depend on
                # the connector, model and sharding. Never infer from DP/PCP alone.
                unresolved.append(field)
    code = "KV_MISMATCH" if conflicts else ("KV_UNVERIFIED" if unresolved else "KV_MATCH")
    return {"code": code, "conflicts": conflicts, "unverified": unresolved, "differences": differences,
            "prefill": prefill["fingerprint"], "decode": decode["fingerprint"],
            "requires_pair_canary": True, "authorizes_update": False}

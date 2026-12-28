"""Optional independent cold-start evidence for changes in scheduling semantics."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re

_DIRECTORY = "ASCEND_HOTRELOAD_LIMITS_DIRECTORY"


def profile():
    # An edit workspace has a per-session signing ID. A cold reference
    # needs a stable ID across the two separately launched engines.
    return os.getenv("RSI_LIVE_LIMITS_PROFILE") or os.getenv("RSI_LIVE_PROFILE")


def configure(env, name, pins, *, receipt=None, workspace=None):
    env.pop(_DIRECTORY, None)
    if name is None and not pins and receipt is None:
        return
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name):
        raise ValueError("supply a stable --limits-profile ID for the exact model and runtime")
    if receipt is not None:
        if not receipt:
            raise ValueError("provide a non-empty --limits-ref path")
        path = Path(receipt).expanduser().absolute()
        if path.is_symlink() or path.resolve(strict=True) != path:
            raise ValueError("use the real scheduler reference path")
        if workspace and path.is_relative_to(Path(workspace).resolve()):
            raise ValueError("keep the scheduler references outside the editable workspace")
        if path.is_dir():
            env[_DIRECTORY] = json.dumps(_store(path))
        else:
            pins = [*pins, _approved_file(path, name)["pin"]]
    if len(pins) > 32 or any(not re.fullmatch(r"[0-9a-f]{64}", p) for p in pins):
        raise ValueError("supply up to 32 SHA256 --limits-pin values")
    env["RSI_LIVE_LIMITS_PROFILE"] = name
    # A named cold run starts with no approved exceptions unless supplied.
    env["RSI_LIVE_LIMITS_REFS"] = ",".join(pins)


def _store(path):
    from ..managed.ipc import private
    info = private(path).stat()
    if path.resolve(strict=True) != path:
        raise ValueError("scheduler reference directory changed")
    return {"root": str(path), "dev": info.st_dev, "ino": info.st_ino}


def approval_store():
    value = os.getenv(_DIRECTORY)
    return json.loads(value) if value else None


def _approved_file(path, deployment):
    from ..managed.ipc import MAX_OUT, decode
    from .approved import _read
    try:
        record = decode(_read(path, MAX_OUT, secret=True))
    except (ValueError, RecursionError) as exc:
        raise ValueError("use a private, valid limits-reference receipt") from exc
    data = record.get("evidence") if type(record) is dict else None
    if (not isinstance(data, dict) or record.get("code") != "REFERENCE" or data.get("code") != "REFERENCE"
            or type(record.get("revision")) is not int or record["revision"] != 0
            or type(data.get("epoch")) is not int or data["epoch"] != 0
            or not isinstance(data.get("instance"), str) or not data["instance"]
            or record.get("profile") != deployment or record.get("pin") != data.get("pin")
            or not confirmed(data, {}) or data["evidence"]["deployment"] != deployment):
        raise ValueError("invalid or incompatible cold scheduler receipt")
    return data


def approval(c, pin):
    """Only the operator can enroll a directory. The request never supplies a path."""
    if pin in c.limit_pins:
        return "APPROVED"
    store = c.limit_store
    if not store:
        return "UNLISTED"
    try:
        root = Path(store["root"])
        if not re.fullmatch("[0-9a-f]{64}", pin) or _store(root) != store:
            return "INVALID"
        data = _approved_file(root / (pin + ".json"), c.profile)
        if data["pin"] == pin and data["instance"] != c.instance:
            return "APPROVED"
    except FileNotFoundError:
        return "MISSING"
    except (OSError, ValueError, RecursionError):
        pass
    return "INVALID"


def references():
    pins = set(filter(None, os.getenv("RSI_LIVE_LIMITS_REFS", "").split(",")))
    if pins and (not profile() or len(pins) > 32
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


def limit_difference(expected, actual, replicas):
    """Explain a failed full-output comparison. Never used as an approval.

    _batch returns one contiguous group of requests per DP rank, in submission
    order. The full digest covers token IDs, top logprobs and ranks. Per-request
    digests cover only token IDs. Do not infer score drift from missing hashes.
    """
    left, right = expected.get("tokens"), actual.get("tokens")
    unknown = {"code": "UNCLASSIFIED"}
    if (type(replicas) is not int or replicas < 1 or not isinstance(left, list)
            or not isinstance(right, list) or not left or len(left) != len(right)):
        return unknown
    changes = []
    total = changed = 0
    for wave, (before, after) in enumerate(zip(left, right)):
        if (not isinstance(before, list) or not isinstance(after, list) or not before
                or len(before) != len(after) or len(before) % replicas):
            return unknown
        width = len(before) // replicas
        total += len(before)
        for index, (a, b) in enumerate(zip(before, after)):
            if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in (a, b)):
                return unknown
            if a != b:
                changed += 1
                if len(changes) < 8:
                    dp, request = divmod(index, width)
                    changes.append({"wave": wave, "dp": dp, "request": request})
    if not changed and expected.get("output") == actual.get("output"):
        return unknown
    return {"code": "TOKENS_CHANGED" if changed else "SCORES_OR_RANKS_CHANGED",
            "compared_requests": total, "changed_token_sequences": changed, "examples": changes}


def valid_prior(values):
    basic = {"max_num_active_reqs", "max_num_scheduled_tokens"}
    threshold = "long_prefill_token_threshold"
    return (type(values) is dict and basic <= values.keys() <= basic | {threshold}
            and all(type(v) is int and v >= int(k != threshold) for k, v in values.items()))


def confirmed(reply, prior):
    """Confirm that the response covers this prior and two matching runs."""
    meta = reply.get("evidence")
    first, repeat = reply.get("first"), reply.get("repeat")
    if not all(isinstance(x, dict) for x in (meta, first, repeat)):
        return False
    output = meta.get("output")
    return (valid_prior(meta.get("prior")) and valid_prior(meta.get("desired"))
            and meta["prior"] != meta["desired"] and meta.get("deployment")
            and all(meta["prior"].get(k) == v for k, v in prior.items())
            and isinstance(output, str) and bool(re.fullmatch("[a-f0-9]{64}", output))
            and first.get("output") == repeat.get("output") == output
            and _hash(meta) == reply.get("pin"))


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
        **({"descriptors": workers[0]["graph"]["descriptors"]} if workers[0]["graph"].get("descriptors") else {}),
        "async_scheduling": getattr(getattr(cfg, "scheduler_config", None), "async_scheduling", None),
        "versions": {k: _version(k) for k in ("vllm", "vllm-ascend", "torch", "torch-npu")},
        "prior": prior, "desired": desired, "output": answers["output"],
    }
    return {"pin": _hash(metadata), "evidence": metadata}

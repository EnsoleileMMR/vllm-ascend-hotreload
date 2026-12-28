"""Observe an already isolated OpenAI-compatible deployment. Never restart a user's server."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from . import idle
from .compare import ROLES, accuracy
from ..model import PASS, digest


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def store(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with target.open("x", encoding="utf-8") as out:
        out.write(raw + "\n")


def pid_identity(pid):
    # /proc/PID/stat starttime protects against PID reuse during the session.
    if type(pid) is not int or pid < 1:
        raise ValueError("invalid service process")
    proc = Path("/proc") / str(pid)
    fields = (proc/"stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] in ("Z", "X"):
        raise ValueError("service process ended")
    return {"pid": pid, "start": int(fields[19])}


def fetch(base, name, payload=None, timeout=240):
    if not re.fullmatch(r"https?://[A-Za-z0-9.-]+:[0-9]+", base):
        raise ValueError("expected an explicit OpenAI serving origin without paths or credentials")
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base + name, data, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as reply:
        if reply.status != 200 or reply.geturl() != request.full_url:
            raise ValueError("redirect or failed completion")
        return json.load(reply)


def active_model(url, name):
    rows = fetch(url, "/v1/models")["data"]
    info, = (item for item in rows if item["id"] == name)
    return {k: info.get(k) for k in ("id", "root", "max_model_len")}


def _token(value):
    match = re.fullmatch(r"token_id:([0-9]+)", value)
    if not match:
        raise ValueError("expected numeric logprob token IDs")
    return int(match[1])


def parse_reply(case, response, top_k):
    output, = response["choices"]
    values = output["logprobs"]
    ids = output["token_ids"]
    if (not ids or type(ids) is not list or len(ids) != case["max_tokens"] or output["index"] != 0
            or any(type(t) is not int or t < 0 for t in ids) or output["finish_reason"] != "length"
            or not isinstance(output["text"], str) or response["usage"]["completion_tokens"] != len(ids)
            or [_token(t) for t in values["tokens"]] != ids or
            any(len(values[key]) != len(ids) for key in ("token_logprobs", "top_logprobs"))):
        raise ValueError("incomplete ID or score sequence: " + case["id"])
    steps = []
    for token, selected, scores in zip(ids, values["token_logprobs"], values["top_logprobs"]):
        items = {_token(t): value for t, value in scores.items()}
        if (len(items) < top_k or len(items) != len(scores) or items.get(token) != selected
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in items.values())):
            raise ValueError("missing, nonfinite or unaligned top-k scores: " + case["id"])
        steps.append(sorted(items.items()))
    return {"case": digest(case), "id": case["id"], "text": output["text"], "ids": ids, "scores": steps,
            "finish": output["finish_reason"], "input_tokens": response["usage"]["prompt_tokens"]}


def completion(url, config, case):
    request = {**config["wire"], "model": config["served_model"], "prompt": case["prompt"],
               "max_tokens": case["max_tokens"], "return_token_ids": True, "return_tokens_as_token_ids": True}
    result = fetch(url, "/v1/completions", request)
    if result["model"] != config["served_model"]:
        raise ValueError("completion model differs from the selected deployment")
    return parse_reply(case, result, request["logprobs"])


def state(target):
    from ...managed.cli import request
    return asyncio.run(request(target, "verification-state", timeout=120))


def identity(meta, config, mode, role):
    expected = {"native": 0, "cold": 0, "plugin": 0, "hot": 1, "restored": 2}
    if (mode not in config["modes"] or role not in ROLES or meta["role"] != role or meta["mode"] != mode
            or meta["model"] != config["model"] or meta["managed"] != (role in ("plugin", "hot", "restored"))
            or meta["revision"] != expected[role] or meta["tp"] != config["tp"] or not meta["runtime"]
            or meta["release"] != ("v2" if role in ("hot","cold") else "v1")
            or not meta["source"] or not meta["service"]["pid"] or not meta["service"]["start"]):
        raise ValueError("wrong process, deployment, revision, mode, source or model")
    return digest(meta)


def anchor(url, target, meta, config):
    if pid_identity(meta["service"]["pid"]) != meta["service"]:
        raise ValueError("process changed before observation")
    sample = {"service": meta["service"], "model": active_model(url, config["served_model"])}
    if meta["managed"]:
        current = state(target)
        idle.evaluate(current, tp=config["tp"], revision=meta["revision"], mode=meta["mode"])
        if current["instance"] != meta["instance"]:
            raise ValueError("managed instance changed")
        if any(r["active"] != meta["active"] for r in current["workers"]):
            raise ValueError("wrong active Worker publication")
        sample["off"] = current
    return sample


def capture(path, url, target, config, mode, role, meta):
    key = identity(meta, config, mode, role)
    start = anchor(url, target, meta, config)
    series = []
    for _ in range(config["accuracy_repeats"]):
        series.append([completion(url, config, case) for case in config["cases"]])
    end = anchor(url, target, meta, config)
    results = [accuracy(series[0], group, config["cases"], config["policy"]) for group in series[1:]]
    status = PASS if start == end and all(r["status"] == PASS for r in results) else "FAIL"
    record = {"version": 1, "config": digest(config), "deployment": key, "meta": meta, "before": start,
              "after": end, "samples": series, "repeats": results, "status": status, "collected_ns": time.time_ns()}
    store(path / "accuracy.json", record)
    if status != PASS:
        raise ValueError("unstable repeated output, process, graph, binding or observer state")
    return record

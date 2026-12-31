"""Bounded, deterministic LIGHT requests. Offline hits guide selection only."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations
import json
import os
from pathlib import Path

from .model import digest


@dataclass(frozen=True)
class Wave:
    prompts: tuple[tuple[int, ...], ...]
    count: int
    scores: bool = False
    seed: int | None = None

    @property
    def key(self):
        recipe = asdict(self)
        if self.seed is None:
            recipe.pop("seed")
        return digest({"wave": recipe, "temperature": 0, "ignore_eos": True})

    def validate(self, limit, vocab, active, step):
        if (self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**31)
                or type(self.count) is not int or not 1 <= self.count <= 3 or type(self.scores) is not bool
                or not 1 <= len(self.prompts) <= active or sum(map(len, self.prompts)) > step
                or any(not prompt or len(prompt) + self.count > limit or
                       any(type(t) is not int or not 0 <= t < vocab for t in prompt) for prompt in self.prompts)):
            raise ValueError("invalid LIGHT request or scheduler budget")
        return self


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


def model_key(c):
    config = c.client.vllm_config
    model = config.model_config
    fields = ("model", "tokenizer", "revision", "tokenizer_revision", "dtype", "quantization", "max_model_len",
              "seed", "tokenizer_mode", "runner_type", "code_revision", "enforce_eager")
    return digest({"model": [str(getattr(model, name, None)) for name in fields],
                   "tp": c.tp, "dp": getattr(getattr(c, "group", None), "dp", 1),
                   "runtime": _versions(),
                   "hf": str(getattr(getattr(model, "hf_config", None), "_commit_hash", None)),
                   "backend": [os.getenv(k) for k in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_ATTENTION_BACKEND")],
                   "stack": os.getenv("ASCEND_HOTRELOAD_LIGHT_PROFILE", "")})


def index(c):
    path = os.getenv("ASCEND_HOTRELOAD_LIGHT_INDEX")
    if not path:
        return []
    with Path(path).open("rb") as handle:
        payload = handle.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise ValueError("coverage index too large")
    data = json.loads(payload)
    if (not isinstance(data, dict) or type(data["version"]) is not int or data["version"] != 1
            or data["model"] != model_key(c)
            or not isinstance(data["waves"], list) or len(data["waves"]) > 256):
        raise ValueError("coverage index does not match the running model")
    for row in data["waves"]:
        if (not isinstance(row, dict) or not isinstance(row["layout"], str) or
                not isinstance(row["hits"], list) or not row["hits"] or
                not all(isinstance(hit, str) and hit for hit in row["hits"])):
            raise ValueError("invalid coverage index row")
    return data["waves"]


def cover(needed, options):
    """Costed set cover. Never merge requests into a different batch."""
    relevant = [(w, hits & needed, cost) for w, hits, cost in options if hits & needed]
    if not relevant or set().union(*(item[1] for item in relevant)) != needed:
        return []
    if len(relevant) <= 12:
        best = min((s for n in range(1, len(relevant) + 1) for s in combinations(relevant, n)
                    if set().union(*(r[1] for r in s)) == needed),
                   key=lambda subset: (sum(r[2] for r in subset), len(subset)))
        return [row[0] for row in best]
    chosen = []
    remaining = set(needed)
    while remaining:
        row = max(relevant, key=lambda item: len(remaining & item[1]) / item[2])
        remaining -= row[1]
        chosen.append(row)
    for row in reversed(chosen[:]):
        if set().union(*(r[1] for r in chosen if r is not row)) == needed:
            chosen.remove(row)
    return [row[0] for row in chosen]


def make(c, spec, recapture, graph, settings, rows):
    from ..live.transaction import _prompts, verification_plan
    cfg = c.client.vllm_config.model_config
    limit = cfg.max_model_len
    vocab = int(getattr(cfg, "get_vocab_size", lambda: 32000)())
    active = settings["max_num_active_reqs"]
    step = settings.get("max_num_scheduled_tokens", 2048)
    required = set(spec.get("targets") or [spec["site"]])
    scores = (spec["site"] in ("sample.token_ranks", "sample.log_softmax") or any(
        site.startswith("runner.function.vllm_ascend.worker.v2.sample.logprob.") for site in required))
    layout = digest(graph.get("descriptors", graph["shapes"]))
    options = []
    reserved = set()
    for row in rows:
        if row["layout"] != layout or not (set(row["hits"]) & required):
            continue
        wave = Wave(tuple(map(tuple, row["prompts"])), row["count"], row["scores"])
        wave.validate(limit, vocab, active, step)
        if scores and not wave.scores:
            continue
        if type(row.get("reserve", False)) is not bool:
            raise ValueError("invalid workload reserve flag")
        if row.get("reserve"):
            reserved.add(wave)
        if type(row["cost_us"]) is not int or row["cost_us"] <= 0:
            raise ValueError("invalid workload cost")
        options.append((wave, set(row["hits"]), row["cost_us"]))
    waves = []
    if recapture:
        graph_plan = verification_plan(c, graph, settings)
        if not graph_plan.expected:
            raise ValueError("no graph descriptors to replay")
        for size, prefill in graph_plan.waves:
            if prefill:
                prompts = _prompts(c, size, prefill)
            else:
                width = min(5, step // size, limit - 2)
                if width < 1:
                    raise ValueError("no decode step capacity")
                prompts = [[101, 103, 109, 117][:width-1] + [195 + i] for i in range(size)]
            waves.append(Wave(tuple(map(tuple, prompts)), 2, scores))
    # Capture already proves graph roots on every rebuilt descriptor. Do not
    # add unrelated eager samples for them. For mixed plans, reuse the same
    # decode batches if FULL observed the other roots there as well.
    if recapture:
        required.difference_update(spec.get("capture_targets", required.copy()))
        for wave, hits, _ in options:
            if wave in waves:
                required.difference_update(hits)
    if required:
        waves.extend(cover(required, [row for row in options if row[0] not in reserved]))
    if not waves:
        length = min(5, step, limit - 1)
        if length < 1:
            raise ValueError("no available context")
        waves.append(Wave(((101, 103, 109, 117)[:length-1] + (195,),), 1, scores))
    waves = list(dict.fromkeys(wave.validate(limit, vocab, active, step) for wave in waves))
    spare = [(w, hits, w in reserved) for w, hits, _ in sorted(options, key=lambda r: r[2]) if w not in waves]
    return waves, spare


def export_index(records):
    """Build an optional request index from successful, rank-complete recorded windows."""
    if not records or len({r["model"] for r in records}) != 1:
        raise ValueError("expected a single model profile")
    waves = []
    for row in records:
        if (not row["verified"] or len(row["rank_hits"]) != row["world"] or not row["rank_hits"]
                or type(row["cost_us"]) is not int or row["cost_us"] <= 0):
            raise ValueError("incomplete coverage record")
        hits = set.intersection(*(set(r) for r in row["rank_hits"]))
        if hits:
            waves.append({**row["wave"], "hits": sorted(hits), "layout": row["layout"],
                          "cost_us": row["cost_us"], "reserve": row.get("reserve", False)})
    return {"version": 1, "model": records[0]["model"], "waves": waves}

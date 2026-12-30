"""Explicit, expiring output samples. Never a source of executable history."""
from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from ..verifier import archive, tools, workloads
from ..verifier.model import digest
from ..live import trial_state, transaction as tx
from .protocol import require, Invalid
from .transaction import stable, stamp, guard


@dataclass(frozen=True)
class Wave(workloads.Wave):
    ignore_eos: bool = True

    @property
    def key(self):
        return digest([super().key, self.ignore_eos])


def requests(c, inputs, settings, driver):
    config = c.client.vllm_config.model_config
    params = inputs["sampling"]
    try:
        vocab = int(getattr(config, "get_vocab_size", lambda: 32000)())
        waves = []
        for w in inputs["waves"]:
            wave = Wave(tuple(map(tuple, w["prompts"])), w["count"], False, params.get("seed"), params["ignore_eos"])
            if (len(wave.prompts) > settings["max_num_active_reqs"]
                    or sum(map(len, wave.prompts)) > settings.get("max_num_scheduled_tokens", 2048)
                    or any(len(p) + wave.count > config.max_model_len or any(t >= vocab for t in p)
                           for p in wave.prompts)):
                raise ValueError("input size")
            waves.append(wave)
        driver._budget(waves)
        return tuple(waves), vocab
    except (TypeError, KeyError, OverflowError, ValueError) as exc:
        raise Invalid("request exceeds the model, scheduler or LIGHT budget", "BUDGET_EXCEEDED") from exc


def comparable(c, settings):
    return digest([workloads.model_key(c), c.tp, archive.settings_id(settings)])


def layout(rows):
    return digest([(r["rank"], r["graph"].get("kind"), r["graph"].get("descriptors"),
                    r["graph"].get("shapes")) for r in rows])


def restored(c, ref):
    """Bind an explicitly requested old sample to the just released undo.

    Physical programs may change only through the recorded rebuild. The layout
    is checked in the same live observation window, before inference.
    """
    runtime = c._atomic
    record = runtime.restored_link
    require(record and not runtime.point and not runtime.slot and not c.quarantined
            and not ref["protected"] and ref["kind"] == "observed" and ref.get("layout")
            and not trial_state.resident(c), "no eligible restored parent", "STALE_EVIDENCE")
    try:
        link = record.read()
    except (ValueError, TypeError) as exc:
        raise Invalid("unreadable recovery evidence", "STALE_EVIDENCE") from exc
    original, current = ref["subject"], archive.version(c)
    evidence = c.receipts.get(link["tx_id"])
    from ..managed.planner import digest as transaction_digest
    require(runtime.previous.get("state") == "ROLLED_BACK" and runtime.previous["tx_id"] == link["tx_id"]
            and evidence and evidence[0] == link["receipt_id"] and evidence[1] == 200
            and evidence[2]["code"] == "ROLLED_BACK" and link["revision"] == c.epoch == original["revision"]+2
            and link["current"] == transaction_digest(current) and link["subject"] == transaction_digest(original)
            and all(original[k] == current[k] for k in ("worker", "engine", "instance", "publications", "engine_lineage"))
            and link["before"] == transaction_digest(ref["facts"])
            and link["after"] == transaction_digest(runtime.facts)
            and len(ref["facts"]) == len(runtime.facts) == c.tp,
            "unrelated or outdated rollback", "STALE_EVIDENCE")
    for old, now in zip(ref["facts"], runtime.facts):
        require(all(old[k] == now[k] for k in ("rank", "role", "pid", "stage", "binding", "storage"))
                and now["epoch"] == old["epoch"]+2 and now["graph_ready"] and not now["probe_active"]
                and now["generation"] == old["generation"] + 2*int(link["recapture"])
                and (link["recapture"] or old["graph"] == now["graph"]),
                "participant or graph not restored", "STALE_EVIDENCE")
    return dict(ref, kind="restored_parent", receipt_id=link["receipt_id"],
                publication_id=link["publication_id"], restored_revision=c.epoch)


class Store(tools.Store):
    def __init__(self):
        super().__init__()
        self.compared = None
        self.evictions = OrderedDict()

    def evicted(self, key, reason):
        self.evictions[key] = reason
        while len(self.evictions) > 2 * self.report_limit:
            self.evictions.popitem(last=False)

    def retention(self, key=None):
        keys = list(self.reports)
        return dict(policy="FIFO", reports=len(keys), bytes=sum(len(r.data) for r in self.reports.values()),
                    max_reports=self.report_limit, max_bytes=self.byte_limit,
                    newer_reports=len(keys)-keys.index(key)-1 if key in self.reports else None,
                    evicted_by=self.evictions.get(key))

    def put(self, item):
        key = uuid4().hex
        self.samples[key] = archive.Record.seal(dict(item, id=key))
        while len(self.samples) > 32 or sum(len(v.data) for v in self.samples.values()) > 8*1024**2:
            self.samples.popitem(last=False)
        return key

    def sample(self, c, settings, facts, data, actual, numeric, *, graph_layout=None):
        return self.put(dict(kind="observed", deployment=archive.deployment(c), subject=archive.version(c),
                         facts=facts, workload=comparable(c, settings), inputs=data["inputs"], actual=actual,
                         expiry_source="observation", expires=monotonic()+600, numeric=numeric, layout=graph_layout,
                         protected=bool(getattr(c, "_trial_buffers", None)),
                         positions=data.get("positions"), vocab_ids=data.get("vocab_ids")))

    def lookup(self, c, slot, data, settings):
        if "baseline_id" not in data:
            return None
        ref = self.reference(data["baseline_id"])
        require(ref["inputs"] == data["inputs"] and ref["workload"] == comparable(c, settings)
                and ref["deployment"] == archive.deployment(c), "request or environment changed", "STALE_EVIDENCE")
        if data.get("reuse"):
            ref = restored(c, ref)
        elif ref["kind"] != "checkpoint_reference":
            parent = c._atomic.point or {}
            same = ref["subject"] == archive.version(c)
            earlier = (not slot and parent.get("parent_id") == ref["subject"]["worker"]
                       and ref["subject"]["revision"] + 1 == c.epoch)
            require(same or earlier, "reference is not the current subject or direct parent", "STALE_EVIDENCE")
            facts = slot.initial if slot else parent["participants"] if earlier else c._atomic.facts
            require(facts is None or facts == ref["facts"], "parent identity changed", "STALE_EVIDENCE")
        if data.get("positions"):
            require(ref["positions"] == data["positions"] and ref["vocab_ids"] == data["vocab_ids"],
                    "different logit coordinates", "STALE_EVIDENCE")
        return ref

    def compared_sample(self, c, slot, ref, output, window, settings, instrumented):
        # Only a matching, uninstrumented explicit observation may later qualify.
        if (not slot or not ref or ref["kind"] == "checkpoint_reference" or ref["protected"]
                or getattr(c, "_trial_buffers", None) or instrumented):
            return
        if output["tokens"] != ref["actual"]["tokens"]:
            self.compared = None
            return
        self.compared = archive.Record.seal(dict(tx=slot.tx_id, proof=window, baseline=ref["id"],
            version=slot.candidate, active=c.epoch+1, deployment=archive.deployment(c), workload=comparable(c, settings),
            inputs=ref["inputs"], facts=[dict(f, epoch=f["epoch"]+1, stage="clean") for f in slot.built],
            actual=output, expires=ref["expires"]))

    async def reuse(self, c, data):
        require(self.compared and not data.get("positions") and not trial_state.resident(c),
                "no comparable publication", "NO_BASELINE")
        prior = self.compared.read()
        point = c._atomic.point
        guard(c)
        require(point and point["publication_id"] == prior["tx"] and prior["version"] == c.active_digest
                and prior["active"] == c.epoch and prior["expires"] >= monotonic()
                and prior["deployment"] == archive.deployment(c) and prior["inputs"] == data["inputs"],
                "sample is not from this publication", "STALE_EVIDENCE")
        proof = self.reports.get(prior["proof"])
        require(proof, "comparison no longer retained", "STALE_EVIDENCE")
        doc = proof.read()
        ref = self.reference(prior["baseline"])
        settings = await tx.sched(c)
        facts = stamp(await stable(c))
        require(doc["tx_id"] == prior["tx"] and doc["tested"] == c.active_digest
                and doc["input_digest"] == digest(data["inputs"]) and doc["cleanup"]["confirmed"]
                and doc["token_digest"] == prior["actual"]["tokens"] == ref["actual"]["tokens"]
                and not doc["instrumented"] and doc["baseline_id"] == ref["id"] and ref["inputs"] == prior["inputs"]
                and facts == prior["facts"] and prior["workload"] == comparable(c, settings),
                "comparison or physical identity changed", "STALE_EVIDENCE")
        key = self.put(dict(prior, kind="compared", subject=archive.version(c), protected=False,
                            numeric=None, positions=None, vocab_ids=None))
        return dict(code="BASELINE_REUSED", baseline_id=key, source_tx=prior["tx"], proof_id=prior["proof"],
                    token_digest=prior["actual"]["tokens"], source="compared", published=c.active_digest,
                    revision=c.epoch, gate_open=True, cost=dict(requests=0, extra_requests=0, admission_closed_ns=0))

    async def export(self, c, data):
        sample = self.reference(data["reference_id"])
        require(sample["kind"] != "checkpoint_reference" and not sample["protected"]
                and sample["subject"] == archive.version(c) and sample["deployment"] == archive.deployment(c)
                and sample["facts"] == stamp(await stable(c)), "cannot attach this sample", "STALE_EVIDENCE")
        return dict(code="REFERENCE", reference={k: sample[k] for k in
                    ("id", "kind", "subject", "workload", "actual", "inputs", "numeric", "positions", "vocab_ids")})

    async def load(self, c, data):
        item = data["reference"]
        require(item["workload"] == comparable(c, await tx.sched(c)), "workload mismatch", "STALE_EVIDENCE")
        key = self.put(dict(item, kind="checkpoint_reference", checkpoint_id=data["checkpoint_id"],
                            deployment=archive.deployment(c), expires=monotonic()+600, protected=False))
        return dict(code="REFERENCE_IMPORTED", baseline_id=key, source="checkpoint_reference",
                    checkpoint_id=data["checkpoint_id"], reference_id=item["id"], subject=item["subject"],
                    cost=dict(requests=0, extra_requests=0))

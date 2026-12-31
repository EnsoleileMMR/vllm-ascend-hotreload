"""Bounded, explicitly requested raw-logit slices. No full-vocabulary host copy."""
import math

from ..live.sites import Binding, Target
from ..verifier.model import digest
from .protocol import require


def validate(data, batch, vocab, tp):
    if "positions" not in data:
        return None
    positions, ids = data["positions"], data["vocab_ids"]
    require(len(batch) == len(batch[0].prompts) == 1 and batch[0].ignore_eos,
            "logits require one non-speculative, fixed-length request", "UNSUPPORTED_LOGITS")
    require(max(positions) < batch[0].count and max(ids) < vocab, "position or ID out of bounds")
    require(4 * len(positions) * len(ids) * tp <= min(262144, data.get("max_bytes", 65536)),
            "logit slice exceeds the transfer budget", "BUDGET_EXCEEDED")
    return dict(positions=positions, vocab_ids=ids, vocab=vocab, count=batch[0].count)


class Sample:
    def __init__(self, options):
        self.options = options
        self.seen = 0
        self.parts = {}
        self.invalid = None

    def start(self, stack, owner):
        model = owner.runner.model
        if not callable(getattr(model, "compute_logits", None)):
            self.invalid = "no logits entry"
            return
        self.hook = Binding(Target(model, "compute_logits", False), "v3.logits", "slice", self.record)
        self.hook.install()
        stack.callback(self.hook.restore)

    def record(self, logits):
        i = self.seen
        self.seen += 1
        if i not in self.options["positions"] or self.invalid:
            return logits
        try:
            if logits is None or logits.ndim != 2 or tuple(logits.shape) != (1, self.options["vocab"]):
                self.invalid = "sharded, missing or ambiguous logits"
            else:
                # Materialize only the selected values. A view would retain the entire allocation.
                self.parts[i] = logits.detach()[0, self.options["vocab_ids"]].float().clone()
        except (TypeError, IndexError, AttributeError, ValueError):
            self.invalid = "unsupported output"
        return logits

    def result(self):
        if self.invalid or self.seen != self.options["count"] or set(self.parts) != set(self.options["positions"]):
            return dict(result="NOT_OBSERVED", calls=self.seen, reason=self.invalid or "ambiguous steps")
        values = [self.parts[i].cpu().tolist() for i in self.options["positions"]]
        self.parts.clear()
        if not all(math.isfinite(v) for row in values for v in row):
            return dict(result="NONFINITE", finite=False)
        flat = [v for row in values for v in row]
        return dict(result="OBSERVED", finite=True, raw_fp32=values, minimum=min(flat), maximum=max(flat),
                    digest=digest(values), bytes=len(flat)*4)


def compare(item, ref):
    if item.get("finite") is not True or not ref:
        return item
    if not ref.get("finite"):
        return dict(item, result="NO_BASELINE")
    pairs = [(a, b) for row, base in zip(item["raw_fp32"], ref["raw_fp32"], strict=True)
             for a, b in zip(row, base, strict=True)]
    return dict(item, result="MATCH" if item["digest"] == ref["digest"] else "DIFFERENT",
                max_abs=max(abs(a-b) for a, b in pairs),
                max_rel_nonzero=max((abs(a-b)/abs(b) for a, b in pairs if b), default=None),
                zero_reference_mismatches=sum(1 for a, b in pairs if not b and a != b))

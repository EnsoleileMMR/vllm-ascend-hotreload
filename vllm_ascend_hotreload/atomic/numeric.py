"""Bounded, explicitly requested raw-logit slices. No full-vocabulary host copy."""
import math

from ..live.sites import Binding, Target
from ..contracts.identity import digest
from ..verifier.v3.numeric import compare as compare, validate as validate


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

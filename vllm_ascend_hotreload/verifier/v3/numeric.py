"""Validation and comparison for bounded V3 logit samples."""
from ...contracts.messages import require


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

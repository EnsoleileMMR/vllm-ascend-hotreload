"""GDN prefill and decode may have different operators on Ascend.

A dispatch can be classified as prefill-only if *every* recorded decode
descriptor actually submits fused recurrent gating at every intended layer.
A missing standalone kernel launch is never a sufficient reason.
"""
from contextlib import contextmanager
import sys
from types import SimpleNamespace

from .bindings import Slots


SITE = "gdn.fused_gating"
SYMBOL = "fused_gdn_gating_kernel"
MODULE = "vllm_ascend.attention.gdn"


def _decode_only(descriptors):
    return bool(descriptors) and all(
        item["kind"] == "full" and item["owner"] == "target"
        and item["fields"].get("uniform_token_count") == 1
        and item["fields"].get("num_reqs") == item["num_tokens"]
        for item in descriptors.values())


def _layers(runner, module):
    # Match the actual implementation. On some versions the upstream class
    # reuses this method through a patch and has a different class name.
    core = module.AscendGatedDeltaNetAttention._forward_core
    return tuple(layer.A_log for _, layer in runner.get_model().named_modules()
                 if getattr(type(layer), "_forward_core", None) is core)


def resolve(graphs):
    mod = sys.modules.get(MODULE)
    if (not mod or not callable(getattr(mod, "_supports_fused_recurrent_gdn", None))
            or not callable(getattr(mod, "recurrent_gated_delta_rule", None))
            or not _decode_only(graphs.inventory.descriptors)
            or not mod._supports_fused_recurrent_gdn()):
        return 0
    return len(_layers(graphs.runner, mod))


def label(i):
    return "recurrent_gated_delta_rule:" + str(i)


class Fused:
    """Keep only CPU counters during the existing recapture window."""

    def __init__(self, layers, capturing):
        self.capture_members = tuple(SimpleNamespace(site=label(i)) for i in range(len(layers)))
        self.owners = {id(layer): i for i, layer in enumerate(layers)}
        if not layers or len(self.owners) != len(layers):
            raise ValueError("ambiguous GDN layer identity")
        self.capturing = capturing
        self.counts = [0] * len(layers)
        self.errors = 0

    @property
    def capture_calls(self):
        return sum(self.counts)

    @property
    def capture_vector(self):
        return tuple(self.counts)

    def watch(self, fn):
        def dispatch(*args, **kwargs):
            result = fn(*args, **kwargs)
            # Delay observation failures until all ranks finish capture.
            try:
                if self.capturing():
                    index = self.owners.get(id(kwargs.get("A_log")))
                    if (index is None or kwargs.get("use_gate_in_kernel") is not True
                            or kwargs.get("use_beta_sigmoid_in_kernel") is not True
                            or kwargs.get("dt_bias") is None or result is None):
                        self.errors += 1
                    else:
                        self.counts[index] += 1
            except Exception:
                self.errors += 1
            return result
        return dispatch


@contextmanager
def observe(runner, expected):
    import torch
    mod = sys.modules[MODULE]
    layers = _layers(runner, mod)
    if len(layers) != expected:
        raise ValueError("GDN layer set changed")
    witness = Fused(layers, torch.npu.is_current_stream_capturing)
    slots = Slots()
    slots.add(mod, "recurrent_gated_delta_rule", witness.watch(mod.recurrent_gated_delta_rule))
    try:
        slots.write(True)
        yield witness
    finally:
        slots.write(False)
        if not slots.owned():
            raise RuntimeError("GDN capture observer was not removed")
    if witness.errors:
        raise ValueError("unattributed GDN recurrent launch in graph")


def verify(layers, spec, row):
    graph = row["graph"]
    members = row["member_recordings"]
    if (type(layers) is not int or layers < 1 or layers > 8192
            or spec["kind"] != "triton" or spec["site"] != SITE
            or not _decode_only(graph["descriptors"]) or set(members) != set(graph["descriptors"])
            or row["capture_hits"] != 0 or row["recordings"] != {k: layers for k in members}):
        raise ValueError("unproven GDN decode routing")
    expected = {label(i) for i in range(layers)}
    if any(set(record) != expected or any(type(n) is not int or n != 1 for n in record.values())
           for record in members.values()):
        raise ValueError("partial or repeated fused GDN recording")

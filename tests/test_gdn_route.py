"""A fused decode operator cannot stand in for an actual prefill launch."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys

from vllm_ascend_hotreload.live import gdn_route as route


class DecodeProof(TestCase):
    def test_temporary_observer_requires_exact_layer_and_fusion(self):
        weights = [object(), object()]
        mod = SimpleNamespace(recurrent_gated_delta_rule=lambda *a, **k: [42])
        previous = mod.recurrent_gated_delta_rule
        torch = SimpleNamespace(npu=SimpleNamespace(is_current_stream_capturing=lambda: True))
        with patch.dict(sys.modules, {route.MODULE:mod, "torch":torch}), patch.object(
                route, "_layers", return_value=weights):
            kwargs = dict(use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, dt_bias=1)
            with route.observe(None, 2) as witness:
                for weight in weights:
                    self.assertEqual(mod.recurrent_gated_delta_rule(A_log=weight, **kwargs), [42])
                self.assertEqual(witness.capture_vector, (1,1))
            self.assertIs(mod.recurrent_gated_delta_rule, previous)
            for change in (dict(A_log=object()), dict(use_gate_in_kernel=False), dict(dt_bias=None)):
                with self.assertRaisesRegex(ValueError, "unattributed"):
                    with route.observe(None, 2):
                        mod.recurrent_gated_delta_rule(**{"A_log":weights[0], **kwargs, **change})
                self.assertIs(mod.recurrent_gated_delta_rule, previous)

    def test_each_decode_graph_requires_every_layer_once(self):
        spec = dict(site=route.SITE, kind="triton")
        graph = {str(n):dict(kind="full", owner="target", num_tokens=n,
                             fields=dict(uniform_token_count=1, num_reqs=n)) for n in (1,2)}
        row = dict(graph=dict(descriptors=graph), capture_hits=0, recordings={"1":2,"2":2},
                   member_recordings={g:{route.label(i):1 for i in range(2)} for g in graph})
        route.verify(2,spec,row)
        for corrupt in (dict(recordings={"1":2}), dict(capture_hits=1), dict(member_recordings={})):
            with self.assertRaises(ValueError):
                route.verify(2,spec,dict(row,**corrupt))
        with self.assertRaises(ValueError):
            route.verify(2,dict(spec,site="another.gating"),row)
        row["member_recordings"]["1"][route.label(1)] = 0
        with self.assertRaisesRegex(ValueError, "partial"):
            route.verify(2,spec,row)

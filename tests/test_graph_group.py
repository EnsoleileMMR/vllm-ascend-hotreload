"""No collective in planning, all communicating ranks in a graph fence."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from vllm_ascend_hotreload.live.graph import _recapture_group


class Rendezvous(unittest.TestCase):
    def setUp(self):
        self.dist = NS(get_backend=lambda group: group.backend, get_world_size=lambda group: group.n)
        self.tp = NS(world_size=4, cpu_group=NS(n=4, backend="gloo"))
        self.world = NS(world_size=8, cpu_group=NS(n=8, backend="gloo"))
        self.get_world = Mock(return_value=self.world)

    def resolve(self, **fields):
        return _recapture_group(NS(**fields), self.tp, self.get_world, self.dist)

    def test_independent_dp_does_not_wait_for_unrelated_world_group(self):
        self.assertIs(self.resolve(data_parallel_size=1), self.tp)
        self.get_world.assert_not_called()

    def test_ep_dp_and_pcp_choose_the_entire_model_group(self):
        self.assertIs(self.resolve(data_parallel_size=2, enable_expert_parallel=True), self.world)
        self.assertIs(self.resolve(prefill_context_parallel_size=2), self.world)
        self.assertIs(self.resolve(decode_context_parallel_size=2), self.tp)

    def test_incomplete_or_non_cpu_group_cannot_enter_capture(self):
        with self.assertRaises(ValueError):
            self.resolve(data_parallel_size=4)
        with self.assertRaises(ValueError):
            self.resolve(tensor_parallel_size=8)
        self.world.cpu_group.n = 4
        with self.assertRaises(ValueError):
            self.resolve(data_parallel_size=2)
        self.world.cpu_group = NS(n=8, backend="hccl")
        with self.assertRaises(ValueError):
            self.resolve(data_parallel_size=2)

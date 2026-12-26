import unittest
from types import SimpleNamespace as NS

import torch

from vllm_ascend_hotreload.live import sites, worker
from vllm_ascend_hotreload.live.graph import Graphs


class GenericTests(unittest.TestCase):
    def test_actual_owners_not_layer_numbers(self):
        for width in (3, 17):
            m = torch.nn.Module()
            m.experts = torch.nn.ModuleList([torch.nn.Linear(width, width) for _ in range(4)])
            m.projection = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.SiLU())
            m.shared = m.experts[1]
            runner = NS(get_model=lambda: m)
            registry = sites.discover(runner)
            self.assertIn("model.projection.1.forward", registry)
            self.assertNotIn("model.shared.forward", registry)
            self.assertNotIn("model.experts.1.forward", registry)
            site = "model.experts.3.forward"
            binding = sites.python_binding(registry[site], site, "clone")
            data = torch.rand(2, width)
            expected = m.experts[3](data)
            binding.install()
            self.assertTrue(m.experts[3](data).equal(expected))
            m.experts[0](data)
            self.assertEqual(binding.calls, 1)
            binding.restore()
            self.assertNotIn("forward", vars(m.experts[3]))
            fake = NS(sites=registry, runner=runner)
            m.experts[3] = torch.nn.Linear(width, width)
            with self.assertRaises(ValueError):
                worker.Participant._owner(fake, site)

    def test_unsupported_builtin_does_not_disrupt_rank_collectives(self):
        layer = NS(forward=lambda: {"not_a_tensor": 1})
        b = sites.python_binding(sites.Target(layer, "forward", True), "model.forward", "clone")
        b.install()
        self.assertEqual(layer.forward(), {"not_a_tensor": 1})
        self.assertEqual(b.stats()["errors"], 1)
        b.restore()

    def test_recordings_are_attributed_to_the_descriptor(self):
        class Manager:
            graphs = {}

            def needs_capture(self):
                return False

            def _capture_stream(self, desc):
                return desc.num_tokens

        m, p = Manager(), NS(capture_calls=0)
        g = Graphs(NS(cudagraph_manager=m))
        with g.recordings(p) as counts:
            for size, n in ((8, 5), (4, 0), (2, 2), (1, 6)):
                self.assertEqual(m._capture_stream(NS(num_tokens=size)), size)
                p.capture_calls += n
        self.assertEqual(counts, {"8": 5, "4": 0, "2": 2, "1": 6})
        self.assertNotIn("_capture_stream", vars(m))
        with self.assertRaises(RuntimeError):
            with g.recordings(p):
                m._capture_stream(NS(num_tokens=2))
                m._capture_stream(NS(num_tokens=2))
        self.assertNotIn("_capture_stream", vars(m))

    def test_cursor_visits_every_registered_site(self):
        m = torch.nn.ModuleList(torch.nn.Identity() for _ in range(517))
        state = NS(sites=sites.discover(NS(get_model=lambda: m)))
        cursor, items = "", []
        while cursor is not None:
            page = worker.Participant.describe(state, "model.", cursor)
            self.assertLessEqual(len(page["sites"]), 200)
            items.extend(page["sites"])
            cursor = page["next_after"]
        self.assertEqual(items, sorted(state.sites))

"""Graph retirement must release programs even on a partial failure."""
from unittest import TestCase
from unittest.mock import patch

from vllm_ascend_hotreload.live import graph


class Retirement(TestCase):
    def test_empty_weakrefs_still_checked_before_renewal(self):
        for compact in (False, True):
            with patch.object(graph.gc, "collect") as sweep:
                calls = []
                evidence = graph._retire_graphs([lambda: calls.append(1)], compact=compact)
                self.assertEqual(calls, [1, 1])
                self.assertEqual(evidence["full_gc"], not compact)
                sweep.assert_called_once_with(*(0,) if compact else ())

    def test_partial_release_forces_full_collection_and_refuses_survivors(self):
        holder = [object()]
        with patch.object(graph.gc, "collect") as sweep:
            with self.assertRaisesRegex(RuntimeError, "still referenced"):
                graph._retire_graphs([lambda: None, lambda: holder[0]], compact=True)
            sweep.assert_called_once_with()
        with patch.object(graph.gc, "collect", side_effect=holder.clear):
            evidence = graph._retire_graphs([lambda: holder[0] if holder else None], compact=True)
            self.assertTrue(evidence["full_gc"])
            self.assertEqual(evidence["graphs_pending"], 1)

"""Several edited model definitions must be prepared before the first graph is captured."""

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.live import approved, packages
from vllm_ascend_hotreload.live.family import family_site
from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed.source import analyze_all, find_targets
from vllm_ascend_hotreload.managed.source_plan import resolve


class Layer:
    def forward(self, value):
        return value + 2


class Parent:
    def __init__(self):
        self.layers = [Layer(), Layer()]

    def forward(self, value):
        return self.layers[0].forward(value) + self.layers[1].forward(value)


class ForwardGroup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Parent()
        self.sites = {"model.forward": Target(self.model, "forward", True)}
        for i, layer in enumerate(self.model.layers):
            self.sites[f"model.layer.{i}.forward"] = Target(layer, "forward", True)
        before = inspect.getsource(Layer) + "\n\n" + inspect.getsource(Parent)
        after = before.replace("value + 2", "value + 3").replace(" + self.layers", " - self.layers")
        filename = __name__.replace(".", "/") + ".py"
        edits = analyze_all(filename, before, after)
        self.signed = []

        def publish(edit, site):
            data = edit.payload(site)
            approved._check_entry("python", data)
            self.signed.append((site, data))
            return "a" * 64

        async def lookup(msg):
            return {"code": "OK", "matches": find_targets(self.sites, msg["identity"], None)}

        root = Path.cwd()
        workspace = NS(root=root, base="b" * 40, publish=publish, scan_many=lambda *_: (edits, 1))
        self.result = await resolve(workspace, {"worktree": str(root), "file": filename,
                                                "all_matches": True}, 0, lookup)
        self.assertEqual(len(self.signed), 1)
        spec = self.result["spec"]
        self.plan = NS(spec=lambda: spec, targets=tuple(spec["targets"]), site=spec["site"],
                       kind=spec["kind"], variant=spec["variant"])
        self.mod = NS()
        exec(self.signed[0][1], vars(self.mod))

    def build(self):
        with patch.dict(sys.modules, {"torch": NS(npu=NS(is_current_stream_capturing=lambda: True))}), \
                patch.object(packages.approved, "resolve", return_value=NS(digest=self.plan.variant)), \
                patch.object(packages, "_module", return_value=self.mod):
            return packages.build_family(self.plan, self.sites)

    def test_single_install_and_reverse_restore(self):
        self.assertEqual(self.result["source"]["definitions"], 2)
        self.assertEqual(self.plan.site, family_site(sorted(self.sites)))
        binding = self.build()
        self.assertEqual(self.model.forward(4), 12)
        binding.install()
        callback = self.model.forward
        self.assertEqual(callback(4), 0)
        self.assertEqual(binding.stats()["member_captures"], [1, 1, 1])
        binding.restore()
        self.assertEqual(self.model.forward(4), 12)
        self.assertEqual(callback(4), 12)

    def test_added_receiver_refuses_before_first_binding(self):
        self.sites["model.layer.2.forward"] = Target(Layer(), "forward", True)
        with self.assertRaisesRegex(ValueError, "changed since planning"):
            self.build()
        self.assertNotIn("forward", vars(self.model))
        self.assertEqual(self.model.forward(2), 8)

    def test_stale_or_duplicate_signed_map_refused(self):
        layer, parent = self.mod.__rsi_methods__
        for mapping in ((parent, parent), (layer,), ((parent[0], layer[1]), parent), (layer, parent, layer)):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.mod.__rsi_methods__ = mapping
                self.build()
        self.assertNotIn("forward", vars(self.model))

"""Planner and signed dispatch evidence for direct and dimension-limited JIT tiles."""
from copy import deepcopy
import unittest

from tests import test_joint_revision as cases
from tests import test_restart_transactions as fixture
from vllm_ascend_hotreload.live.branch_calls import skipped_on_all, unselected
from vllm_ascend_hotreload.managed.changes import verified_parameters
from vllm_ascend_hotreload.managed.quick import compact
from vllm_ascend_hotreload.managed.restart import NeedsRebuild
from vllm_ascend_hotreload.managed.restart_reference import verified


SOURCE = """import triton
_ROW_TILE = 8
_MAX_TILE = 512

@triton.jit
def merge(x, WIDTH, BLOCK_M, BLOCK_N):
    x[0] += BLOCK_M + BLOCK_N

class Layer:
    def forward(self, x):
        width = x[1]
        block_m = _ROW_TILE
        block_n = min(_MAX_TILE, triton.next_power_of_2(width))
        merge[(triton.cdiv(width, block_n),)](x, width, block_m, block_n)
        return x[0]
"""
NEW = SOURCE.replace("512", "256").replace("8", "4")
KEY = cases.NAME + ".merge"


class LaunchTiles(unittest.TestCase):
    install = cases.Revision.install
    plan = cases.Revision.plan
    build = cases.Revision.build

    def setUp(self):
        cases.Revision.setUp(self)
        self.triton.cdiv = lambda n, d: (n + d - 1) // d
        self.triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()

    def test_changed_positional_tile_and_kernel_name_rollback(self):
        self.install(SOURCE)
        old = self.module.merge
        candidate = self.build(NEW.replace("merge", "fused"), capture=True)
        self.assertEqual(self.alias([0, 4096]), 520)
        candidate.install()
        self.capture = True
        self.assertEqual(self.alias([0, 4096]), 260)
        self.assertEqual(self.alias([0, 63]), 68)
        item = candidate.stats()["joint"]
        key = cases.NAME + ".fused"
        self.assertEqual(item["launches"], {key: 2})
        self.assertEqual(item["captures"], {key: 2})
        self.assertEqual(item["parameter_misses"], 0)
        self.assertEqual(item["parameters"][key],
                         {"BLOCK_M": 4, "BLOCK_N": {"size": 4096, "value": 256, "changed": True}})
        self.assertTrue(verified_parameters(self.source["parameters"], item["parameters"]))
        self.assertFalse(unselected(item))
        candidate.seal()
        self.assertNotIn("run", vars(self.module.fused))
        candidate.restore()
        self.assertIs(self.module.merge, old)
        self.assertFalse(hasattr(self.module, "fused"))
        self.assertEqual(self.alias([0, 4096]), 520)

    def test_below_both_limits_is_partial_coverage(self):
        self.install(SOURCE)
        candidate = self.build(SOURCE.replace("512", "256"))
        candidate.install()
        self.assertEqual(self.alias([0, 175]), 264)
        stats = candidate.stats()
        item = stats["joint"]
        self.assertEqual(item["launches"][KEY], 1)
        self.assertEqual(item["parameter_misses"], 0)
        self.assertTrue(verified_parameters(self.source["parameters"], item["parameters"]))
        self.assertEqual(skipped_on_all([{"active": {"stats": stats}}]), [KEY + "@tile.BLOCK_N"])
        for field, value in (("size", 300), ("value", 512), ("changed", True), ("changed", 0)):
            forged = deepcopy(item["parameters"])
            forged[KEY]["BLOCK_N"][field] = value
            self.assertFalse(verified_parameters(self.source["parameters"], forged), field)
        self.assertEqual(self.alias([0, 513]), 264)
        self.assertFalse(unselected(candidate.stats()["joint"]))
        self.assertEqual(item["parameters"][KEY]["BLOCK_N"]["size"], 175)
        candidate.restore()

    def test_repeated_change_uses_published_cap(self):
        self.install(SOURCE)
        parent = self.build(SOURCE.replace("512", "128"))
        parent.install()
        self.assertEqual(self.alias([0, 191]), 136)
        parent.seal()
        candidate = self.build(SOURCE.replace("512", "256"), prior=parent)
        self.assertEqual(self.source["parameters"][KEY]["BLOCK_N"]["previous"], 128)
        candidate.install()
        self.assertEqual(self.alias([0, 191]), 264)
        self.assertFalse(unselected(candidate.stats()["joint"]))
        candidate.restore()
        self.assertEqual(self.alias([0, 191]), 136)
        parent.restore()

    def test_an_incorrect_launch_stays_a_miss(self):
        self.install(SOURCE)
        candidate = self.build(NEW)
        candidate.install()
        self.assertFalse(candidate.stats()["joint"]["parameters"])
        self.alias([0, 21])
        # Calls with stale or invented tiles cannot hide behind a good launch.
        for m, n in ((8, 256), (4, 512), (4, True), (4, 128)):
            self.module.merge[(1,)]([0], 900, m, n)
        self.assertEqual(self.alias([0, 900]), 260)
        self.assertEqual(candidate.stats()["joint"]["parameter_misses"], 4)
        candidate.restore()

    def test_keyword_tile_with_lower_bound(self):
        text = SOURCE.replace("min(_MAX_TILE, triton.next_power_of_2(width))",
                              "min(triton.next_power_of_2(max(width, 2)), _MAX_TILE)")
        text = text.replace("(x, width, block_m, block_n)", "(x, WIDTH=width, BLOCK_M=block_m, BLOCK_N=block_n)")
        self.install(text)
        candidate = self.build(text.replace("512", "16"))
        candidate.install()
        self.assertEqual(self.alias([0, 1]), 10)
        self.assertEqual(candidate.stats()["joint"]["parameters"][KEY]["BLOCK_N"]["value"], 2)
        self.assertEqual(self.alias([0, 41]), 24)
        self.assertFalse(unselected(candidate.stats()["joint"]))
        self.assertEqual(candidate.stats()["joint"]["parameter_misses"], 0)
        candidate.restore()

    def test_ambiguous_source_or_dynamic_binding_is_refused(self):
        self.install(SOURCE)
        for changed in (NEW.replace("width, block_m", "x[1], block_m"),
                        NEW.replace("width, block_m", "width, *[block_m]"),
                        NEW.replace("next_power_of_2(width)", "next_power_of_2(width + 1)"),
                        NEW.replace("        merge[", "        other(block_n)\n        merge["),
                        NEW.replace("        merge[", "        block_n = 64\n        merge[")):
            with self.subTest(changed=changed), self.assertRaises(NeedsRebuild):
                self.plan(changed)


class ManagedTiles(unittest.IsolatedAsyncioTestCase):
    setUp = fixture.RestartTransactions.setUp
    create = fixture.RestartTransactions.create
    deploy = fixture.RestartTransactions.deploy
    deploy_jit = fixture.RestartTransactions.deploy_jit
    assert_clean = fixture.RestartTransactions.assert_clean

    async def test_signed_trial_reports_partial_and_rejects_forged_cap_effect(self):
        header = b"""import triton
_CAP = 512
@triton.jit
def launch(x, WIDTH, BLOCK):
    x[0] += BLOCK - BLOCK
"""
        startup = header + fixture.BEFORE.replace(b"return torch.tensor([1.0, 2.0, 3.0])",
            b"""x = torch.tensor([1.0, 2.0, 3.0])
        width = 180
        block = min(_CAP, triton.next_power_of_2(width))
        launch[(1,)](x, width, block)
        return x""")
        service = self.deploy_jit(startup)
        self.modules[0].triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        msg = {"worktree": str(self.repo), "auto_resolve": True}
        for size, changed in ((256, False), (128, True)):
            self.file.write_bytes(startup.replace(b"512", str(size).encode()))
            result = await service.handle({**msg, "action": "trial", "request_id": f"trial-{size}"})
            self.assertEqual(result["code"], "TRIAL_RESTORED", str(result)[:1800])
            engine = result["evidence"]
            self.assertTrue(verified(engine, result["plan"], "trial"))
            summary = compact(result)
            key = fixture.NAME + ".launch"
            self.assertEqual(summary.get("unexercised", []), [] if changed else [key + "@tile.BLOCK"])
            if not changed:
                self.assertEqual(summary["workload_coverage"], "PARTIAL")
            self.assertEqual(len(summary["coverage"]["parameters"]), 2)
            for row in summary["coverage"]["parameters"]:
                self.assertEqual(row[key]["BLOCK"], {"size": 180, "changed": changed, "value": size})
            bad = deepcopy(engine)
            bad["workers"][0]["active"]["stats"]["joint"]["parameters"][key]["BLOCK"]["changed"] = not changed
            self.assertFalse(verified(bad, result["plan"], "trial"))
            self.assert_clean()

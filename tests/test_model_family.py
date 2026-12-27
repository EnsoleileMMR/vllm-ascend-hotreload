"""Scope, resource conflicts and authorization are independent of a live NPU."""
from types import SimpleNamespace as NS
import unittest

from vllm_ascend_hotreload.live.family import family_site, validate_family
from vllm_ascend_hotreload.managed import cli, desired
from vllm_ascend_hotreload.managed.planner import Rejected


def sites(n):
    return sorted(f"model.model.layers.{i}.mlp.forward" for i in range(n))


def spec(n):
    targets = sites(n)
    return dict(kind="python", site=family_site(targets), variant="a" * 64, targets=targets)


class ModelScope(unittest.TestCase):
    def test_cli_requires_explicit_worktree_and_unique_scope(self):
        for command in ("plan", "trial", "apply"):
            args = ["--target", "dev", command, "--all-matches"]
            self.assertIs(cli.message(cli.parse(args + ["--worktree", "."]))["all_matches"], True)
            for rest in (["--kind", "python", "--site", "model.forward", "--variant", "observe"],
                         ["--worktree", ".", "--site", "model.forward"]):
                with self.assertRaisesRegex(ValueError, "all-matches"):
                    cli.message(cli.parse(args + rest))

    def test_signed_scope_cannot_be_widened_or_reordered(self):
        change = spec(48)
        validate_family(change)
        for wrong in (sites(2), sites(47), sites(49), None, [1], [], ["runner.sample", "model.forward"],
                      sites(48)[::-1], sites(48) + [sites(48)[0]], ["model.a.forward", "model..forward"]):
            with self.assertRaises(ValueError):
                validate_family(dict(change, targets=wrong))
        for wrong in ({"variant": "observe"}, {"kind": "triton"}, {"kind": "native"},
                      {"site": "model.forward"}, {"unexpected": True}):
            with self.assertRaises(ValueError):
                validate_family(dict(change, **wrong))
        validate_family(spec(128))
        with self.assertRaises(ValueError):
            spec(129)
        with self.assertRaisesRegex(ValueError, "8 KiB"):
            family_site(sorted("model." + "z" * 128 + str(i) + ".forward" for i in range(80)))

    def test_state_round_trip_checks_same_group_and_noop(self):
        change = spec(64)
        deployed = {"publications": [{"spec": change}]}
        view = desired.view(deployed)
        self.assertEqual(desired.diff(view, {}), change)
        self.assertIsNone(desired.diff(view, deployed))
        view["code"][0]["targets"] = sites(63)
        with self.assertRaises(Rejected):
            desired.diff(view, deployed)

    def test_earlier_member_or_group_owns_all_underlying_slots(self):
        from vllm_ascend_hotreload.live.batch import check_slots
        from vllm_ascend_hotreload.live.transaction import Refused
        one = dict(kind="python", site=sites(2)[0], variant="observe")
        for prior, next_spec in [(one, spec(3)), (spec(3), one), (spec(3), spec(6))]:
            with self.assertRaisesRegex(Refused, "already published"):
                check_slots(NS(history=[("prior", prior)]), next_spec)
        with self.assertRaisesRegex(Refused, "only be changed once"):
            check_slots(NS(history=[]), {"kind": "batch", "changes": [spec(3), one]})
        check_slots(NS(history=[("prior", spec(3))]), dict(one, site="runner.sample"))

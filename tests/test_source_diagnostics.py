"""A nearby class or a different baseline never authorizes a change."""
import inspect
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from vllm_ascend_hotreload.live.sites import Target
from vllm_ascend_hotreload.managed.source import analyze, joined_targets, lookup_targets, worker_targets
from vllm_ascend_hotreload.managed.source_plan import resolve


class Original:
    def forward(self, x):
        return x + 1


class Specialized(Original):
    def forward(self, x):
        return super().forward(x) + 1


def edit():
    src = inspect.getsource(Original)
    return analyze(__name__.replace(".", "/") + ".py", src, src.replace("+ 1", "+ 2"))


class Diagnostics(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sites = {"model.forward": Target(Specialized(), "forward", True)}
        self.edit = edit()

    def test_mro_override_is_reported_but_never_selected(self):
        row = lookup_targets(self.sites, self.edit.identity(), None)
        self.assertEqual(row["matches"], [])
        hint, = row["diagnostics"]
        self.assertEqual(hint["reason"], "OVERRIDDEN_METHOD")
        self.assertEqual(hint["qualname"], "Specialized.forward")
        self.assertEqual(hint["module"], __name__)
        self.assertNotIn("source_path", hint)
        self.assertNotIn(str(Path.cwd()), str(row))

    def test_stale_edit_and_unrelated_class_are_distinct(self):
        sites = {"model.forward": Target(Original(), "forward", True)}
        valid = lookup_targets(sites, self.edit.identity(), None)
        self.assertEqual(valid, {"matches": ["model.forward"]})
        stale = lookup_targets(sites, dict(self.edit.identity(), before="0" * 64), None)
        self.assertEqual(stale["diagnostics"][0]["reason"], "BASELINE_NOT_VERIFIED")
        other = lookup_targets(sites, dict(self.edit.identity(), module="unrelated"), None)
        self.assertEqual(other, {"matches": []})

    def test_relative_path_must_match_running_code(self):
        class Example:
            pass
        scope = {"__name__": "vllm_ascend.models.fixture"}
        body = "def forward(self, x): return x"
        for path in ("/installed/vllm_ascend/models/fixture.py", "/private/fixture.py"):
            exec(compile(body, path, "exec"), scope)
            Example.forward = scope["forward"]
            got = Target(Example(), "forward", True).describe()
            self.assertNotIn("/private", str(got))
            if path.startswith("/installed"):
                self.assertEqual(got["source_path"], "vllm_ascend/models/fixture.py")
            else:
                self.assertNotIn("source_path", got)

    async def test_no_partial_publication_or_single_rank_advice(self):
        row = lookup_targets(self.sites, self.edit.identity(), None)
        missing = {"matches": []}
        self.assertNotIn("diagnostics", worker_targets([row, missing]))
        self.assertEqual(worker_targets([row, {"matches": ["x"]}])["code"], "OWNER_MISMATCH")
        api = {"matches": ["api.assign"]}
        group = worker_targets([row, row])
        self.assertNotIn("diagnostics", joined_targets(api, group))
        work = NS(root=Path.cwd(), base="a" * 40, scan=lambda _: self.edit, publish=Mock())

        async def lookup(_):
            return joined_targets(missing, group)

        result = await resolve(work, {"worktree": str(work.root)}, 0, lookup)
        self.assertEqual(result["code"], "NO_LIVE_TARGET")
        self.assertEqual(result["diagnostics"], row["diagnostics"])
        work.publish.assert_not_called()

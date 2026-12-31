"""Agent-facing V3 answers over CPU TP2 and sealed observations. No accelerator required."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from . import test_atomic_v3 as fixture
from vllm_ascend_hotreload.atomic import answers, cli, planning, protocol, readonly
from vllm_ascend_hotreload.tools import Verifier


def pair(size, fields=("GROUP_DIM",), *, ranks=(0, 1), source="direct"):
    events = []
    for rank in ranks:
        launch = dict(site="combine:8", grid=[9, 4, 2048//size], path="jit_run", capture=source == "capture",
                      count=80, parameters={"GROUP_DIM": 2048, "BLOCK_SIZE": size}, binary=str(size))
        events.append(dict(check="triton.params", role="worker", rank=rank, pid=57+rank,
                           object="kernel", source=source, launches=[launch], result="MATCH", count=80))
    return dict(instance="a", request_id="req", evidence_id=str(size), tested="v", tx_id="tx",
                complete=True, missing=[], input_digest="fixed", selectors=dict(parameters=list(fields)),
                observations=events, facts=[dict(rank=0), dict(rank=1)])


def compare(a, b, **kw):
    store = {x["evidence_id"]: NS(read=lambda x=x: deepcopy(x)) for x in (a, b)}
    c = NS(instance="a", quarantined=True, active_digest="base", _atomic=NS(
        observations=NS(reports=store), slot=None))
    return readonly.recorded(c, dict(evidence_id=a["evidence_id"], compare_to=b["evidence_id"], **kw))


class AgentAnswers(TestCase):
    def test_pair_fixed_real_signals_and_legacy(self):
        a, b = pair(512), pair(2048)
        out = compare(a, b)
        self.assertEqual([r["result"] for r in out["comparison"]["rows"]], ["DIFFERENT"]*2)
        row, = out["answers"]
        self.assertEqual((row["field"], row["comparison"], row["measured"]), ("GROUP_DIM", "MATCH", 2))
        self.assertEqual(row["reference"], row["actual"])
        self.assertEqual(set(row["context_changed"]), {"grid", "binary", "other_parameters"})
        missing, = compare(a, b, parameters=["BLOCK_SIZE"])["answers"]
        self.assertEqual(missing["reason"], "FIELD_NOT_RECORDED")
        a["selectors"]["parameters"].append("BLOCK_SIZE")
        self.assertTrue(all(r["comparison"] == "NOT_COMPARABLE" for r in compare(a, b)["answers"]))
        same, = compare(a, b, parameters=["GROUP_DIM"], ranks=[1])["answers"]
        self.assertEqual((same["ranks"], same["comparison"]), ([1], "MATCH"))
        b["selectors"]["parameters"].append("BLOCK_SIZE")
        changed, = compare(a, b, parameters=["BLOCK_SIZE"])["answers"]
        self.assertEqual((changed["comparison"], changed["actual"], changed["reference"]),
                         ("DIFFERENT", 512, 2048))

    def test_gap_swap_route_capture_and_late_variant(self):
        a, b = pair(512), pair(2048)
        for mutation in (dict(pid=81), dict(result="NOT_HIT"), dict(launches=[])):
            other = deepcopy(b)
            other["observations"][0].update(mutation)
            self.assertEqual(compare(a, other)["answers"][0]["comparison"], "NOT_COMPARABLE")
        self.assertEqual(compare(a, pair(2048, ranks=(1,)))["answers"][0]["measured"], 1)
        b["observations"][0]["launches"] *= 9
        b["observations"][0]["launches"].append(dict(b["observations"][0]["launches"][0],
                                                       parameters={"GROUP_DIM": 32}))
        self.assertEqual(compare(a, b)["answers"][0]["reason"], "AMBIGUOUS_VARIANTS")
        ca, cb = (pair(n, ["capture.GROUP_DIM"], source="capture") for n in (512, 2048))
        row, = compare(ca, cb, parameters=["capture.GROUP_DIM"])["answers"]
        self.assertEqual(row["comparison"], "MATCH")
        self.assertEqual(compare(ca, cb, parameters=["GROUP_DIM"])["answers"][0]["comparison"], "NOT_COMPARABLE")
        cb["observations"][1]["recorded_fields"] = ["BLOCK_SIZE"]
        self.assertEqual(compare(ca, cb)["answers"][0]["reason"], "FIELD_NOT_RECORDED")

    def test_compile_option_and_typed_argument(self):
        a, b = pair(512, ["num_warps"]), pair(2048, ["num_warps"])
        for doc, option in [(a, 4), (b, 8)]:
            for r in doc["observations"]:
                e = r["launches"][0]
                e["parameters"]["num_warps"] = 8
                e["compiled_options"] = {"num_warps": option}
        row, = compare(a, b)["answers"]
        self.assertEqual((row["actual"], row["actual_compiled"], row["comparison"]), (8, 4, "DIFFERENT"))
        for doc in a, b:
            for r in doc["observations"]:
                r["launches"][0].update(path="compiled_cache", compiled_options={})
        self.assertEqual(compare(a, b)["answers"][0]["comparison"], "NOT_COMPARABLE")

    def test_graph_known_miss_missing_rank_and_mismatch(self):
        rows = [dict(check="graph.replay", rank=i, descriptor="8", result="NOT_HIT",
                     observed_descriptors=["1"]) for i in (0, 1)]
        def project(values):
            return answers.project(values, dict(graph=["replay"]), [0, 1])[0]
        self.assertEqual(project(rows)["hit"], "NOT_HIT")
        self.assertEqual(project(rows[:1])["hit"], "UNKNOWN")
        rows[0]["result"] = "HIT"
        self.assertEqual(project(rows)["hit"], "PARTIAL_HIT")
        rows[1]["result"] = "GRAPH_MISMATCH"
        result = project(rows)
        self.assertEqual((result["hit"], result["measured"], result["hits"]), ("UNKNOWN", 1, 1))
        self.assertEqual(result["gaps"][0]["rank"], 1)

    def test_wire_options(self):
        op, data = cli.parse("--protocol 3 verify --recorded --evidence-id a --compare-to b --parameters X,grid".split())
        protocol.validate(op, data)
        self.assertEqual(data["parameters"], ["X", "grid"])
        for key in ("compare_to", "view_version"):
            with self.assertRaises(protocol.Invalid):
                protocol.validate(op, {k: v for k, v in data.items() if k != key})
        with self.assertRaises(protocol.Invalid):
            protocol.validate("collect", dict(request_id="r", selection=dict(binding=True), view_version=1, reuse=True))

    def test_workspace_per_path_no_snapshot_held(self):
        book = planning.Book()
        def record(files):
            return {"plan": {"source": {"files": files}}}
        book.current = record([dict(path=k, base="b", target="x") for k in "abc"])
        book.parent = record([dict(path="b", base="b", target="y")])
        self.assertFalse(planning.rolled_back(book, 2)["checked"])
        files = {k: dict(target=v) for k, v in {"a":"x", "b":"y", "c":"new"}.items()}
        out = planning._workspace(book, dict(revision=2), files)
        self.assertEqual([i["status"] for i in out["workspace"]["paths"]],
                         ["REAPPLY_RISK", "ALIGNED", "EDITED_SINCE"])
        self.assertFalse(planning._workspace(book, dict(revision=3), files))


class Restoration(IsolatedAsyncioTestCase):
    create = fixture.Atomic.create
    deploy = fixture.Atomic.deploy
    setUp = fixture.Atomic.setUp
    source = fixture.Atomic.source
    body = fixture.Atomic.body
    scheduler_case = fixture.Atomic.scheduler_case
    assert_clean = fixture.Atomic.assert_clean
    close_slot = fixture.Atomic.close_slot
    serve = fixture.Atomic.serve
    call = fixture.Atomic.call
    stage = fixture.Atomic.stage
    plan = fixture.Atomic.plan

    async def cycle(self, shapes):
        self.serve(shapes)
        v = Verifier("dev", owner="a"*32, protocol=3)
        orig = self.file.read_bytes()
        b = await v.baseline(inputs=self.inputs)
        key = b["baseline_id"]
        await self.stage()
        q = dict(inputs=self.inputs, baseline_id=key, output="tokens")
        seen = await v.collect(tx_id=self.tx, **q)
        commit = await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual(commit["verification"]["evidence_index"][0]["evidence_id"], seen["evidence_id"])
        self.assertEqual((await self.call("rollback.preflight", "PREFLIGHT"))["observable"]["capture_requires_arm"],
                         bool(shapes))
        edit = self.file.read_bytes()
        undo = await self.call("rollback.execute", "ROLLED_BACK")
        self.assertFalse(undo["workspace"]["checked"])
        self.assertEqual(self.file.read_bytes(), edit)
        diff = await self.call("diff", "DIFF_READY")
        self.assertEqual(diff["workspace"]["paths"][0]["status"], "REAPPLY_RISK")
        self.file.write_bytes(orig)
        self.assertEqual((await self.call("diff", "NO_CHANGE"))["workspace"]["paths"][0]["status"], "ALIGNED")
        start = self.client.calls["generate"]
        self.assertEqual((await v.collect(**q))["code"], "STALE_EVIDENCE")
        actual = await v.collect(**q, reuse=True)
        self.assertEqual(actual["code"], "OBSERVED", str(actual)[:460])
        self.assertEqual(actual["reference"]["receipt_id"], undo["receipt_id"])
        self.assertEqual(actual["reference"]["kind"], "restored_parent")
        self.assertEqual(actual["answers"][0]["comparison"], "MATCH")
        self.assertEqual(self.client.calls["generate"], start+sum(len(w["prompts"]) for w in self.inputs["waves"]))
        self.assertTrue(actual["cleanup"]["confirmed"])
        self.assertTrue(self.gate.open)
        self.assertEqual((await v.last())["report"]["answers"], actual["answers"])
        self.assertEqual((await v.recorded(actual["evidence_id"]))["answers"], actual["answers"])
        with patch("vllm_ascend_hotreload.live.transaction._drain", side_effect=AssertionError("unexpected fence")):
            with patch.dict(self.control._atomic.facts[0], pid=-1):
                self.assertEqual((await v.collect(**q, reuse=True))["code"], "STALE_EVIDENCE")
            wrong = deepcopy(q)
            wrong["inputs"]["waves"][0]["count"] += 1
            self.assertEqual((await v.collect(**wrong, reuse=True))["code"], "STALE_EVIDENCE")
        await self.call("rollback.execute", "NO_HISTORY")
        self.assertTrue(self.gate.open)

    async def test_eager(self):
        await self.cycle(())

    async def test_graph(self):
        await self.cycle((1, 2))

    async def test_restored_reference_requires_exact_predecessor_and_live_evidence(self):
        self.serve()
        v = Verifier("dev", owner="a"*32, protocol=3)
        await self.stage(1)
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        parent = await v.baseline(inputs=self.inputs)
        key = parent["baseline_id"]
        await self.stage(2)
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        await self.call("rollback.execute", "ROLLED_BACK")
        query = dict(inputs=self.inputs, baseline_id=key, output="tokens", reuse=True)
        ok = await v.collect(**query)
        self.assertEqual(ok["code"], "OBSERVED", str(ok)[:420])
        self.assertEqual(ok["reference"]["restored_revision"], 3)
        self.assertEqual(ok["answers"][0]["comparison"], "MATCH")
        count = self.client.calls["generate"]
        with patch("vllm_ascend_hotreload.atomic.samples.layout", return_value="changed"):
            self.assertEqual((await v.collect(**query))["code"], "STALE_EVIDENCE")
        with patch("vllm_ascend_hotreload.verifier.reports.monotonic", return_value=float("inf")):
            self.assertEqual((await v.collect(**query))["code"], "STALE_EVIDENCE")
        self.assertTrue(self.gate.open)
        await self.stage(3)
        await self.call("commit", "COMMITTED", tx_id=self.tx)
        self.assertEqual((await v.collect(**query))["code"], "STALE_EVIDENCE")
        self.assertEqual(self.client.calls["generate"], count)

    async def test_hints_and_missing_entry_are_not_runtime_hits(self):
        self.serve()
        self.source(1)
        diff = await self.call("diff", "DIFF_READY")
        plan = await self.call("resolve", "PLANNED", diff_id=diff["diff_id"], hints=True)
        self.assertTrue(plan["coverage_hints"])
        self.assertEqual(plan["coverage_hints"][0]["scope"], "STATIC_ONLY")
        v = Verifier("dev", owner="a"*32, protocol=3)
        result = await v.collect(source="base", binding=True, objects=["unregistered.kernel"])
        self.assertEqual(result["answers"][0]["reason"], "NOT_MANAGED")
        self.assertEqual(self.client.calls["generate"], 0)

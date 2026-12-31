"""Small reproductions of Qwen TP2 observations. No device imports."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from tests.test_select_answers import compare, pair
from vllm_ascend_hotreload.atomic import (
    base, cli, diagnostics, graph_view, protocol, readonly, recovery, samples, views,
)
from vllm_ascend_hotreload.live import tx_metrics
from vllm_ascend_hotreload.managed.ipc import encode
from vllm_ascend_hotreload.verifier.adapters.triton import Launches


class Requested(TestCase):
    def test_requested_vs_raw_rows_and_missing_enrolment(self):
        a, b = (pair(i, ["BLOCK_SIZE", "grid"]) for i in (256, 1024))
        for doc in a, b:
            for r in doc["observations"]:
                r["launches"].append(dict(r["launches"][0], grid=[1, 4, 8], count=240))
        out = compare(a, b, parameters=["BLOCK_SIZE", "grid"])
        self.assertTrue(out["comparison"]["complete"])
        self.assertFalse(out["requested"]["complete"])
        self.assertEqual(out["requested"]["compared"], 2)
        self.assertEqual([r["rank"] for r in out["requested"]["missing"]], [0, 1])
        grid = next(r for r in out["answers"] if r["field"] == "grid")
        self.assertEqual(grid["reason"], "AMBIGUOUS_VARIANTS")
        self.assertEqual([r["count"] for r in grid["current_values"]["value_counts"]], [80, 240])
        self.assertTrue(compare(a, b, parameters=["BLOCK_SIZE"])["requested"]["complete"])
        missing = compare(a, a, parameters=["HAS_INJECTION"])["requested"]
        self.assertEqual((missing["expected"], missing["compared"]), (2, 0))
        self.assertEqual(missing["missing"][0]["reason"], "FIELD_NOT_RECORDED")
        b["observations"].append(dict(b["observations"][0], source="capture", descriptor="1"))
        out = compare(a, b, parameters=["BLOCK_SIZE"])
        self.assertFalse(out["comparison"]["complete"])
        self.assertTrue(out["requested"]["complete"])
        self.assertEqual(out["answers"][0]["comparison"], "DIFFERENT")

    def test_every_object_rank_descriptor_and_field(self):
        a = pair(128, ["capture.BLOCK_SIZE"], source="capture")
        for r in a["observations"]:
            r.update(descriptor="1")
        requested = compare(a, a, ranks=[0, 1], objects=["kernel", "other"], descriptors=["1", "2"],
                            parameters=["capture.BLOCK_SIZE", "capture.grid"])["requested"]
        self.assertEqual((requested["compared"], requested["expected"], requested["missing_count"]), (2, 16, 14))
        self.assertTrue(requested["truncated"])
        self.assertEqual(len(requested["missing"]), 8)
        out = compare(a, a, objects=["kernel"], parameters=["BLOCK_SIZE"])
        self.assertFalse(out["requested"]["complete"])
        self.assertEqual(out["requested"]["missing"][0]["source"], "direct")
        with self.assertRaises(protocol.Invalid):
            compare(a, a, objects=list(map(str, range(512))), ranks=list(range(8)),
                    parameters=list("ABCDE"))

    def test_boolean_positional_keyword_missing_and_integer(self):
        events = Launches()
        events.selected = ["FLAG", "X", "num_warps", "warmup"]
        kernel = NS(arg_names=("FLAG", "X"))
        for value in (False, 0, True, 1, False):
            events.record("k", kernel, (value,), dict(X=False, num_warps=True, warmup=False),
                          NS(hash="same"), False, caller="site")
        events.record("k", kernel, (False,), dict(warmup=True), NS(hash="same"), False, caller="site")
        entries = events.export()
        self.assertEqual(len(entries), 4)
        self.assertEqual([e["count"] for e in entries], [2, 1, 1, 1])
        self.assertIs(entries[0]["parameters"]["FLAG"], False)
        self.assertEqual(entries[0]["parameter_sources"], {"FLAG": "positional", "X": "keyword"})
        self.assertEqual(set(entries[0]["parameters"]), {"X", "FLAG"})
        row = dict(check="triton.params", rank=0, object="k", source="direct",
                   result="OBSERVED", launches=entries, count=5)
        selected = views.project(dict(selection=dict(parameters=["X", "FLAG", "UNKNOWN"])), [row])
        x, flag, unknown = selected["answers"]
        self.assertIs(x["actual"], False)
        self.assertNotIn("actual", flag)
        self.assertEqual(flag["distinct_values"], 4)
        self.assertEqual(unknown["measured"], 0)
        self.assertEqual(selected["requested"]["measured"], 2)
        a, b = pair(128, ["FLAG"]), pair(512, ["FLAG"])
        for doc, entry in ((a, entries[0]), (b, entries[1])):
            for r in doc["observations"]:
                r.update(launches=[entry])
        self.assertEqual(compare(a, b)["answers"][0]["comparison"], "DIFFERENT")
        events.record("k", kernel, (), dict(FLAG=False), NS(hash="h"), True, caller="capture")
        self.assertIs(events.export()[-1]["parameters"]["FLAG"], False)
        self.assertTrue(events.export()[-1]["capture"])

    def test_mixed_comparison_and_filter_gaps_are_counted_once(self):
        a = pair(256, ["BLOCK_SIZE", "arg.n"])
        for i in (0, 1):
            a["observations"].append(dict(check="python.execution", role="worker", rank=i, pid=57+i,
                source="direct", object="py", result="HIT", count=1, kind="python",
                arguments=dict(n=dict(result="OBSERVED", samples=[dict(value=1)]))))
        q = compare(a, a, objects=["py", "kernel"], parameters=["BLOCK_SIZE", "arg.n"])
        self.assertTrue(q["requested"]["complete"], q["answers"])
        self.assertEqual(q["requested"]["expected"], 4)
        q = compare(a, a, objects=["py", "kernel", "absent"], parameters=["BLOCK_SIZE", "arg.n"])
        self.assertEqual(q["requested"]["missing_count"], 4)
        q = compare(a, a, objects=["absent"], ranks=[1])
        self.assertEqual(q["requested"]["missing_count"], 1)
        q = compare(a, a, objects=["kernel"], ranks=[0, 1, 2])
        self.assertEqual(q["requested"]["missing_count"], 1)

    def test_measured_field_does_not_need_unrelated_installed_argument(self):
        a = pair(128, ["grid"])
        for r in a["observations"]:
            r.update(result="NOT_OBSERVED", expected_source="installation", intercepted=80)
        q = compare(a, a, parameters=["grid"])
        self.assertFalse(q["comparison"]["complete"])
        self.assertTrue(q["requested"]["complete"])
        a["observations"][0]["intercepted"] = 79
        self.assertFalse(compare(a, a, parameters=["grid"])["requested"]["complete"])


class ColdBinding(TestCase):
    def test_helper_is_not_just_a_string(self):
        import sys
        captured = []
        link = base.call_linker()

        class Jit:
            def run(self):
                captured.append(link(sys._getframe(1), "vllm.fixture.kernel", self))

            def __getitem__(self, grid):
                return self.run

        env = {"__name__": "vllm.fixture", "kernel": Jit()}
        exec("def launch():\n    kernel[1]()", env)
        env["launch"]()
        self.assertTrue(captured[0])
        exec("def launch():\n\n    kernel[1]()\n    kernel[2]()", env)
        env["launch"]()
        self.assertEqual(captured[1:], [None, None])

    def test_verified_link_and_falsifiers(self):
        a, b = pair(256, ["BLOCK_SIZE"]), pair(1024, ["BLOCK_SIZE"])
        for doc, cold in ((a, False), (b, True)):
            doc["tested"] = "base" if cold else "candidate"
            for r, fact in zip(doc["observations"], doc["facts"]):
                fact.update(pid=r["pid"], role="worker", storage="same", binding=doc["tested"],
                            epoch=int(cold), probe_active=False)
                r.update(kind="triton", digest=doc["tested"], epoch=fact["epoch"])
                if cold:
                    r.update(site="base", identity="live", origin="LIVE_BASE", patch_installed=False)
                else:
                    r.update(site="definitions."+"c"*64+"."+"f"*64, identity="new", cold_binding="live")
                r["launches"][0].update(warmup=False, caller_id="helper", symbol="kernel",
                                        site="combine:491" if cold else "combine:8")
        for current, reference in ((a, b), (b, a)):
            out = compare(current, reference, parameters=["BLOCK_SIZE"])
            self.assertEqual(out["answers"][0]["comparison"], "DIFFERENT")
            self.assertEqual(out["answers"][0]["paired_by"], "ENROLLED_COLD_BINDING")
            self.assertTrue(out["requested"]["complete"])
            self.assertEqual(out["observations"][0]["launches"][0]["site"],
                             current["observations"][0]["launches"][0]["site"])
        for patch_fact, patch_row, patch_event in [
            ({"storage": "other"}, {}, {}), ({}, {"identity": "other"}, {}), ({}, {"pid": 666}, {}),
            ({}, {}, {"warmup": True}), ({}, {}, {"path": "compiled_cache"}), ({}, {}, {"caller_id": None}),
            ({}, {}, {"caller_id": "another"}), ({}, {"origin": None}, {}), ({"probe_active": True}, {}, {}),
        ]:
            other = deepcopy(b)
            other["facts"][0].update(patch_fact)
            r = other["observations"][0]
            r.update(patch_row)
            r["launches"][0].update(patch_event)
            self.assertEqual(compare(a, other)["requested"]["compared"], 1)
        b["observations"][0]["launches"].append(dict(b["observations"][0]["launches"][0], site="combine:495"))
        self.assertEqual(compare(a, b)["requested"]["compared"], 1)


class History(TestCase):
    def test_only_an_explicit_no_data_contract_is_not_applicable(self):
        participant = dict(role="worker", stage="clean", rank=0, pid=77, graph_ready=True,
                           binding="base", probe_active=False)
        proof = dict(participants=[participant], managed_state_restored=True,
                     restored=True, cleanup_confirmed=True)
        saved = dict(code="ABORTED", published="base", integrity=proof)
        for checkpoint in ({}, {"checkpoint": False}, {"checkpoint": True}):
            proof.update(checkpoint)
            self.assertEqual(readonly._recovery(saved, ["state"])["state"]["result"], "NOT_RECORDED")
        proof["checkpoint"] = None
        self.assertEqual(readonly._recovery(saved, ["state"])["state"]["result"], "NOT_APPLICABLE")
        saved["transaction"] = dict(checkpoint_id="protected")
        self.assertEqual(readonly._recovery(saved, ["state"])["state"]["result"], "NOT_RECORDED")

    def test_replay_context_is_bound_to_one_rank_and_program(self):
        meta = dict(role="worker", epoch=1, pid=77, rank=0, descriptor="1", generation=5, program="x", terminal=2)
        link = dict(meta, check="graph.provenance", object="k", capture_window="w", binding="v", result="HIT")
        event = dict(meta, check="graph.replay", dispatch=2, result="HIT", source="replay", attribution="GRAPH_ONLY")
        doc = dict(tested="v", evidence_id="e", observations=[link, event])
        ctx, = graph_view.replay_context(doc, [link])
        self.assertEqual(ctx["attribution"], "GRAPH_ONLY")
        self.assertNotIn("object", ctx)
        for field in (*meta, "dispatch", "attribution"):
            doc["observations"] = [link, dict(event, **{field: None})]
            self.assertFalse(graph_view.replay_context(doc, [link]))
        doc["observations"] = [link, event, event]
        self.assertFalse(graph_view.replay_context(doc, [link]))

    def test_retention_reason_and_read_only_compact(self):
        book = samples.Store()
        c = NS(instance="a", quarantined=True, active_digest="base", light_archive=NS(recent=None),
               _atomic=NS(observations=book, slot=None))
        book.report_limit = 2
        for n in (128, 256, 512):
            book.save(c, pair(n))
        absent = readonly.recorded(c, dict(evidence_id="512", compare_to="128"))
        self.assertEqual((absent["reason"], absent["unavailable_side"]), ("EVICTED", "reference"))
        self.assertEqual(absent["retention"]["evicted_by"], "REPORT_LIMIT")
        op, opts = cli.parse("--protocol 3 verify --recorded --compact --evidence-id 512 --compare-to 256".split())
        protocol.validate(op, opts)
        out = readonly.recorded(c, opts)
        self.assertTrue(out["requested"]["complete"])
        self.assertNotIn("rows", out["comparison"])
        self.assertNotIn("observations", out)
        self.assertEqual(out["record"]["authority"], "AUDIT_ONLY")
        with self.assertRaises(protocol.Invalid):
            protocol.validate(op, dict(opts, detail=True))
        self.assertEqual(list(book.reports), ["256", "512"])
        book.byte_limit = 1
        book.report_limit = 3
        book.save(c, pair(1024))
        self.assertEqual(book.retention("512")["evicted_by"], "BYTE_LIMIT")
        self.assertEqual(readonly.recorded(c, dict(evidence_id="bad"))["reason"], "UNKNOWN_OR_EXPIRED")

    def test_rollback_scope_excludes_unrelated_registrations(self):
        active = dict(digest="new", stats=dict(joint=dict(launches={"k": 0}, helpers={"fn": 1},
                                                         expected_parameters={"k": {"BLOCK": 256}})))
        built = [dict(active=active, rank=i, pid=21+i, lineage=["new"],
                      recovery_parameters={"k": {"BLOCK": 1024}}) for i in range(2)]
        info = dict(published="new", parent_id="base", spec=dict(targets=["x"]),
                    participants=[dict(pid=21+i, rank=i, binding="base") for i in range(2)])
        impact = recovery.impact(info, built)
        self.assertEqual(impact["affected_objects"], ["fn", "k", "x"])
        self.assertEqual(impact["parameter_changes"][0]["parent"], 1024)
        self.assertEqual(impact["parameter_source"], "DECLARATION")
        for mismatch in [dict(active=None), dict(pid=21), dict(lineage=["old", "new"]),
                         dict(recovery_parameters={}), dict(recovery_parameters=None),
                         dict(recovery_parameters={"k": {"BLOCK": 512}})]:
            rows = [built[0], dict(built[1], **mismatch)]
            self.assertFalse(recovery.impact(info, rows)["scope_complete"])
        check = dict(info, **impact, revision=3, publication_id="p", point_id="r")
        current = dict(tx_id="p", plan=dict(spec=info["spec"]))
        answer = dict(transaction=dict(code="ROLLED_BACK", prior_version="new", version="base",
                                       expected_revision=3, before=info["participants"]))
        self.assertTrue(recovery.released(check, current, answer)["scope_complete"])
        for mutation in [dict(parent_id="unrelated"), dict(published="old"), dict(revision=4),
                         dict(publication_id="x"), dict(ranks=[0]), dict(spec={})]:
            self.assertFalse(recovery.released(dict(check, **mutation), current, answer)["scope_complete"])
        del check["parameter_changes"]
        self.assertFalse(recovery.released(check, current, answer)["scope_complete"])

    def test_preflight_reads_live_parent_not_original_or_workspace(self):
        joint = NS(launches=["k"], recipe={"original_parameters": {"k": {"BLOCK": 1024}},
                                           "parameters": {"k": {"BLOCK": 128}}},
                   prior=NS(recipe={"parameters": {"k": {"BLOCK": 256}}}))
        owner = NS(active=NS(joint=joint), layers=[object()])
        self.assertEqual(recovery.sources(owner)["recovery_parameters"]["k"]["BLOCK"], 256)
        joint.prior = None
        owner.layers = []
        self.assertEqual(recovery.sources(owner)["recovery_parameters"]["k"]["BLOCK"], 1024)


class Diagnostics(TestCase):
    def test_budget_preserves_waves_and_cli_can_read_two(self):
        wave = dict(prompts=[[1234]*2048], count=2)
        value = dict(schema="hr.input/2", sampling=dict(temperature=0, ignore_eos=True), waves=[wave]*3)
        with self.assertRaises(protocol.Invalid) as caught:
            protocol.inputs(value)
        error = caught.exception
        self.assertEqual(error.code, "INVALID_INPUT")
        self.assertEqual(error.budget["encoded_bytes"], len(encode(value)))
        self.assertEqual(error.budget["max_bytes"], 22528)
        self.assertEqual(error.budget["wave_ranges"], [[0, 2], [2, 3]])
        with TemporaryDirectory() as root:
            path = Path(root)/"input.json"
            args = ["--protocol", "3", "verify", "--input", str(path), "--output", "tokens"]
            path.write_bytes(encode(value))
            with self.assertRaises(diagnostics.InputBudget):
                cli.parse(args)
            path.write_bytes(encode(dict(value, waves=[wave]*2)))
            self.assertEqual(len(cli.parse(args)[1]["inputs"]["waves"]), 2)
        with self.assertRaises(diagnostics.InputBudget) as bad:
            protocol.inputs(dict(value, waves=[dict(wave, prompts=wave["prompts"]*3)]))
        self.assertEqual(bad.exception.budget["oversized_waves"], [0])
        self.assertEqual(bad.exception.budget["wave_ranges"], [])
        with self.assertRaises(protocol.Invalid) as bad:
            protocol.inputs(dict(value, waves=[{"bad": True}]))
        self.assertEqual(diagnostics.details(bad.exception), {})

    def test_blockers_are_allowlisted(self):
        item = dict(code="METHOD_METADATA", reason="source private", processes=[1], path="vllm/model.py",
                    symbol="Layer.forward", operations=["secret"])
        exc = NS(code="COLD_START_REQUIRED", report=dict(blockers=[item, dict(item, path="../secret")]*6))
        details = diagnostics.details(exc)
        self.assertEqual(details["blockers"][0], dict(code="METHOD_METADATA", path="vllm/model.py", symbol="Layer.forward"))
        self.assertNotIn("secret", str(details))
        self.assertTrue(details["blockers_truncated"])

    def test_non_overlapping_compile_counts_survive_intermediate_rpc(self):
        timer = NS(calls=[], enabled=True, close=lambda: None)

        @tx_metrics.compilation
        def worker(owner, action, data):
            timer.calls.append(dict(ns=7, hit=action == "status"))
            return {}

        who = NS()
        data = dict(tx="id", atomic=True)
        with patch.object(tx_metrics, "CompileWindow", return_value=timer), patch.object(
                tx_metrics, "_enabled", return_value=True):
            worker(who, "prepare", data)
            worker(who, "status", {})
            a = worker(who, "commit", data)
        b = deepcopy(a)
        b["local_spans"]["atomic_compiler"]["miss_ns"] = 20
        out = diagnostics.compilation([a, b], "id", "commit")
        self.assertEqual(out["ns"], 20)
        self.assertEqual(out["by_rank"][0]["compile_ns"], 14)
        self.assertEqual(out["by_rank"][0]["hit_ns"], 7)
        b["local_spans"]["atomic_compiler"].update(misses=0, miss_ns=0)
        partial = diagnostics.compilation([a, b], "id", "commit")
        self.assertIsNone(partial["ns"])
        self.assertEqual(partial["by_rank"][1]["reason"], "CACHE_HITS_ONLY")
        for rows in ([{}], [b], [a, {}]):
            self.assertIsNone(diagnostics.compilation(rows, "id", "commit")["ns"])
        self.assertIsNone(who._compile_timer)
        self.assertIsNone(diagnostics.compilation([a], "other", "commit")["ns"])

    def test_bad_optional_timer_data_cannot_fail_publication(self):
        cost = {}
        diagnostics.add_compilation(cost, [dict(local_spans=None)], "t", "commit")
        self.assertIsNone(cost["triton_compile_ns"])
        self.assertEqual(cost["triton_compilation"]["result"], "NOT_RECORDED")

        @tx_metrics.compilation
        def worker(owner, action, data):
            return dict(ok=True)

        timer = NS(calls=[], enabled=True, close=lambda: None)
        with patch.object(tx_metrics, "_enabled", return_value=True), patch.object(
                tx_metrics, "CompileWindow", return_value=timer):
            who, options = NS(), dict(atomic=True, tx="t")
            first = worker(who, "prepare", options)
            self.assertNotIn("atomic_compiler", first["local_spans"])
            timer.calls.append(dict(ns=7))
            done = worker(who, "commit", options)
            self.assertTrue(done["ok"])
            self.assertIsNone(diagnostics.compilation([done], "t", "commit")["ns"])
            self.assertIsNone(who._compile_timer)

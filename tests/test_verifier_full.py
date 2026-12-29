"""Cross-check the offline FULL report and the input contract with no accelerator."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from vllm_ascend_hotreload.verifier.full import compare, deploy, explore, inventory, report, runner
from vllm_ascend_hotreload.verifier.model import FAIL, INCONCLUSIVE, PASS, digest
from vllm_ascend_hotreload.verifier.workloads import Wave


class Full(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1]/"benchmarks/acceptance/a5.json"
        self.config, _ = runner.configuration(path)
        self.case = dict(id="token", prompt=[42], max_tokens=1)
        self.reply = dict(choices=[dict(index=0,finish_reason="length",token_ids=[2], text="b",
                                      logprobs=dict(tokens=["token_id:2"],token_logprobs=[-0.25],
                                                   top_logprobs=[{"token_id:2":-0.25, "token_id:3":-0.8}]))],
                          usage=dict(prompt_tokens=1,completion_tokens=1))

    def test_cli_config_and_missing_both_modes(self):
        self.assertEqual(self.config["tp"],2)
        self.assertEqual(set(self.config["modes"]), {"graph","eager"})
        with patch.object(deploy, "load", side_effect=FileNotFoundError("not collected")):
            audit = report.evaluate(Path("uncollected"),self.config)
        self.assertEqual(audit["status"],INCONCLUSIVE)
        self.assertEqual(len(audit["modes"]),2)
        for mode in audit["modes"].values():
            self.assertEqual(mode["status"],INCONCLUSIVE)
            self.assertEqual(len(mode["checks"]),6)
        self.assertIn("INCONCLUSIVE",report.markdown(audit))

    def test_numeric_id_transport_and_exact_token_rule(self):
        row = deploy.parse_reply(self.case, self.reply, 2)
        self.assertEqual(compare.accuracy([row],[row],[self.case],{})["status"],PASS)
        other = dict(row,ids=[3])
        self.assertEqual(compare.accuracy([row], [other], [self.case],
                                         {"mode":"tolerant", "atol":100})["status"], FAIL)
        self.assertEqual(compare.accuracy([row],[row],[dict(self.case,id="changed")],{})["status"],INCONCLUSIVE)
        for key, value in (("tokens", ["b"]), ("tokens", ["token_id:3"]), ("token_logprobs", [-.5]),
                           ("top_logprobs",[{"token_id:2":-.25}]), ("top_logprobs",[{"token_id:2":-.25,
                                                                                   "token_id:3":float("nan")}])):
            broken = deepcopy(self.reply)
            broken["choices"][0]["logprobs"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                deploy.parse_reply(self.case,broken,2)

    def test_coverage_hints_require_fresh_rank_complete_launch_proof(self):
        name = "vllm_ascend.model._tested_kernel"
        wave = dict(prompts=[[1,2]], count=1, scores=False)
        rank = dict(tx="one", hits=[name], calls={name:1}, closed=True, graph={"ready":True},
                    inventory=dict(loaded=[name], adapters={}), observations=[
                        dict(symbol=name, site="vllm_ascend.model.launch:123", count=1,
                             capture=False, warmup=False, binary="v2")])
        record = dict(code="OK", instance="x", tx="one", answer="ids", cost_us=5,model="qwen",
                      layout="eager",world=2,wave=wave,id=Wave(**wave).key,
                      ranks=[dict(deepcopy(rank),rank=i) for i in range(2)])
        result = explore.index([record])
        self.assertEqual(set(result["waves"][0]["hits"]), {name,"runner.function.vllm_ascend.model.launch"})
        with self.assertRaises(ValueError):
            explore.index([record,record])
        for field,value in (("capture", True), ("count",2), ("binary",""), ("warmup",True)):
            tampered = deepcopy(record)
            tampered["ranks"][1]["observations"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                explore.index([tampered])

    def test_observed_kernels_require_real_trial_at_the_correct_site(self):
        name = "vllm_ascend.worker.v2.sample.logprob._topk_log_softmax_kernel"
        rank = {"inventory":{"loaded":[name]}, "hits":[name]}
        windows = [{"id":"one", "ranks":[rank, deepcopy(rank)]}]
        rows = inventory.summarize([{"symbol":name, "file":"logprob.py"}], windows)
        trial = {"case":{"targets":["_topk_log_softmax_kernel"], "site":"sample.log_softmax"}}
        self.assertIn(name, inventory.coverage(rows, windows, trial)["verified"])
        trial["case"]["site"] = "sample.token_ranks"
        with self.assertRaisesRegex(ValueError, "no verified"):
            inventory.coverage(rows, windows, trial)
        windows[0]["ranks"][1]["hits"] = []
        with self.assertRaisesRegex(ValueError, "partial-rank"):
            inventory.coverage(rows, windows, {})

    def test_reject_mixed_release_or_backend_even_if_tokens_match(self):
        roles = {}
        for key in compare.ROLES:
            version = "v2" if key in {"hot","cold"} else "v1"
            files = {"file":version}
            meta = dict(instance="a", active=version if key=="hot" else "base",files=files,source=digest(files),
                        service={"pid": {"native":2,"cold":3}.get(key,4)},runtime="A")
            roles[key] = {"data":dict(before={"model":"x"},meta=meta,samples=[[{"input_tokens":1}]])}
        self.assertEqual(report.registration(roles,self.config)["status"],PASS)
        for field,value in (("service",{"pid":1}),("source","other"),("runtime","different"),
                            ("instance","stale"),("active","base")):
            tampered = deepcopy(roles)
            tampered["hot"]["data"]["meta"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.registration(tampered,self.config)

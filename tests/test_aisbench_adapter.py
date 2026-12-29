import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from vllm_ascend_hotreload.verifier.full import aisbench


class AisBench(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_explicit_and_environment_and_automatic_directory_lookup(self):
        tool = self.root/"irregular-location"/"bin"/"ais_bench"
        tool.parent.mkdir(parents=True)
        tool.write_text("#!/bin/false")
        tool.chmod(0o755)
        with patch.dict(os.environ,AIS_BENCH_BIN=str(tool.parent.parent)):
            self.assertEqual(aisbench.discover(check=False).argv,(str(tool),))
            with self.assertRaises(ValueError):
                aisbench.discover(str(tool.parent/"missing"), check=False)
        with patch.dict(os.environ, AIS_BENCH_BIN=""), patch("shutil.which", return_value=str(tool)):
            self.assertEqual(aisbench.discover(check=False).origin,"detected")

    def test_metric_units(self):
        for x in ("1.5 ms","0.0015s","1500 µs","1500us"):
            self.assertEqual(aisbench._number(x, aisbench._MS),1.5)
        for x in ("-1ms","NaNms","0 s","1.5","inf ms","3 tok/s"):
            with self.assertRaises(ValueError):
                aisbench._number(x,aisbench._MS)

    def make(self):
        base = self.root/"performances"/"stream"
        base.mkdir(parents=True)
        fields = {"Total Requests":2,"Success Requests":2,"Failed Requests":0,"Max Concurrency":2,
                  "Total Input Tokens":24,"Total Generated Tokens":16,"Benchmark Duration":"1000 ms",
                  "Request Throughput":"2 req/s","Output Token Throughput":"16 token/s"}
        (base/"requests.json").write_text(json.dumps({k:{"total":v} for k,v in fields.items()}))
        (base/"requests.csv").write_text("Performance Parameters,Stage,N,Average,P99\n"
                                         "TTFT,total,2,0.2 s,300 ms\nTPOT,total,2,80 ms,0.12s\n"
                                         "E2EL,total,2,0.76 s,0.9 s\n")
        entries = [{"success":True,"id":i,"input_tokens":12,"output_tokens":8} for i in range(2)]
        (base/"requests_details.jsonl").write_text("\n".join(map(json.dumps,entries)))
        return base

    def test_raw_data_counts_and_denominators(self):
        base = self.make()
        def read(n):
            return aisbench.parse(self.root,count=n,output_length=8,concurrency=2)

        record = read(2)
        self.assertEqual(record["ttft_ms"],200)
        self.assertEqual(record["tpot_p99_ms"],120)
        with self.assertRaises(ValueError):
            read(1)
        data = json.loads((base/"requests.json").read_text())
        data["Output Token Throughput"]["total"] = "44 token/s"
        (base/"requests.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"denominator"):
            read(2)

    def test_missing_warmup_separation_or_repeated_load_fails(self):
        base = self.make()
        path = base/"requests_details.jsonl"
        path.write_text(path.read_text()+"\n"+path.read_text())
        with self.assertRaises(ValueError):
            aisbench.parse(self.root,count=2,output_length=8,concurrency=2)

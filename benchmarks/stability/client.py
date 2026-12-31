"""Finite AISBench client in a separate, unprivileged network-sharing container.

No generation hook is installed in the vLLM process. The streaming adapter's own
timestamps and model usage are preserved, including the warm-ups and all tokens.
"""

import argparse
import asyncio
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .policy import AIS, CFG, POLICY, PORT, check, label_dir, measure, prompt, save, sha, wait


def adapter(port):
    from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPI
    from ais_bench.benchmark.models.output import RequestOutput
    from ais_bench.benchmark.calculators.default_perf_metric_calculator import DefaultPerfMetricCalculator

    class TokenClient(VLLMCustomAPI):
        async def parse_stream_response(self, api_response, output):
            await super().parse_stream_response(api_response, output)
            for choice in api_response.get("choices", []):
                ids = choice.get("token_ids") or []
                if ids:
                    if not output.observed_ids:
                        output.first_point = len(output.time_points) - 1
                    output.observed_ids.extend(ids)

    model = TokenClient(
        path="/verify/tokenizer",
        model="qwen4",
        stream=True,
        retry=1,
        host_ip="127.0.0.1",
        host_port=port,
        generation_kwargs={
            "temperature": CFG["temperature"],
            "ignore_eos": CFG["ignore_eos"],
            "seed": CFG["seed"],
            "return_token_ids": True,
        },
    )
    check(model.url == f"http://127.0.0.1:{port}/v1/completions", model.url)
    signatures = {
        x.__name__: sha(Path(inspect.getfile(x)).read_bytes())
        for x in (
            VLLMCustomAPI,
            VLLMCustomAPI.__bases__[0],
            RequestOutput,
            DefaultPerfMetricCalculator,
            DefaultPerfMetricCalculator.__bases__[0],
        )
    }
    meta = dict(
        aisbench=version("ais_bench_benchmark"),
        libraries=signatures,
        policy=POLICY,
        url=model.url,
        python=sys.version,
        hostname=os.uname().nodename,
    )
    check(meta["aisbench"] == AIS["version"], "AISBench version drift")
    return model, RequestOutput, DefaultPerfMetricCalculator, meta


async def exercise(api, case, folder):
    import aiohttp
    import numpy as np

    model, output_class, calculator, meta = api
    _, max_tokens, slots, count = AIS["scenes"][case]
    body = prompt(case)
    save(
        folder / "invocation.json",
        dict(
            **meta,
            prompt=body,
            scene=case,
            generation=model.generation_kwargs,
            count=count,
            warmups=AIS["warmups"],
            concurrency=slots,
            output=max_tokens,
        ),
    )
    rows = []
    async with aiohttp.ClientSession(
        trust_env=False, connector=aiohttp.TCPConnector(limit=slots), timeout=aiohttp.ClientTimeout(total=300)
    ) as session:

        async def one(i):
            output = output_class(perf_mode=True)
            output.observed_ids, output.first_point = [], 0
            begin = time.time_ns()
            await model.generate(body, max_tokens, output, session=session)
            end = time.time_ns()
            result = output.get_metrics()
            row = dict(
                id=i,
                success=bool(result["success"]),
                start_ns=begin,
                end_ns=end,
                input=output.input_tokens,
                output=output.output_tokens,
                times=output.time_points.tolist(),
                first_point=output.first_point,
                ids=output.observed_ids,
                error=str(output.error_info)[:320],
            )
            rows.append(row)
            return row

        # Each batch starts at a barrier. There are never more than slots outstanding.
        # Short last batches are included in both numerator and denominator.
        for start, stop in ((-AIS["warmups"], 0), (0, count)):
            for pos in range(start, stop, slots):
                await asyncio.gather(*(one(i) for i in range(pos, min(pos + slots, stop))))
    rows.sort(key=lambda r: r["id"])
    with (folder / "raw.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    result, records = measure(rows, case)
    if result["valid"]:
        calc = calculator(stats_list=["Average", "Min", "Max", "Median", "P95", "P99"])
        for r in records:
            r["itl"] = np.array(r["itl"])
        calc._init_datas({key: [r[key] for r in records] for key in records[0]}, slots)
        calc.calculate()
        common = calc.get_common_res()
        save(folder / "ais.json", {"latency": calc.metrics, "throughput": common})
        calc.save_performance(str(folder / "ais.csv"))
        check(
            common["Failed Requests"]["total"] == 0
            and common["Total Requests"]["total"] == count
            and common["Max Concurrency"]["total"] == slots,
            "unexpected AISBench denominator",
        )
        for k, field in (("qps", "Request Throughput"), ("token_s", "Output Token Throughput")):
            actual = float(common[field]["total"].split()[0])
            check(abs(actual - result[k]) <= 0.00011, "throughput mismatch " + k)
        for field, stat, key in (
            ("TTFT", "Average", "ttft_ms"),
            ("TPOT", "Average", "tpot_ms"),
            ("E2EL", "P95", "p95_ms"),
        ):
            value, unit = calc.metrics[field]["total"][stat].split()
            check(unit == "ms" and abs(float(value) - result[key]) <= 0.11, "AISBench latency mismatch " + key)
    return result


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("label")
    opts = arg.parse_args()
    base = label_dir(opts.label)
    api = adapter(PORT)
    info = wait(base / "protocol.json", 600)
    check(info["policy"] == POLICY and info["label"] == opts.label, "policy or campaign mismatch")
    queue = base / "queue"
    save(queue / "ready.json", api[-1])
    try:
        for i in range(600):
            job = wait(queue / f"start-{i:04d}.json", 3600, base / "stopped.json")
            if job.get("stop") is True:
                save(queue / "finished.json", dict(count=i))
                return
            case = job["scene"]
            check(case in AIS["scenes"] and job["policy"] == POLICY and job["id"] == i, "invalid trial job")
            folder = queue / f"ais{i:04d}"
            folder.mkdir(mode=0o700)
            result = asyncio.run(exercise(api, case, folder))
            save(folder / "metrics.json", result)
            save(queue / f"done-{i:04d}.json", result)
            print("done", i, job["group"], job["phase"], case, result.get("qps"), flush=True)
        raise RuntimeError("unexpected number of scheduled rounds")
    except Exception as error:
        save(queue / "error.json", dict(message=str(error)[:500], trace=traceback.format_exc()[-2200:]))
        raise


if __name__ == "__main__":
    main()

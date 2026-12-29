"""A5 acceptance: existing and queued business requests must see the verified parent."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import time
import urllib.request

from vllm_ascend_hotreload.managed.cli import request


def check(ok, message):
    if not ok:
        raise ValueError(message)


def query(count):
    body = dict(model="qwen4", prompt=[101, 103, 109, 117, 131], temperature=0, seed=17, max_tokens=count,
                ignore_eos=True, logprobs=3, return_token_ids=True, return_tokens_as_token_ids=True)
    req = urllib.request.Request("http://127.0.0.1:18205/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=240) as response:
        choice = json.load(response)["choices"][0]
        check(response.status == 200 and len(choice["token_ids"]) == count and choice["logprobs"], "HTTP output")
    return dict(choice=choice, elapsed_ns=time.perf_counter_ns() - start)


async def run(args):
    folder = args.output
    folder.mkdir(exist_ok=False, parents=True)
    target = args.target
    first = await request(target, "status")
    check(first["revision"] == 0 and first["code"] == "READY" and len(first["frontends"]) == 1, "need fresh TP")
    root = Path(first["workspace"]).resolve()
    check(root == args.workspace.resolve() and (root/".git").is_dir(), "unexpected workspace")
    rel = "vllm_ascend/models/qwen4_exp/model.py"
    source = root/rel
    before = source.read_bytes()
    check(not source.is_symlink() and source.resolve().is_relative_to(root) and before ==
          subprocess.check_output(["git", "-C", str(root), "show", "HEAD:"+rel]), "non-pristine edit source")
    nonce = b"        return output\n\n\n# Qwen4ExpForCausalLM"
    check(before.count(nonce) == 1, "expected exact controlled model definition")
    candidate = before.replace(nonce, nonce.replace(b"return output", b"return output * 0.0"))
    results = {"start": first, "long_reference": query(128), "short_reference": query(6)}

    async def wait_until(condition, timeout=30):
        limit = time.monotonic()+timeout
        while time.monotonic() < limit:
            snapshot = await request(target, "status")
            check(snapshot["session"] == first["session"], "service restarted")
            state = snapshot["frontends"][0]
            if condition(state):
                return state
            await asyncio.sleep(.05)
        raise ValueError("traffic check did not observe expected admission state")

    tasks = {}
    source.write_bytes(candidate)
    try:
        tasks["inflight"] = asyncio.create_task(asyncio.to_thread(query, 128))
        results["receiving"] = await wait_until(lambda a: a["requests"] > 0)
        args_for_trial = {"session": first["session"], "expected_revision": 0, "on_busy": "drain",
                          "request_id": args.label, "benchmark": 0, "worktree": str(root)}
        args_for_trial["auto_resolve" if first.get("auto_resolve") else "restart_equivalent"] = True
        tasks["trial"] = asyncio.create_task(request(target, "trial", **args_for_trial))
        results["closed"] = await wait_until(lambda a: not a["admission"]["open"])
        tasks["queued"] = asyncio.create_task(asyncio.to_thread(query, 6))
        results["waiting"] = await wait_until(lambda a: a["admission"]["waiting"] > 0)
        results.update(dict(zip(tasks, await asyncio.gather(*tasks.values()))))
        results["end"] = await request(target, "status")
        results["short_again"] = await asyncio.to_thread(query, 6)
        evidence = results["trial"]["evidence"]
        check(results["closed"]["requests"] >= 1, "no in-flight request at the exact fence")
        check(results["inflight"]["choice"] == results["long_reference"]["choice"], "in-flight request changed")
        check(results["queued"]["choice"] == results["short_reference"]["choice"] ==
              results["short_again"]["choice"], "parent output changed")
        check(results["trial"]["code"] == "REJECTED" and evidence["outcome"] == "ACCURACY_FAILED" and
              evidence["baseline_restored"] and evidence["verification"]["recovery"] == "PASS", "no verified abort")
        end = results["end"]
        check(end["code"] == "READY" and end["revision"] == 0 and end["session"] == first["session"],
              "parent did not resume")
        gate = end["frontends"][0]["admission"]
        initial = first["frontends"][0]["admission"]
        check(gate["open"] and not gate["waiting"] and gate["held"] > initial["held"]
              and all(gate[k] == initial[k] for k in ("expired", "rejected")), "lost an arrival during abort")
        results["status"] = "PASS"
        print("PASS", gate, evidence["verification"]["recovery"], evidence["admission_closed_ns"], flush=True)
    finally:
        # An observation failure must not race an in-progress update.
        for name, value in zip(tasks, await asyncio.gather(*tasks.values(), return_exceptions=True)):
            results[name] = str(value) if isinstance(value, BaseException) else value
        check(source.read_bytes() == candidate, "concurrent edit detected. Refusing to overwrite")
        source.write_bytes(before)
        (folder/"traffic.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--target", required=True)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--output", type=Path, required=True)
    asyncio.run(run(cli.parse_args()))

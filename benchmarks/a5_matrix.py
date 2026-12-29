"""One finite, serial A5 benchmark. Run only in the dedicated two-NPU acceptance container."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


ROOT = Path("/verify")
RUNS = ROOT / "runs"
WORKSPACE = ROOT / "edits"
PORT = 18205
MODEL = ROOT / "Qwen4-35B-A3B-FP8"
EDITOR = "vf"


def command(mode, *, managed=True):
    native = ["vllm", "serve", str(MODEL), "--tokenizer", str(ROOT/"tokenizer"), "--served-model-name", "qwen4",
              "--host", "127.0.0.1", "--port", str(PORT), "--language-model-only", "--tensor-parallel-size", "2",
              "--distributed-executor-backend", "mp", "--max-model-len", "4096", "--max-num-seqs", "8",
              "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.78", "--no-enable-prefix-caching",
              "--no-async-scheduling", "--generation-config", "vllm", "--seed", "17", "--disable-log-requests",
              "--engram-config", '{"cpu_offload":false}']
    if mode == "eager":
        native += ["--enforce-eager"]
    elif mode == "graph":
        native += ["-cc", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}']
    else:
        raise ValueError(mode)
    prefix = ["hr", "serve", "--name", EDITOR, "--workspace", str(WORKSPACE), "--"] if managed else []
    return prefix + native


def environment(pkg, arm):
    env = os.environ.copy()
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.update(PYTHONPATH=str(pkg)+":"+str(ROOT/"compat")+":"+env.get("PYTHONPATH", ""),
               VLLM_USE_V2_MODEL_RUNNER="1", VLLM_HOST_IP="127.0.0.1",
               VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1200", VLLM_ENGINE_READY_TIMEOUT_S="2400",
               ASCEND_HOTRELOAD_HOME=str(ROOT/"hr"), HCCL_CONNECT_TIMEOUT="240", HCCL_EXEC_TIMEOUT="300",
               TASK_QUEUE_ENABLE="0", ASCEND_HOTRELOAD_DISCOVERY_DEPTH="32",
               ASCEND_HOTRELOAD_DISCOVERY_OBJECTS="524288", ASCEND_HOTRELOAD_DISCOVERY_ENTRIES="4000000",
               ASCEND_HOTRELOAD_TIMINGS="1", ASCEND_HOTRELOAD_VERIFICATION="full" if arm=="F" else "light",
               ASCEND_HOTRELOAD_LIGHT_CACHE="0" if arm=="B0" else "128")
    return env


def inventory():
    data = subprocess.check_output(["npu-smi", "info"], timeout=30, text=True)
    cards = re.findall(r"^\|\s*(\d+)\s*\|\s*Ascend950PR\s*\|\s*(\w+)", data, re.M)
    if cards != [("0","OK"), ("1","OK")]:
        raise RuntimeError("requires exactly two healthy Ascend950PR devices "+str(cards))
    return not re.search(r"^\|\s*\d+\s*\|\s*\d+\s*\|\s*[\w/-]", data, re.M)


def vacant():
    for _ in range(36):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PORT)) != 0 and inventory():
                return
        time.sleep(3)
    raise RuntimeError("port or device in use")


def launch(label, mode, pkg, env, managed=True):
    vacant()
    cmd = command(mode, managed=managed)
    log = RUNS/(label+".log")
    print("launch",label,pkg,mode,flush=True)
    with log.open("xb") as output:
        service = subprocess.Popen(cmd, cwd=pkg, env=env, stdout=output, stderr=subprocess.STDOUT)
    (RUNS/(label+".pid")).write_text(str(service.pid))
    for _ in range(300):
        if service.poll() is not None:
            raise RuntimeError("failed at startup: "+label)
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as health:
                if health.status == 200:
                    return service
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("model not ready. Inspect "+str(log))


def stop(service):
    # Only the exact child returned by launch is eligible. Never signal unrelated workers.
    if service.poll() is not None:
        raise RuntimeError("child exited unexpectedly")
    service.terminate()
    service.wait(timeout=180)
    vacant()


def block(args, label, mode, arm, index):
    if not re.fullmatch("[A-Za-z0-9_-]{1,23}",label) or arm not in ("A","B0","B1"):
        raise ValueError("invalid block")
    pkg = args.reference if arm=="A" else args.candidate
    arms = ["A0", "A1"] if arm=="A" else [arm]
    if not (pkg/"vllm_ascend_hotreload").is_dir() or (RUNS/label).exists():
        raise ValueError("missing snapshot or duplicate batch")
    if subprocess.check_output(["git","-C",str(WORKSPACE),"status","--porcelain","-uno"]):
        raise RuntimeError("uncommitted change in edit tree")
    env = environment(pkg, arm)
    service = launch("sv"+label,mode,pkg,env)
    start = time.monotonic()
    cmd = [sys.executable, "-B", str(args.script), "--target", EDITOR, "--workspace", str(WORKSPACE),
           "--output", str(RUNS), "--plugin", str(pkg), "--label", label, "--mode", mode, "--arms", *arms,
           "--block", str(index), "--rounds", str(args.rounds), "--series", "--policy", args.policy]
    print("begin",label,flush=True)
    with (RUNS/(label+".out")).open("xb") as log:
        result = subprocess.run(cmd,env=env,cwd=WORKSPACE,stdout=log,stderr=subprocess.STDOUT)
    (RUNS/(label+".rc")).write_text(str(result.returncode))
    result.check_returncode()
    folder = RUNS/label
    records = [json.loads(line) for line in (folder/"iterations.jsonl").read_text().splitlines()]
    if len(records)!=len(arms)*(args.rounds+1)*4 or not (folder/"complete.json").is_file():
        raise RuntimeError("incomplete block")
    if arm == "B1" and any(json.loads((folder/(r["id"]+".json")).read_text())["evidence"]["before_source"]!="cache"
                           for r in records if not r["warmup"]):
        raise RuntimeError("unexpected cold sample in B1")
    print("complete",label,len(records),round(time.monotonic()-start,1),flush=True)
    stop(service)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--script",type=Path,required=True)
    p.add_argument("--batch",action="append",required=True,help="label/mode/A-or-B0-or-B1/zero-based block")
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--policy",choices=["fixed","qwen"],default="qwen")
    args=p.parse_args()
    if not 1<=args.rounds<=20:
        p.error("maximum 20 rounds per fresh graph-budgeted block")
    print("policy digest",hashlib.sha256(args.script.read_bytes()).hexdigest(),flush=True)
    for item in args.batch:
        label,mode,arm,number=item.split("/")
        block(args,label,mode,arm,int(number))


if __name__ == "__main__":
    main()

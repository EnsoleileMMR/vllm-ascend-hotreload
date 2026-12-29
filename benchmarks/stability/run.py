"""Serial TP2 driver. An external AISBench client attaches to the finite run folder."""

import argparse
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .. import a5_matrix as lab
from .exercise import Exercise
from .policy import CFG, CONFIG, LIMITS, POLICY, check, label_dir, save, sha
from .rounds import Campaign

ROOT = Path(__file__).resolve().parents[2]
GROUPS = [mode + "-" + role for mode in CFG["modes"] for role in ("control", *CFG["actions"])]


def environment():
    import triton
    from vllm_ascend_hotreload.live import definition_history

    check(Path(definition_history.__file__).resolve().is_relative_to(ROOT), "incorrect plugin checkout")
    check(
        "ASCEND_HOTRELOAD_HISTORY" not in os.environ and definition_history.configured() == "single",
        "measure the actual default, with no history override",
    )
    banned = (
        "HR_A5_DISPOSABLE_FAULT_DIR",
        "ASCEND_HOTRELOAD_LIGHT_INDEX",
        "RSI_LIVE_TESTING",
        "ASCEND_HOTRELOAD_LIGHT_HISTORY",
        "ASCEND_HOTRELOAD_SESSION",
    )
    check(not any(x in os.environ for x in banned), "unexpected test, launch or discovery settings")
    env = lab.environment(ROOT, "B1")
    env.update(
        ASCEND_HOTRELOAD_LIGHT_AUDIT="1",
        RSI_LIVE_AUDIT_WEIGHTS="1",
        RSI_LIVE_MAX_RSS_MIB=str(LIMITS["max_worker_rss_mib"]),
        RSI_LIVE_MAX_REBUILDS=str(CFG["graph_budget"]),
    )
    cache = Path(triton.knobs.cache.dir)
    check(cache.is_dir() and cache.resolve() == cache, "unverified Triton cache")
    for key in ("ASCEND_HOTRELOAD_HOME", "TASK_QUEUE_ENABLE", "VLLM_USE_V2_MODEL_RUNNER"):
        check(os.environ.get(key) == env[key], "driver must use the service environment for " + key)
    return env, cache


def identity(env, cache):
    selected = (
        "TASK_QUEUE_ENABLE",
        "VLLM_USE_V2_MODEL_RUNNER",
        "VLLM_HOST_IP",
        "HCCL_CONNECT_TIMEOUT",
        "HCCL_EXEC_TIMEOUT",
        "ASCEND_HOTRELOAD_LIGHT_CACHE",
        "ASCEND_HOTRELOAD_LIGHT_AUDIT",
        "ASCEND_HOTRELOAD_TIMINGS",
        "ASCEND_HOTRELOAD_VERIFICATION",
        "RSI_LIVE_AUDIT_WEIGHTS",
        "RSI_LIVE_MAX_RSS_MIB",
        "RSI_LIVE_MAX_REBUILDS",
        "ASCEND_HOTRELOAD_HOME",
    )
    paths = [file for d in ("vllm_ascend_hotreload", "benchmarks") for file in (ROOT / d).rglob("*.py")]
    sources = {str(file.relative_to(ROOT)): sha(file.read_bytes()) for file in sorted([*paths, CONFIG])}
    versions = {}
    for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton-ascend"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        sources=sources,
        package=str(ROOT),
        host=os.uname().nodename,
        python=sys.version,
        packages=versions,
        environment={k: env[k] for k in selected},
        cache=str(cache),
        model_config=sha((lab.MODEL / "config.json").read_bytes()),
        parent=os.getpid(),
        installed=subprocess.check_output(["git", "-C", str(lab.WORKSPACE), "rev-parse", "HEAD"], text=True).strip(),
    )


def devices(path):
    report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    check(report.count("Ascend950PR") == CFG["tp"], "incorrect NPU inventory")
    save(path, dict(time_ns=time.time_ns(), smi=report))


def execute(args):
    check(0 < len(args.groups) == len(set(args.groups)), "invalid list of groups")
    base = label_dir(args.label)
    env, cache = environment()
    base.mkdir(mode=0o700)
    (base / "queue").mkdir(mode=0o700)
    save(
        base / "protocol.json",
        dict(
            label=args.label,
            policy=POLICY,
            config=CFG,
            pilot=args.pilot,
            start_ns=time.time_ns(),
            groups=args.groups,
            lab=identity(env, cache),
        ),
    )
    try:
        campaign = Campaign(base, args.label)
        results = []
        for key in args.groups:
            mode, action = key.split("-")
            folder = base / key
            folder.mkdir(mode=0o700)
            label = "sv" + args.label + mode[:1] + action[:1]
            check(
                not subprocess.check_output(["git", "-C", str(lab.WORKSPACE), "status", "--porcelain", "-uno"]),
                "workspace was not clean",
            )
            save(folder / "service.json", dict(argv=lab.command(mode), label=label, requested_ns=time.time_ns()))
            service = lab.launch(label, mode, ROOT, env)
            try:
                devices(folder / "devices-first.json")
                group = Exercise(folder, key, env, service, cache, campaign)
                result = group.group(pilot=args.pilot)
                devices(folder / "devices-last.json")
                results.append(result)
                print("complete", result, flush=True)
            finally:
                if service.poll() is None:
                    lab.stop(service)
            check(
                not subprocess.check_output(["git", "-C", str(lab.WORKSPACE), "status", "--porcelain", "-uno"]),
                "workspace not restored",
            )
            save(folder / "closed.json", dict(exited=service.poll(), pid=service.pid, time_ns=time.time_ns()))
        campaign.complete()
        save(base / "done.json", dict(groups=results, rounds=campaign.index, time_ns=time.time_ns()))
    except BaseException as exc:
        save(
            base / "stopped.json",
            dict(error=str(exc)[:400], trace=traceback.format_exc()[-1600:], time_ns=time.time_ns()),
        )
        raise


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("label")
    p.add_argument("groups", nargs="+", choices=GROUPS)
    p.add_argument("--pilot", action="store_true", help="diagnostic only. Never qualifies for acceptance")
    execute(p.parse_args())


if __name__ == "__main__":
    main()

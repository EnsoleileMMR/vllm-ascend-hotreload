"""Finite FULL campaign for a dedicated A5 container pair with a shared /verify.

Run the benchmark client with --sidecar in the network namespace of the
inference container. The two processes share result files, never a Docker
socket or a command channel. All executable arguments are locally generated.
"""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

from a5_matrix import EDITOR, PORT, ROOT, RUNS, WORKSPACE, command, environment, launch, stop

from vllm_ascend_hotreload.verifier.full import deploy, idle, runner, variants
from vllm_ascend_hotreload.verifier.model import digest
from vllm_ascend_hotreload.verifier.session import confirm

URL = f"http://127.0.0.1:{PORT}"
STAGES = ("functions", "native", "cold", "plugin")
ROLES = {"native": ("native",), "cold": ("cold",), "plugin": ("plugin", "hot", "restored"), "functions": ()}


def supported_plugins():
    groups = ("vllm.platform_plugins", "vllm.general_plugins", "vllm.endpoint_plugins")
    names = {e.name for g in groups for e in importlib.metadata.entry_points(group=g)}
    if not {"ascend", "ascend_hotreload"} <= names:
        raise RuntimeError("missing Ascend or hot reload plugin installation")
    return sorted(names - {"ascend_hotreload"})


def release_changes(cfg):
    changes = []
    for name in cfg["release"]:
        edits = cfg["fixtures"][name].get("edits", [])
        if not edits:
            raise ValueError("cold comparison requires byte-exact file fixtures for " + name)
        changes.extend(edits)
    return changes


def package(env, cwd, name):
    code = ("from importlib.util import find_spec; "
            "from pathlib import Path; "
            "import sys; print(Path(find_spec(sys.argv[1]).origin).resolve().parent)")
    result = subprocess.check_output([sys.executable, "-B", "-c", code, name], cwd=cwd, env=env, text=True)
    return Path(result.strip().splitlines()[-1])


def manifest(folder, changes):
    return {item["path"]: variants.sha((folder / item["path"]).read_bytes()) for item in changes}


def prepare(base, env, pkg, changes, cold):
    """Resolve V1 from the same interpreter as the server and build a private V2."""
    src = package(env, pkg, "vllm_ascend")
    if (src.name != "vllm_ascend" or src.is_relative_to(WORKSPACE)
            or any(not item["path"].startswith("vllm_ascend/") for item in changes)):
        raise ValueError("unexpected package or edit source")
    edits = variants.prepare(WORKSPACE, changes)
    files = {item["path"]: {"before": variants.sha(a), "after": variants.sha(b)}
             for item, (_, a, b) in zip(changes, edits)}
    v1 = {k: v["before"] for k, v in files.items()}
    v2 = {k: v["after"] for k, v in files.items()}
    if manifest(src.parent, changes) != v1 or v1 == v2:
        raise ValueError("workspace differs from installed V1")
    if cold:
        overlay = base / "cold-overlay"
        overlay.mkdir(mode=0o700, parents=True, exist_ok=False)
        shutil.copytree(src, overlay/src.name, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for path, before, after in edits:
            dest = overlay / path.relative_to(WORKSPACE)
            if (dest != dest.resolve(strict=True) or dest.stat().st_nlink != 1
                    or dest.read_bytes() != before or not dest.is_relative_to(overlay)):
                raise ValueError("non-private cold file")
            dest.write_bytes(after)
        env["PYTHONPATH"] = str(overlay) + ":" + env["PYTHONPATH"]
        if package(env, pkg, "vllm_ascend") != overlay/src.name or manifest(overlay, changes) != v2:
            raise RuntimeError("cold service would not use the intended V2")
    return files


def signal(path, payload):
    # A partially written result is never a completed handshake.
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex)
    if path.exists():
        raise FileExistsError(path)
    deploy.store(tmp, payload)
    tmp.rename(path)


def wait(path, timeout, *, abort, service=None):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if abort.exists() or service is not None and service.poll() is not None:
            raise RuntimeError("peer or inference process failed")
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(1)
    return deploy.load(path)


def call(args, config, mode, stage, *, env=None, sidecar=False):
    command_line = ([sys.executable, "-B", "-m", "vllm_ascend_hotreload.verifier.full.runner"] if sidecar
                    else ["hr", "verify"])
    command_line.extend(["--config", str(config), "--output", str(args.output), "--mode", mode, "--url", URL])
    command_line.extend(stage)
    subprocess.run(command_line, env=env, cwd=args.pkg, check=True, timeout=11500 if sidecar else 4800)


def client(args, cfg):
    if not args.performance:
        raise ValueError("--sidecar also requires --performance")
    for mode in args.modes:
        base = args.output / mode
        for stage in args.stages:
            for role in ROLES[stage]:
                folder = base / role
                ticket = wait(folder/"measure.json", 5400, abort=args.output/"failed.json")
                data = deploy.load(folder/"accuracy.json")
                if ticket != {"config":digest(cfg), "deployment":data["deployment"], "role":role, "mode":mode}:
                    raise RuntimeError("unexpected benchmark identity")
                print("measuring", mode, role, flush=True)
                try:
                    call(args, args.config, mode, ["--role", role, "--performance", "--tokenizer",
                                                  str(args.tokenizer)], sidecar=True)
                except BaseException:
                    signal(folder/"measured.json", {"status":"ERROR"})
                    raise
                signal(folder/"measured.json", {**ticket, "status":"PASS"})


def collect(args, service, base, mode, env, runtime, files, role, cfg):
    revision = {"hot":1, "restored":2}.get(role, 0)
    managed = role in ROLES["plugin"]
    v2 = role in ("cold", "hot")
    tag = "after" if v2 else "before"
    sources = {k:v[tag] for k,v in files.items()}
    path = base/role
    meta = {"role":role, "release":"v2" if v2 else "v1", "managed":managed,
            "model":cfg["model"], "tp":cfg["tp"], "mode":mode, "service":deploy.pid_identity(service.pid),
            "revision":revision, "files":sources, "source":digest(sources), "runtime":digest(runtime)}
    if managed:
        start = deploy.state(EDITOR)
        idle.evaluate(start, tp=cfg["tp"], revision=revision, mode=mode)
        meta.update(instance=start["instance"], active=start["workers"][0]["active"])
        if manifest(WORKSPACE, release_changes(cfg)) != sources:
            raise RuntimeError("edit tree changed before capture")
    metadata = path/"meta.json"
    deploy.store(metadata, meta)
    turn = ["--role", role, "--target", EDITOR]
    print("scoring", mode, role, flush=True)
    call(args, args.config, mode, turn+["--capture", "--metadata", str(metadata)], env=env)
    if not args.performance:
        return
    data = deploy.load(path/"accuracy.json")
    ticket = {"config":digest(cfg), "deployment":data["deployment"], "role":role, "mode":mode}
    signal(path/"measure.json", ticket)
    response = wait(path/"measured.json", 11700, abort=args.output/"client-failed.json", service=service)
    if response != {**ticket, "status":"PASS"}:
        raise RuntimeError("missing matching performance collection")
    call(args, args.config, mode, turn + ["--seal"], env=env)


def verify_role(args, service, base, mode, env, runtime, files, stage, cfg):
    if stage == "functions":
        call(args, args.config, mode, ["--functions", "--workspace", str(WORKSPACE), "--target", EDITOR], env=env)
        return

    def score(role):
        collect(args, service, base, mode, env, runtime, files, role, cfg)

    score(stage)
    if stage != "plugin":
        return
    options = ["--target", EDITOR, "--full"]
    status = runner._request(EDITOR, "status")
    if status["revision"] != 0 or status["code"] != "READY":
        raise RuntimeError("unexpected initial controller state")
    options.extend(["--session", status["session"]])
    rid = "joint-" + uuid.uuid4().hex
    with variants.edited(WORKSPACE, release_changes(cfg)) as manifest_now:
        if manifest_now != files:
            raise ValueError("release fixture changed")
        argv = ["reload", *options, "--request-id", rid]
        primary = variants.invoke(base/"apply.json", *argv, env=env, cwd=WORKSPACE)
        if primary["code"] != "COMMITTED" or not confirm(primary["evidence"], contract=primary["plan"]["verification"]):
            raise ValueError("hot V2 not verified: " + primary["code"])
        duplicate = variants.invoke(base/"duplicate.json", *argv, env=env, cwd=WORKSPACE)
        if not duplicate.get("replayed") or duplicate["evidence"] != primary["evidence"]:
            raise RuntimeError("receipt replay did not match")
        score("hot")
        rollback = variants.invoke(base/"rollback.json", "rollback", *options,
                                   "--request-id", "revert-"+uuid.uuid4().hex, env=env, cwd=WORKSPACE)
        if rollback["code"] != "ROLLED_BACK" or not confirm(rollback["evidence"], contract=primary["plan"]["verification"]):
            raise RuntimeError("rollback not verified")
    score("restored")


def campaign(args, cfg):
    root = args.output
    plugins = supported_plugins()
    for mode in args.modes:
        base = root / mode
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        runtime = {"argv":command(mode, managed=False), "plugins":plugins,
                   "deployment":digest(deploy.load(RUNS/"environment.json")), "tp":cfg["tp"],
                   "compatibility":variants.sha((ROOT/"compat/vllm/models/qwen4_exp/common/ngram_embedding.py").read_bytes()),
                   "config":variants.sha((ROOT/cfg["model"]/"config.json").read_bytes())}
        for stage in args.stages:
            managed = stage in ("functions", "plugin")
            env = environment(args.pkg, "F" if stage=="functions" else "B1")
            env.update(VLLM_PLUGINS=",".join(plugins), ASCEND_HOTRELOAD_FULL_FIXTURES=str(int(stage=="functions")))
            if stage == "plugin" and args.index:
                index = args.index / mode / "functions/index.json"
                env["ASCEND_HOTRELOAD_LIGHT_INDEX"] = str(index.resolve(strict=True))
            files = prepare(base, env, args.pkg, release_changes(cfg), stage == "cold")
            label = args.label + "-" + mode[0] + "-" + stage
            record = {"common":runtime, "argv":command(mode, managed=managed), "managed":managed,
                      "files":files, "vllm_ascend":str(package(env, args.pkg, "vllm_ascend")),
                      "plugin":str(package(env, args.pkg, "vllm_ascend_hotreload")),
                      "vllm":str(package(env, args.pkg, "vllm")), "config":digest(cfg)}
            if record["plugin"] != str(args.pkg/"vllm_ascend_hotreload") or record["vllm"] != "/verify/compat/vllm":
                raise ValueError("unexpected runtime package selection")
            deploy.store(base/(stage+"-deployment.json"), record)
            if args.prepare_only:
                continue
            service = launch(label, mode, args.pkg, env, managed=managed)
            try:
                verify_role(args, service, base, mode, env, runtime, files, stage, cfg)
            finally:
                if service.poll() is None:
                    stop(service)
            print("complete", mode, stage, flush=True)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pkg", required=True, type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--modes", nargs="+", choices=("eager", "graph"), default=["graph", "eager"])
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--index", type=Path)
    p.add_argument("--performance", action="store_true")
    p.add_argument("--sidecar", action="store_true")
    p.add_argument("--tokenizer", type=Path, default=ROOT/"tokenizer")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z][A-Za-z0-9-]{1,22}", args.label):
        p.error("expected a unique run label")
    if args.prepare_only and (args.performance or args.sidecar):
        p.error("prepare requires a separate run without serving")
    args.pkg = args.pkg.resolve(strict=True)
    args.output = RUNS / args.label
    args.config = (args.config or args.pkg/"benchmarks/acceptance/a5.json").resolve(strict=True)
    cfg, _ = runner.configuration(args.config)
    try:
        (client if args.sidecar else campaign)(args, cfg)
    except BaseException as exc:
        note = args.output / ("client-failed.json" if args.sidecar else "failed.json")
        if not note.exists():
            signal(note, {"type":type(exc).__name__, "time_ns":time.time_ns()})
        raise


if __name__ == "__main__":
    main()

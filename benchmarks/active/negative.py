"""Fault-injection and standalone L1 verification using two additional TP2 lifetimes."""
import argparse
from pathlib import Path
import time
import urllib.error
from uuid import uuid4

from .commands import TARGET, cli, invoke
from .. import a5_matrix as lab
from ..stability import linked
from ..stability.policy import CFG, POLICY, check, hash_json, label_dir, lines, load, save, sha
from ..stability.run import ROOT, environment, identity
from ..verify_traffic import query
from vllm_ascend_hotreload.verifier.full import deploy, idle, runner, variants

CASES = ("good", "lost", "tampered", "restored")
FIXTURE = Path(__file__).with_name("fault_hook.py")


def observe(mode, env, folder):
    root = folder / "active-fixture"
    status = runner._request(TARGET, "status")
    initial = deploy.state(TARGET)
    check(status["code"] == "READY" and not status["revision"], "need clean start")
    rid = "negative-" + uuid4().hex
    opts = []
    if mode == "eager":
        source = folder / "tile4096.json"
        save(source, dict(code=[dict(kind="triton", target="sample.token_ranks", source="tile4096")]))
        opts = ["--spec", str(source)]
    args = ["reload", "--target", TARGET, "--request-id", rid, "--session", status["session"],
            "--expected-revision", "0", "--full", *opts]
    with variants.edited(lab.WORKSPACE, [] if opts else linked.edits(0, "reload", 512)):
        committed = variants.invoke(folder / "reload.json", *args, env=env, cwd=lab.WORKSPACE)
    check(committed["code"] == "COMMITTED", str(committed)[:450])
    kinds = [*CASES, "tile" if mode == "eager" else "entry"]
    for name in kinds:
        (root / "case").write_text(name)
        before = deploy.state(TARGET)
        report = invoke(folder, name, env)
        history = invoke(folder, name + "-last", env, last=True)
        check(history.get("report") == report.get("report") and history["code"] == "LAST_REPORT",
              "failed to preserve most recent completed report")
        if name in CASES:
            after = deploy.state(TARGET)
            ordinary = query(6)
            clean = deploy.state(TARGET)
            save(folder / (name + "-off.json"), dict(before=before, after=after, off=clean, answer=ordinary))
            check(report["code"] == ("INCONCLUSIVE" if name in ("lost", "tampered") else "PASS"),
                  str(report)[:800])
        else:
            # Never reopen an instance with ambiguous or disproved evidence.
            state = runner._request(TARGET, "status")
            invoke(folder, "denied", env)
            try:
                query(6)
            except urllib.error.HTTPError as exc:
                failure = exc.code
            else:
                failure = 200
            save(folder / "end.json", dict(initial=initial, status=status, last=state, http=failure, before=before))
            check(failure == 503, "testing service still accepting after isolation")


def replay(folder):
    mode = folder.name
    hooks = folder / "active-fixture"
    # Raw exports intentionally contain only inert JSON/CSV, never an
    # auto-imported Python file. Compare both measured hashes with this
    # checkout and the source receipt for the actual hardware run.
    signed = load(folder.parent / "lab.json")["lab"]["sources"]["benchmarks/active/fault_hook.py"]
    expected = sha(FIXTURE.read_bytes().replace(b"\r\n", b"\n"))
    check(expected == signed and load(hooks / "identity.json") == dict(before=signed, after=signed),
          "wrong fault-injection fixture")
    if (hooks / "sitecustomize.py").exists():
        check(sha((hooks / "sitecustomize.py").read_bytes()) == signed, "unexpected on-device hook")
    events = lines(hooks / "witness.jsonl")
    end = load(folder / "end.json")
    session = end["status"]["session"]
    committed = load(folder / "reload.json")
    check(committed["session"] == session and committed["code"] == "COMMITTED"
          and committed["evidence"]["verification"]["mode"] == "LIGHT", "wrong service or candidate")
    idle.evaluate(end["initial"], tp=2, mode=mode, revision=0)
    ids = set()
    ordinary = []
    fault = "tile" if mode == "eager" else "entry"
    checks = []
    for case in (*CASES, fault):
        missed = case in ("lost", "tampered")
        code = ("INCONCLUSIVE" if missed or case == "entry" else "FAIL" if case == "tile" else "PASS")
        cert = cli(folder, case, code)
        last = cli(folder, case + "-last", "LAST_REPORT", last=True)
        report = cert["report"]
        check(report == last["report"] and report["id"] not in ids and cert["session"] == last["session"] == session,
              "not the latest certificate")
        ids.add(report["id"])
        def calls(name):
            window = load(folder / (name + ".json"))
            return [x for x in events if window["start"] <= x["time_ns"] <= window["end"] and x["point"] == "rpc"]
        check(not calls(case + "-last"), "a read contacted the workers")
        if missed:
            check(not calls(case) and not report["inference_waves"] and report["reason"], "silent self-sampling")
        else:
            phases = calls(case)
            for expected in ("active-open", "active-close"):
                check(sorted(x["rank"] for x in phases if x["action"] == expected) == [0, 1], "missing positive RPC")
        if case in CASES:
            data = load(folder / (case + "-off.json"))
            for k in ("before", "after"):
                state = data[k]
                idle.evaluate(state, tp=2, mode=mode, revision=1)
                check(state["target"] == committed["request_id"] and state["protected"] == 1, "changed parent")
            idle.compare(data["after"], data["off"], tp=2, mode=mode, revision=1)
            check(report["clean"] and not report["isolated"] and last["active_matches"], "gate still closed")
            ordinary.append(data["answer"]["choice"])
            if code == "PASS" and mode == "eager":
                rows = report["evidence"]["execution"]
                check([row["rank"] for row in rows] == [0, 1], "Triton participant mismatch")
                for row in rows:
                    evidence = row["observed"]["observations"]
                    check(evidence and all(e["binary"] and e["parameters"]["TILE"] == 4096 and not e["warmup"]
                                           for e in evidence), "missing measured launch specialization")
        else:
            check(report["isolated"] and last["current"] is None, "failure not contained")
        checks.append(dict(case=case, outcome=code, reason=report.get("reason"), id=report["id"],
                           isolated=report["isolated"], last_worker_calls=len(calls(case + "-last"))))
    for name in ("lost", "tampered"):
        check(sum(x["point"] == name for x in events) == 1, "unproven metadata fault")
    if mode == "eager":
        row, = [x for x in events if x["point"] == "launch"]
        check(row["misses"] and row["rank"] == 1 and row["tx"] == checks[-1]["id"] and row["hits"]
              and all(e["binary"] and e["parameters"]["TILE"] == 2048 for e in row["hits"]),
              "wrong tile did not run")
    else:
        row, = [x for x in events if x["point"] == "stale"]
        check(row["rank"] == 1 and row["tx"] == checks[-1]["id"] and row["replay"] > 0
              and hash_json(row["entries"]) == end["before"]["workers"][1]["entries"]
              and row["entries"][row["name"]] != -1, "missing real replay before stale response")
    check(all(x == ordinary[0] for x in ordinary), "ordinary output drift")
    cli(folder, "denied", "RECOVERY_REQUIRED")
    check(end["last"]["code"] == "RECOVERY_REQUIRED" and end["http"] == 503
          and end["last"]["frontends"][0]["admission"]["quarantined"], "unconfirmed isolation")
    return dict(status="PASS", session=session, proof=row, checks=checks, http=end["http"])


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("label")
    p.add_argument("--modes", nargs="+", choices=CFG["modes"], default=CFG["modes"])
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        for mode in args.modes:
            check(replay(args.verify / mode) == load(args.verify / (mode + ".json")), "different replay")
            print(mode, "PASS")
        return
    env, cache = environment()
    base = label_dir(args.label)
    base.mkdir()
    env["ASCEND_HOTRELOAD_LIGHT_AUDIT"] = "0"
    save(base / "lab.json", dict(policy=POLICY, lab=identity(env, cache), start_ns=time.time_ns()))
    for mode in args.modes:
        folder = base / mode
        root = folder / "active-fixture"
        root.mkdir(parents=True)
        fixture = root / "sitecustomize.py"
        fixture.write_bytes(FIXTURE.read_bytes())
        before = sha(fixture.read_bytes())
        (root / "case").write_text("none")
        sub = dict(env, HR_TEST_CURRENT_LIGHT=str(root), PYTHONPATH=str(root)+":"+env["PYTHONPATH"])
        proc = lab.launch("fx" + args.label + mode[0], mode, ROOT, sub)
        try:
            observe(mode, env, folder)
        finally:
            if proc.poll() is None:
                lab.stop(proc)
        save(root / "identity.json", dict(before=before, after=sha(fixture.read_bytes())))
        save(base / (mode + ".json"), replay(folder))
        print(mode, "PASS", flush=True)


if __name__ == "__main__":
    main()

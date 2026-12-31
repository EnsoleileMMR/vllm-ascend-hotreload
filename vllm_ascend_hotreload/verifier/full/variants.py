"""Trusted byte-exact fixture edits for an explicitly enrolled disposable worktree."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess

from .deploy import store
from ..model import digest
from ..session import confirm


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root, changes):
    base = Path(root).resolve(strict=True)
    if not (base/".git").exists():
        raise ValueError("expected an isolated Git edit tree")
    dirty = subprocess.check_output(["git", "-C", str(base), "status", "--porcelain", "-uno"])
    if dirty:
        raise ValueError("edit tree has changes")
    edits = []
    for item in changes:
        name = item["path"]
        path = (base/name).resolve(strict=True)
        if (not path.is_relative_to(base) or path != base/name or not path.is_file() or path.suffix != ".py"
                or path.stat().st_nlink != 1 or any(entry[0] == path for entry in edits)):
            raise ValueError("unsafe, shared or duplicate source path")
        before = path.read_bytes()
        tracked = subprocess.check_output(["git", "-C", str(base), "show", "HEAD:"+name])
        old, new = item["old"].encode(), item["new"].encode()
        if (tracked != before or not old or old == new or before.count(old) != 1
                or item.get("base_hash", sha(tracked)) != sha(before)):
            raise ValueError("fixture does not uniquely match the enrolled revision")
        after = before.replace(old, new)
        compile(after, name, "exec")
        edits.append((path, before, after))
    return edits


@contextmanager
def edited(root, changes):
    edits = prepare(root, changes)
    touched = []
    try:
        for path, old, new in edits:
            if path.read_bytes() != old:
                raise ValueError("source changed before fixture installation")
            path.write_bytes(new)
            touched.append((path, old, new))
        yield {item["path"]: {"before": sha(a), "after": sha(b)} for item, (_,a,b) in zip(changes, edits)}
    finally:
        conflicts = []
        for path, old, new in reversed(touched):
            # Never overwrite another writer, even on an exception.
            if path.read_bytes() != new:
                conflicts.append(str(path))
                continue
            path.write_bytes(old)
            if path.read_bytes() != old:
                conflicts.append(str(path))
        if conflicts:
            raise RuntimeError("could not restore test edits: " + ", ".join(conflicts))


def invoke(path, *args, env=None, cwd=None):
    proc = subprocess.run(["hr", *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=1600)
    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        raise ValueError("missing JSON CLI response, return code " + str(proc.returncode)) from exc
    store(path, payload)
    return payload


def check_trial(result, expected):
    from ...managed.planner import digest as plan_id
    if (result.get("code") != "TRIAL_RESTORED" or result.get("replayed") or not result["baseline_restored"]
            or result["base_revision"] != result["revision"]):
        raise ValueError("unverified trial: "+str(result.get("code")))
    outer = result["evidence"]
    receipt = outer.get("engine", outer)
    plan = result["plan"]
    if (plan["plan_id"] != plan_id({k:v for k,v in plan.items() if k != "plan_id"})
            or receipt["request_id"] != result["request_id"] or "benchmark" in receipt
            or receipt["verification"]["mode"] != "FULL" or
            not confirm(receipt, trial=True, contract=plan["verification"])):
        raise ValueError("FULL trial evidence was not reproducible")
    targets = receipt["verification"]["plan"]["targets"]
    names = {t["name"] for t in targets}
    if not set(expected["targets"]) <= names or not expected["targets"]:
        raise ValueError("different terminal, receiver or execution path")
    for name, shape in expected.get("parameters", {}).items():
        selected = [dict(t["parameters"]) for t in targets if t["name"] == name and t["kind"] == "triton"]
        if not selected or any(any(params.get(k) != x for k,x in shape.items()) for params in selected):
            raise ValueError("effective parameters differ from fixture")
    for w in receipt["restoration"]["workers"]:
        if w["active"] or w["lineage"] or w["probe_active"] or not w["graph"]["ready"]:
            raise ValueError("trial did not restore the pristine deployment")
    return {"status": "PASS", "evidence": digest(result), "plan": plan["plan_id"], "targets": sorted(names),
            "recaptured": plan["runtime"]["recapture"], "ranks": len(receipt["workers"])}


def trial(root, path, case, fixture, *, target, session, request_id, env=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    options = ["--target", target, "--session", session, "--expected-revision", "0", "--full"]
    if fixture.get("spec"):
        spec = path/"spec.json"
        store(spec, fixture["spec"])
        options += ["--spec", str(spec.resolve())]
    with edited(root, fixture.get("edits", [])) as manifest:
        store(path/"manifest.json", {"case": case, "files": manifest, "fixture": digest(fixture), "test_only": True})
        result = invoke(path/"trial.json", "try", *options, "--request-id", request_id, "--benchmark", "0",
                        env=env, cwd=root)
    audit = check_trial(result, fixture)
    store(path/"audit.json", audit)
    return audit

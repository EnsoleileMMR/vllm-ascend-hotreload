"""Rebuild exact historical snapshots from a trusted local Git object database.

No checkout, patch application, repository imports, network access or service
actions. A recognized edit still needs an independent running baseline.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from benchmarks.rsi_coverage import CASES, read
from vllm_ascend_hotreload.managed.changes import analyze_group
from vllm_ascend_hotreload.managed.restart import File, NeedsRebuild, Snapshot, analyze


def inspect_case(repo, case):
    base, target = case["base"], case["target"]
    if not all(re.fullmatch("[0-9a-f]{40}", key) for key in (base, target)):
        raise ValueError("case requires full commit IDs")

    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), *args],
                                       stderr=subprocess.PIPE, timeout=60, env=env)

    def commit(oid):
        head = git("cat-file", "commit", oid).split(b"\n\n", 1)[0].splitlines()
        return head[0].split()[1].decode(), [r[7:].decode() for r in head if r.startswith(b"parent ")]

    tree, _ = commit(base)
    end, parents = commit(target)
    if not parents or parents[0] != base:
        raise ValueError("case base must be the first parent")
    raw = git("diff-tree", "--no-commit-id", "--no-renames", "--raw", "--no-abbrev", "-r", "-z", base, target)
    records = raw.rstrip(b"\0").split(b"\0")
    if not raw or len(records) % 2 or len(records) > 512:
        raise ValueError("invalid or oversized change inventory")
    files = []
    total = 0

    def blob(oid):
        nonlocal total
        if oid == "0" * 40:
            return b""
        size = int(git("cat-file", "-s", oid))
        total += size
        if total > 64 * 1024**2:
            raise ValueError("history size budget exceeded")
        return git("cat-file", "blob", oid)

    for meta, path in zip(records[::2], records[1::2]):
        old, new, a, b, op = meta.decode().removeprefix(":").split()
        if op not in ("A", "M", "D") or any(mode not in ("000000", "100644", "100755") for mode in (old, new)):
            raise ValueError("non-regular history entry")
        if op == "M" and old != new:
            raise ValueError("executable bit change requires a build review")
        files.append(File(path.decode(), blob(a), blob(b),
                          {"A": "add", "M": "modify", "D": "delete"}[op]))
    files.sort(key=lambda row: row.path)
    if [f.path for f in files] != sorted(case["files"]):
        raise ValueError("complete history inventory differs")
    frozen = Snapshot(tree, tuple(files))
    if case.get("target_snapshot", frozen.id) != frozen.id:
        raise ValueError("historical snapshot mismatch")
    out = dict(case_id=case["id"], base=base, target=target, target_tree=end,
               target_snapshot=frozen.id, manifest=frozen.report(), tier="static")
    try:
        edits = analyze(frozen, allow_triton=True)
    except NeedsRebuild as exc:
        try:
            edits, bundle = analyze_group(frozen)
            out["launches"] = bundle["launches"]
        except NeedsRebuild as group:
            return {**out, "blockers": exc.report["blockers"], "joint_blockers": group.report["blockers"]}
    return {**out, "entries": [edit.module + "." + edit.qualname for edit, _ in edits]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("case_id", nargs="+")
    args = parser.parse_args()
    cases = {r["id"]: r for name in ("ascend", "vllm") for r in read(CASES / (name + ".json"))}
    for cid in args.case_id:
        try:
            result = inspect_case(args.repo, cases[cid])
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            parser.error(f"{cid}: {exc}")
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

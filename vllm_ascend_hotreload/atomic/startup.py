"""Explicit cold materialization. No route switching, no access to an editable checkout."""
from pathlib import Path
import os
import sys

from . import sources
from .protocol import require, Invalid
from ..rollback.store import Store, ENV, checksum
from ..managed.checkout import _git
from ..managed.ipc import MANAGED, encode, decode
from ..managed.restart import materialize

BOOT = "ASCEND_HOTRELOAD_CHECKPOINT_BOOT"
ALLOWED = {"--tensor-parallel-size", "-tp", "--dtype", "--quantization", "--max-model-len",
           "--max-num-seqs", "--max-num-batched-tokens", "--gpu-memory-utilization", "--seed",
           "--kv-cache-dtype", "--tokenizer", "--revision", "--tokenizer-revision", "--load-format"}
SWITCHES = {"--enforce-eager", "--no-enable-prefix-caching", "--disable-log-stats", "--trust-remote-code"}


def recipe(native):
    # Record only known non-secret options. Never persist or run a saved command line.
    result = {}
    for i, arg in enumerate(native[2:], 2):
        name, sep, value = arg.partition("=")
        name = name.replace("_", "-")
        if name in SWITCHES and not sep:
            result[name] = True
        if name in ALLOWED and (sep or i+1 < len(native)):
            result[name] = value if sep else native[i+1]
    return result


def prepare(session, env, workspace, native, key):
    require(ENV in env, "provide --store for a portable startup")
    store = Store(session)
    with store.pin(), store.connect() as db:
        doc = store.doc(db, key)
        snapshot = sources.read(store, db, doc, all_files=True)
        require(doc["startup"] == recipe(native), "start with the recorded model settings", "RESTART_REQUIRED")
        model = doc["environment"]["model"]
        require(len(native) >= 3 and native[2] == model["model"], "unexpected model", "DEPENDENCY_UNAVAILABLE")
        require(sources.dependencies(model, {}) == doc["dependencies"], "missing external assets",
                "DEPENDENCY_UNAVAILABLE")
        edit = Path(workspace).absolute() if workspace else session / "edit"
        require(edit.resolve() == edit and not edit.exists() and not edit.is_symlink()
                and not edit.is_relative_to(store.path), "choose a fresh edit directory")
        cold = session / "cold"
        materialize(snapshot, cold)
        # Export only the managed Python sources to the new, isolated editing baseline.
        edit.mkdir(mode=0o700)
        entries = {}
        for path, expected in doc["effective"].items():
            rel = sources.safe_name(path)
            target = edit / path
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            src = cold / rel
            require(src.resolve() == src and rel.as_posix() not in entries, "ambiguous source", "UNTRUSTED_SOURCE")
            block = src.read_bytes()
            require(checksum(block) == expected, "materialization mismatch", "CHECKPOINT_CORRUPT")
            with target.open("xb") as out:
                out.write(block)
            entries[rel.as_posix()] = expected
        _git(edit, "init", "--quiet", "--template=")
        _git(edit, "add", "-f", "--", ".")
        _git(edit, "commit", "--quiet", "--no-gpg-sign", "-m", "Checkpoint " + key)
        witness = encode(dict(id=key, entries=entries, environment=doc["environment"], content_id=doc["content_id"]))
        with (session / "startup.json").open("xb") as output:
            output.write(witness)
        env[BOOT] = checksum(witness)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(cold), env.get("PYTHONPATH"))))
        return str(edit)


def witness():
    session = Path(os.environ[MANAGED])
    raw = (session / "startup.json").read_bytes()
    require(checksum(raw) == os.environ[BOOT], "startup identity changed", "CHECKPOINT_CORRUPT")
    return session / "cold", decode(raw)


def origins():
    """Check all loaded managed Python modules without importing any lazy symbols."""
    base, doc = witness()
    bound = 0
    for rel, expected in doc["entries"].items():
        path = base / rel
        require(path.resolve(strict=True) == path and checksum(path.read_bytes()) == expected,
                "unexpected startup source", "UNTRUSTED_SOURCE")
        name = rel[:-3].replace("/", ".").removesuffix(".__init__")
        module = sys.modules.get(name)
        if module is None:
            continue
        actual = vars(module).get("__file__")
        require(actual and Path(actual).resolve(strict=True) == path, "module loaded elsewhere: " + name,
                "UNTRUSTED_SOURCE")
        bound += 1
    require(bound, "no managed modules loaded", "UNTRUSTED_SOURCE")
    return dict(checkpoint_id=doc["id"], content_id=doc["content_id"], bound=bound)


async def confirm(c):
    from ..live import transaction as tx
    if c is None:
        raise Invalid("checkpoint requires a managed TP service", "UNSUPPORTED")
    c.gate.open = False
    _, doc = witness()
    here = origins()
    rows = await tx.ranks(c, "status", {"checkpoint_origins": True})
    tx._healthy(c, rows)
    require(all(r["startup"]["content_id"] == here["content_id"]
                and r["startup"]["checkpoint_id"] == here["checkpoint_id"] for r in rows),
            "different checkpoint on a worker", "UNTRUSTED_SOURCE")
    require(doc["environment"] == sources.runtime(c, rows[0]["graph"]),
            "runtime, model or graph plan changed", "RESTART_REQUIRED")
    c._checkpoint_start = dict(here, ranks=[r["startup"] for r in rows], verification="UNVERIFIED")
    c.gate.open = True

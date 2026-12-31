"""Trusted local Worker replacements. Only a site and fingerprint cross RPC."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .sites import Binding

ENV = "ASCEND_HOTRELOAD_AGENT_HOOKS"
PREFIX = "worker_hook_"
ACTION = "agent_worker"


def _fingerprint(site, source):
    return hashlib.sha256(site.encode() + b"\0" + source).hexdigest()


def stage(target, session, site, file):
    from ..managed.ipc import directory, private

    if not re.fullmatch(r"s-[a-zA-Z0-9_-]+", session):
        raise ValueError("invalid controller session")
    folder = private(private(directory(target) / session) / "hooks")
    source = file.read_bytes()
    try:
        compile(source, str(file), "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise ValueError(str(exc)) from exc
    digest = _fingerprint(site, source)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(source)
    try:
        os.replace(temp, folder / (digest + ".py"))
    finally:
        temp.unlink(missing_ok=True)
    return {"kind": "python", "site": site, "variant": PREFIX + digest}


def load(site, variant):
    from ..managed.ipc import MANAGED, private

    session = os.environ.get(MANAGED)
    if not session or os.environ.get(ENV) != session:
        raise ValueError("Worker hooks require an Agent deployment")
    digest = variant.removeprefix(PREFIX)
    if not variant.startswith(PREFIX) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid Worker hook fingerprint")
    path = private(private(Path(session)) / "hooks") / (digest + ".py")
    source = path.read_bytes()
    if _fingerprint(site, source) != digest:
        raise ValueError("Worker hook changed after staging")
    return compile(source, str(path), "exec", dont_inherit=True)


def binding(worker, target, site, variant):
    # Prepare runs under the existing transaction fence. Never run the
    # factory during discovery, a dry run, or a stale-revision check.
    code = load(site, variant)
    namespace = {"__name__": variant, "__file__": code.co_filename}
    exec(code, namespace)  # noqa: S102 - trusted, session-local Agent code pinned to this site
    factory = namespace.get("build")
    if not callable(factory):
        raise TypeError("expected build(worker, owner, original)")
    candidate = factory(worker, target.owner, target.method)
    if not callable(candidate):
        raise TypeError("build must return a callable")
    return Binding(target, site, variant, digest=variant[len(PREFIX):],
                   replace=lambda original, *args, **kwargs: candidate(*args, **kwargs))


def run_action(participant, variant):
    """Run a trusted local action once on this rank, outside the binding planner."""
    from types import SimpleNamespace

    code = load(ACTION, variant)
    namespace = {"__name__": variant, "__file__": code.co_filename}
    exec(code, namespace)  # noqa: S102 - same private, session-pinned trust boundary as build()
    run = namespace.get("run")
    if not callable(run):
        raise TypeError("expected run(worker, tools)")
    tools = SimpleNamespace(
        state=vars(participant).setdefault("_agent_state", {}),
        runner=participant.runner, sites=participant.sites, graphs=participant.graphs,
        programs=participant.programs, snapshot=participant.status,
    )
    value = run(participant.worker, tools)
    # Never send Python objects through the engine transport. Reporting a
    # malformed return value must not trigger a second execution.
    try:
        raw = json.dumps(value, allow_nan=False, ensure_ascii=True)
        if len(raw) <= 16384:
            return {"value": json.loads(raw)}
    except (TypeError, ValueError, RecursionError):
        return {"result_error": "expected JSON-serializable result"}
    return {"result_error": "result exceeded 16 KiB"}

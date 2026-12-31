"""Agent client. Each public action sends one command, never a policy sequence."""
import asyncio
import os
import secrets
import stat
from uuid import uuid4

from .protocol import Invalid
from ..managed.cli import request
from ..managed.ipc import directory
from ..managed.planner import digest


def _owner(name, session):
    # Same-UID local IPC. Different agents sharing a Unix account can opt into
    # disjoint client namespaces. Do not print this capability in CLI output.
    key = digest([session, os.getenv("ASCEND_HOTRELOAD_CLIENT", "default")])
    path = directory(name) / (".tools-" + key)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
                raise Invalid("invalid client file")
            token = handle.read(65).decode("ascii")
        if len(token) != 64:
            raise Invalid("invalid client identity")
        return token
    token = secrets.token_hex(32)
    with os.fdopen(fd, "wb") as handle:
        handle.write(token.encode("ascii"))
    return token


class Client:
    def __init__(self, target, *, session=None, expected_revision=None, owner=None, protocol=2):
        if protocol not in (2, 3):
            raise Invalid("unknown tool protocol", "UNSUPPORTED_PROTOCOL")
        self.protocol = protocol
        self.target, self.session = target, session
        self.revision, self.owner = expected_revision, owner

    async def call(self, op, **options):
        if self.protocol == 3:
            from ..atomic.protocol import READ, SCHEMA, result, validate, owned, DECISIONS
        else:
            from .protocol import READ, SCHEMA, result, validate
        prefix = f"v{self.protocol}."
        rid = options.get("request_id")
        fields = {k: v for k, v in options.items() if v is not None}
        session = fields.pop("session", self.session)
        if self.revision is not None:
            fields.setdefault("expected_revision", self.revision)
        if op not in READ:
            rid = fields.setdefault("request_id", uuid4().hex)
        validate(op, fields)
        decision_sent = False

        def unavailable(reason):
            # The controller may have durably decided before our client socket
            # closed. Do not infer the gate state or dispatch another write.
            if decision_sent:
                return result(op, "COMMIT_UNKNOWN", target=self.target, request_id=rid,
                              session=session, instance=fields.get("instance"), tx_id=fields.get("tx_id"),
                              reason=reason, isolated=None, gate_open=None, receipt_id=rid)
            return result(op, "UNAVAILABLE", target=self.target, request_id=rid, session=session, reason=reason)

        try:
            if op not in READ:
                state = await request(self.target, prefix + "status", **({"session": session} if session else {}))
                if state.get("schema") != SCHEMA or state.get("code") != "STATUS":
                    if state.get("schema") == SCHEMA:
                        return dict(state, target=self.target, request_id=rid)
                    return result(op, "UNSUPPORTED_PROTOCOL", target=self.target, request_id=rid)
                if self.protocol == 3 and (fields.get("selection") or fields.get("hints")):
                    features = state.get("features") or {}
                    if (features.get("view_version") != 1
                            or not fields.get("selection", {}).keys() <= set(features.get("verify_selectors", ()))
                            or fields.get("hints") and not features.get("resolve_hints")
                            or op == "collect" and fields.get("reuse") and not features.get("rollback_reference")
                            or fields.get("source") == "base" and fields.get("selection", {}).get("parameters")
                            and not features.get("base_triton")
                            and any(not name.startswith("arg.") for name in fields["selection"]["parameters"])):
                        return result(op, "UNSUPPORTED_CAPABILITY", target=self.target, request_id=rid)
                session = state["session"]
                fields.setdefault("instance", state["instance"])
                if "expected_revision" not in fields:
                    fields.update(expected_revision=state["revision"], inferred_revision=True)
                if (owned(op, fields) if self.protocol == 3 else op in {"apply", "abort", "commit"} or fields.get("tx_id")):
                    fields["owner"] = self.owner or _owner(self.target, session)
            if session is not None:
                fields["session"] = session
            decision_sent = (op in DECISIONS and not fields.get("dry_run") if self.protocol == 3
                             else op in ("commit", "rollback.execute"))
            answer = await request(self.target, prefix + op, **fields)
            if answer.get("schema") != SCHEMA:
                if decision_sent:
                    return unavailable("unconfirmed controller response")
                code = "UNSUPPORTED_PROTOCOL" if answer.get("code") == "INVALID_ACTION" else "UNAVAILABLE"
                return result(op, code, target=self.target, session=session, request_id=rid)
            if decision_sent and (answer.get("request_id") != rid or answer.get("session") != session
                                  or answer.get("action") != op
                                  or answer.get("instance") not in (None, fields["instance"])):
                return unavailable("unrelated decision receipt")
            return dict(answer, target=self.target)
        except Invalid:
            raise
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ValueError, KeyError, TypeError, AttributeError) as exc:
            return unavailable(type(exc).__name__)

    async def status(self, *, tx_id=None, receipt_id=None):
        return await self.call("status", tx_id=tx_id, receipt_id=receipt_id)


class Diff(Client):
    async def inspect(self, spec=None, **options):
        return await self.call("diff", spec=spec, **options)


class Resolver(Client):
    async def resolve(self, diff_id, *, max_level="L2", **options):
        return await self.call("resolve", diff_id=diff_id, max_level=max_level, **options)


class Executor(Client):
    async def apply(self, plan_id, *, baseline_id=None, lease_ms=None, **options):
        return await self.call("apply", plan_id=plan_id, baseline_id=baseline_id, lease_ms=lease_ms, **options)

    async def commit(self, tx_id, **options):
        return await self.call("commit", tx_id=tx_id, **options)

    async def abort(self, tx_id, **options):
        return await self.call("abort", tx_id=tx_id, **options)


class Verifier(Client):
    async def _selected(self, op, checks, **options):
        if checks is not None:
            options["checks"] = list(checks)
        if self.protocol == 3:
            from ..verifier.v3.selection import pack
            op, options = pack(op, options)
        elif checks is None or any(options.get(k) is not None for k in (
                "binding", "execution", "parameters", "graph", "output", "performance",
                "resources", "recovery", "from_request", "compare_to")):
            raise Invalid("named observations require protocol=3", "UNSUPPORTED_PROTOCOL")
        return await self.call(op, **options)

    async def collect(self, checks=None, *, tx_id=None, inputs=None, baseline_id=None,
                      binding=False, execution=False, parameters=None, graph=None, output=None,
                      performance=None, resources=False, recovery=None, from_request=None, **options):
        selection = dict(binding=binding, execution=execution, parameters=parameters, graph=graph,
                         output=output, performance=performance, resources=resources,
                         recovery=recovery, from_request=from_request)
        return await self._selected("collect", checks, tx_id=tx_id, inputs=inputs, baseline_id=baseline_id,
                                    **{k: v for k, v in selection.items() if v is not None and v is not False},
                                    **options)

    async def baseline(self, plan_id=None, inputs=None, **options):
        return await self.call("baseline", plan_id=plan_id, inputs=inputs, **options)

    async def arm(self, checks=None, *, graph=None, parameters=None, **options):
        return await self._selected("arm", checks, graph=graph, parameters=parameters, **options)

    async def import_reference(self, checkpoint_id, reference_id, **options):
        return await self.call("import_reference", checkpoint_id=checkpoint_id, reference_id=reference_id, **options)

    async def recorded(self, evidence_id, checks=None, *, compare_to=None, **options):
        return await self._selected("recorded", checks, evidence_id=evidence_id, compare_to=compare_to, **options)

    async def last(self, *, detail=False):
        return await self.call("last", detail=detail)


class Rollback(Client):
    @property
    def checkpoints(self):
        from ..atomic.checkpoint_client import Checkpoints
        return Checkpoints(self)

    async def status(self):
        return await self.call("rollback.status")

    async def info(self):
        return await self.call("rollback.info")

    async def preflight(self, **options):
        return await self.call("rollback.preflight", **options)

    async def rollback(self, *, parent_id=None, **options):
        return await self.call("rollback.execute", parent_id=parent_id, **options)

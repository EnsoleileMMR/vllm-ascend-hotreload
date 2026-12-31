"""Worker-local ownership of device programs across prepared, live and undo versions.

All mutation happens in a drained Worker RPC. No process-wide CANN or Triton
hooks and no background finalizers. An observed handle is not an owned handle.
"""
import ctypes as ct
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from weakref import ProxyTypes, WeakValueDictionary, getweakrefs

_preparing = ContextVar("hr_programs", default=None)
_DRIVER_ERRORS = (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError, ct.ArgumentError)


def preparing():
    return _preparing.get()


class Cann:
    """Only APIs with a matching explicit destruction contract are used here."""

    def __init__(self):
        api = ct.CDLL("libascendcl.so")
        ptr = ct.c_void_p
        out = ct.POINTER(ptr)
        for name, signature in {
            "aclrtGetCurrentContext": [out],
            "aclrtBinaryLoadFromData": [ptr, ct.c_size_t, ptr, out],
            "aclrtBinaryGetFunction": [ptr, ct.c_char_p, out],
            "aclrtBinaryGetDevAddress": [ptr, out, ct.POINTER(ct.c_size_t)],
            "aclrtBinaryUnLoad": [ptr],
        }.items():
            fn = getattr(api, name)
            fn.argtypes, fn.restype = signature, ct.c_int
        self.api = api

    def _call(self, name, *args):
        status = getattr(self.api, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed ({status})")

    def context(self):
        import torch
        ctx = ct.c_void_p()
        self._call("aclrtGetCurrentContext", ct.byref(ctx))
        if not ctx.value:
            raise RuntimeError("no current CANN context")
        return os.getpid(), torch.npu.current_device(), ctx.value

    def load(self, data):
        # CANN reads a naturally aligned host buffer at load time.
        buf = ct.create_string_buffer(len(data) + 255)
        start = (ct.addressof(buf) + 255) & ~255
        ct.memmove(start, data, len(data))
        handle = ct.c_void_p()
        self._call("aclrtBinaryLoadFromData", start, len(data), None, ct.byref(handle))
        if not handle.value:
            raise RuntimeError("empty CANN binary handle")
        return handle.value

    def lookup(self, handle, symbol):
        fn = ct.c_void_p()
        self._call("aclrtBinaryGetFunction", handle, symbol.encode("ascii"), ct.byref(fn))
        if not fn.value:
            raise RuntimeError("empty CANN function handle")
        return fn.value

    def location(self, handle):
        addr, size = ct.c_void_p(), ct.c_size_t()
        self._call("aclrtBinaryGetDevAddress", handle, ct.byref(addr), ct.byref(size))
        if not addr.value or not size.value:
            raise RuntimeError("empty CANN device program")
        return addr.value, size.value

    def attest_split(self, program, symbol):
        """Correlate a generated AIV entry with the program owned by this Worker."""
        ptr, size = ct.c_void_p, ct.c_size_t
        for name, signature in {
            "aclrtFunctionGetBinary": [ptr, ct.POINTER(ptr)],
            "aclrtGetFunctionName": [ptr, ct.c_uint32, ct.c_char_p],
            "aclrtGetFunctionSize": [ptr, ct.POINTER(size), ct.POINTER(size)],
            "aclrtGetFunctionAddr": [ptr, ct.POINTER(ptr), ct.POINTER(ptr)],
        }.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = signature, ct.c_int
        owner, actual = ptr(), ct.create_string_buffer(256)
        cube, vector, cube_size, vector_size = ptr(), ptr(), size(), size()
        f = program.function
        self._call("aclrtFunctionGetBinary", f, ct.byref(owner))
        self._call("aclrtGetFunctionName", f, len(actual), actual)
        self._call("aclrtGetFunctionSize", f, ct.byref(cube_size), ct.byref(vector_size))
        self._call("aclrtGetFunctionAddr", f, ct.byref(cube), ct.byref(vector))
        base, extent = program.location
        if (self.context() != program.context or owner.value != program.handle
                or actual.value != symbol.encode("ascii") or cube.value or cube_size.value
                or not vector.value or not vector_size.value or vector.value < base
                or vector.value + vector_size.value > base + extent):
            raise RuntimeError("CANN function does not match the owned AIV program")
        return vector_size.value

    def synchronize(self):
        import torch
        torch.npu.synchronize()

    def unload(self, handle):
        self._call("aclrtBinaryUnLoad", handle)


@dataclass(eq=False)
class Program:
    kind: str
    sequence: int
    digest: str
    context: tuple
    handle: int
    location: tuple = ()
    function: int = 0
    reason: str = ""
    compiled: object = None
    views: WeakValueDictionary | None = None
    variant: str = "native"
    dispatch_key: str = ""
    verified_calls: int = 0
    recorded_calls: int = 0
    descriptors: Counter = field(default_factory=Counter)
    retired_with: int = 0
    launcher: str | None = None
    needs_drain: bool = False
    split: dict = field(default_factory=dict)

    @property
    def pending_reason(self):
        # A failed fence blocks admission even when the handle later drifts.
        return "queue_not_drained" if self.needs_drain else self.reason

    def referenced(self):
        return bool(self.views) or self.compiled is not None and self.compiled() is not None

    def observe_view(self, kernel):
        """Only a real weak proxy expires with its target. Track independent views too."""
        source = self.compiled()
        if source is not None and type(kernel) in ProxyTypes and any(r is kernel for r in getweakrefs(source)):
            return True
        if self.views is None:
            self.views = WeakValueDictionary()
        try:
            self.views[id(kernel)] = kernel
        except TypeError:
            # This object exposes the same live handles but its death cannot
            # be observed. Never unload it based on the original alone.
            self.reason = "external_handle"
            return False
        return (source is not None and getattr(source, "src", None) is not None
                and getattr(source, "src", None) is getattr(kernel, "src", None))

    def verified(self, capture, trace=None):
        self.verified_calls += 1
        self.recorded_calls += int(bool(capture))
        current = getattr(trace, "current", None)
        if capture and current and current[0] and getattr(trace, "reference", None) is None:
            label = current[1]
            if isinstance(label, tuple):
                # A driver can introduce new descriptors or same-size
                # collisions. Never put an unresolved key in a Worker receipt.
                trace.defer_program(self.descriptors, label)
            else:
                self.descriptors[label] += 1

    def receipt(self, graph):
        return {"load": self.sequence, "kind": self.kind, "sha256": self.digest, "graph": graph,
                "dispatch_key": self.dispatch_key, "variant": self.variant,
                "descriptors": dict(self.descriptors), **self.split,
                "verified_calls": self.verified_calls, "recorded_calls": self.recorded_calls}


class Entry:
    """A Python binding never owns a raw pointer past program retirement."""

    def __init__(self, host, program, blocks):
        self.host, self.program, self.blocks = host, program, blocks

    def __call__(self, *args, **kwargs):
        if not self.program.function:
            raise RuntimeError("retired device program")
        return self.host(self.program.function, self.blocks, *args, **kwargs)


class Revision:
    """One preparation can cover multiple files, imports, launches and graphs."""

    def __init__(self, registry, tx=None):
        self.registry = registry
        self.tx = tx
        self.native = {}
        self.programs = []
        self.kernels = []
        self.compiled = {}
        self.private_jit = set()
        self.external_jit = WeakValueDictionary()
        self.borrowed = Counter()
        self.graph = None
        self.retired = False

    def borrow_jit(self, launcher, kernel, reason):
        """An external result excuses only that dispatch, never a whole revision."""
        self.borrowed[reason] += 1
        try:
            self.external_jit[launcher, id(kernel)] = kernel
        except TypeError:
            # Opaque results cannot be tracked by object identity. Leave the
            # launcher to its backend until it transfers a private program.
            if not any(p.launcher == launcher for p in self.compiled.values()):
                self.private_jit.discard(launcher)

    def take_jit(self, kernel, ref, context, variant="single", launcher=None):
        # A graph recorded before a later specialization pins the whole
        # revision. No cross-revision de-duplication by binary address.
        try:
            driver = self.registry.driver
            if self.retired or context != driver.context():
                self.borrow_jit(launcher, kernel, "changed_context")
                return
            location = driver.location(kernel.module)
            digest = sha256(kernel.kernel).hexdigest()
        except _DRIVER_ERRORS:
            self.borrow_jit(launcher, kernel, "unverified_binary")
            return
        program = self.registry.enroll(self, "triton", digest, context, kernel.module)
        program.location = location
        function = getattr(kernel, "function", None)
        if type(function) is int:
            program.function = function
        program.compiled = ref
        program.variant = variant
        program.launcher = launcher
        self.private_jit.add(launcher)
        key = getattr(kernel, "hash", None)
        if isinstance(key, (str, bytes)):
            program.dispatch_key = sha256(key.encode() if isinstance(key, str) else key).hexdigest()
        self.compiled[id(kernel)] = program

    def verified_jit(self, kernel, capture, trace=None, launcher=None):
        """A private launcher must dispatch its own specialization or a known loan."""
        if self.retired:
            return False
        program = self.compiled.get(id(kernel))
        if program is not None and program.compiled() is kernel:
            if program.launcher is not None and program.launcher != launcher:
                return self.external_jit.get((launcher, id(kernel))) is kernel
            if (program.handle != getattr(kernel, "module", None)
                    or program.function and program.function != getattr(kernel, "function", None)):
                return False
            program.verified(capture, trace)
            return True
        owner = launcher if launcher in self.private_jit else None
        if owner not in self.private_jit or self.external_jit.get((owner, id(kernel))) is kernel:
            return True
        # Executors can forward a view of a live CompiledKernel. A hash or
        # device address alone does not establish which load actually ran.
        module, function = getattr(kernel, "module", None), getattr(kernel, "function", None)
        if type(module) is int and type(function) is int and module and function:
            for p in self.compiled.values():
                if p.launcher != owner or p.handle != module or p.function != function:
                    continue
                source = p.compiled()
                if (p.observe_view(kernel) and source is not None and getattr(source, "module", None) == module
                        and getattr(source, "function", None) == function and p.dispatch_key
                        and getattr(source, "hash", None) == getattr(kernel, "hash", None)):
                    p.verified(capture, trace)
                    return True
        return False

    def bind(self, host, row, binary):
        desc = row["program"]
        key = row["sha256"]
        if self.retired or sha256(binary).hexdigest() != desc["binary_sha256"]:
            raise ValueError("invalid device program")
        if key not in self.native:
            driver = self.registry.driver
            context = driver.context()
            handle = driver.load(binary)
            # Enroll before querying the symbol, so a failed lookup is reversible.
            program = self.registry.enroll(self, "native", desc["binary_sha256"], context, handle)
            program.dispatch_key = key
            program.location = driver.location(handle)
            program.function = driver.lookup(handle, desc["symbol"])
            if row.get("binding") == "ascend-split":
                size = driver.attest_split(program, desc["symbol"])
                program.split = {"symbol": desc["symbol"], "host_sha256": desc["host_sha256"],
                                 "function_bytes": size}
            self.native[key] = program
        return Entry(host, self.native[key], desc["blocks"])


def _owners(patches):
    return {rev for patch in patches if (rev := getattr(patch, "_programs", None)) is not None}


def active_bindings(current):
    """Iterate all current dispatch receipts locally, without expanding the RPC report."""
    for revision in _owners([current]):
        for program in revision.programs:
            yield program.receipt(revision.graph)


def verify_bindings(rows, joint):
    """Check every loaded program, including loads beyond the RPC sample."""
    native = set(joint.get("native", {}).values())
    dispatches = Counter()
    counts = {"checked": 0, "used": 0, "captured": 0}
    for row in rows:
        key = row["dispatch_key"]
        calls, recorded = row["verified_calls"], row["recorded_calls"]
        if not (0 <= recorded <= calls and (not recorded or row["graph"] is not None)):
            raise ValueError("missing device program graph owner")
        for label, hits in row.get("descriptors", {}).items():
            paths = joint.get("paths", {}).get("capture", {}).get(label, {})
            if not 0 < hits <= sum(path.get(key, 0) for path in paths.values()):
                raise ValueError("program is missing from the captured execution path")
        if row["kind"] == "native":
            if not calls or key not in native:
                raise ValueError("unverified native program")
        else:
            dispatches[key] += calls
            if dispatches[key] > joint.get("binaries", {}).get(key, 0):
                raise ValueError("unverified Triton program")
        # Triton may load both variants of a BatchKernel and dispatch only one.
        counts["checked"] += 1
        counts["used"] += calls > 0
        counts["captured"] += recorded > 0
    return counts


def _pending(programs):
    # A location describes device code only, not the Host image or allocator
    # workspace. Keep unknown sizes separate from a measured zero.
    return {
        "pending": dict(Counter(p.pending_reason for p in programs)),
        "pending_code_bytes": sum(p.location[1] for p in programs if p.location),
        "pending_unknown": sum(not p.location for p in programs),
    }


class _Retired:
    """Last removal only. Neither the revision nor its programs are retained."""

    def __init__(self, revision):
        self.tx = revision.tx
        self.borrowed = revision.borrowed.copy()
        self.opened = Counter(p.kind for p in revision.programs)
        self.closed = Counter()
        self.loads = tuple(p.sequence for p in revision.programs[:32])
        # Programs of two live revisions may specialize in any order. A range
        # of load numbers (or a reused digest or device address) is not a key.
        self.key = self.loads[0] if self.loads else 0

    def report(self, pending):
        private = sorted((p for p in pending if p.retired_with == self.key), key=lambda p: p.sequence)
        if self.opened != self.closed + Counter(p.kind for p in private):
            raise RuntimeError("retired revision lost a device program")
        return {"tx": self.tx, "opened": dict(self.opened), "closed": dict(self.closed),
                "loads": list(self.loads), "omitted_loads": sum(self.opened.values()) - len(self.loads),
                "pending_loads": [{"load": p.sequence, "kind": p.kind, "reason": p.pending_reason} for p in private[:32]],
                "omitted_pending_loads": max(0, len(private) - 32),
                "framework_managed": dict(self.borrowed), **_pending(private)}


class Registry:
    """Index only leases issued to this Worker. Never discover owners by address."""

    def __init__(self, driver=None):
        self._driver = driver
        self.opened = Counter()
        self.closed = Counter()
        self.borrowed = Counter()
        self.pending = set()
        self.pinned = set()
        self.generation = 0
        self._retired = None

    @property
    def driver(self):
        if self._driver is None:
            self._driver = Cann()
        return self._driver

    def enroll(self, revision, kind, digest, context, handle):
        self.opened[kind] += 1
        program = Program(kind, sum(self.opened.values()), digest, context, handle)
        revision.programs.append(program)
        return program

    @contextmanager
    def prepare(self, worker, tx=None):
        # A preparation can fail before assigning worker.tx or loading a
        # single program. Never report a previous trial as its cleanup.
        self._retired = None
        revision = Revision(self, tx)
        token = _preparing.set(revision)
        try:
            yield
        finally:
            _preparing.reset(token)
            if revision.programs or revision.kernels or revision.borrowed:
                # A failure before assigning a transaction cannot be cleaned
                # up by the coordinator's subsequent abort.
                if worker.pending is not None and worker.tx is not None:
                    if revision.tx is None:
                        revision.tx = worker.tx
                    worker.pending._programs = revision
                else:
                    self._discard(revision)

    @contextmanager
    def capture(self, patches):
        # A partial capture can already contain any of these programs. Keep
        # both generations pinned on exception until a proven graph restore.
        owners = _owners(patches)
        self.generation += 1
        self.pinned.update(owners)
        for revision in owners:
            revision.graph = self.generation
            for program in revision.programs:
                program.descriptors.clear()
        yield
        # Graphs.recapture / restore_trial verifies release, aliases and pool
        # identity and synchronizes all queues before returning.
        for revision in self.pinned - owners:
            revision.graph = None
        self.pinned = owners

    def retire_anchor(self, removed, parent, child):
        """Retire the unreachable undo generation, after the all-rank barrier."""
        if (not getattr(removed, "anchored", False) or not getattr(parent, "anchored", False)
                or not child.covers(parent) or not child._owned()):
            raise RuntimeError("unverified ancestor retirement")
        for revision in _owners([removed]) - _owners([parent, child]):
            if revision in self.pinned:
                raise RuntimeError("ancestor program still owned by a graph")
            # A retained module or alias can share a JIT object even if the
            # revision records differ. Never expire a live launcher in place.
            hidden = {id(k) for k, _ in revision.kernels}
            for patch in (parent, child):
                if patch.joint and any(id(obj) in hidden or id(value) in hidden
                                       for obj, _, value in patch.joint.guards.values()):
                    raise RuntimeError("shared launcher still owned by a retained binding")
            self._discard(revision)

    def retire(self, removed, live):
        owners = _owners([removed]) - _owners(live)
        if removed is not None and not owners:
            self._retired = None
        for revision in owners:
            if revision in self.pinned or getattr(removed, "installed", False):
                raise RuntimeError("retiring a program still referenced by a binding or graph")
            self._discard(revision)

    def _discard(self, revision):
        if revision.retired:
            return
        revision.retired = True
        if revision.kernels:
            from .triton_programs import detach
            detach(revision)
        self.borrowed.update(revision.borrowed)
        self._retired = _Retired(revision)
        for program in revision.programs:
            program.function = 0
            program.retired_with = self._retired.key
            program.descriptors.clear()
            self.pending.add(program)
        revision.native.clear()
        revision.compiled.clear()
        revision.private_jit.clear()
        revision.external_jit.clear()
        if any(p.referenced() for p in revision.programs):
            # Backend launch caches may form cycles. Run at most one collection
            # here, only for retired private kernels, never on request dispatch.
            import gc
            gc.collect()
        revision.programs.clear()
        self.collect()

    def collect(self):
        """Only at a safe point. Never retry a possibly completed CANN unload."""
        if not self.pending:
            return
        try:
            context = self.driver.context()
        except _DRIVER_ERRORS:
            context = None
        # Context and binary ownership can become unverifiable independently
        # of a failed device fence. Only a fence in the original context clears it.
        retry = [p for p in self.pending if p.needs_drain and p.context == context]
        ready = []
        for program in self.pending:
            if program.reason in ("unload_failed", "identity_changed", "external_handle"):
                continue
            if program.referenced():
                program.reason = "triton_reference"
                continue
            try:
                if context != program.context:
                    program.reason = "different_context" if context is not None else "identity_unverified"
                    continue
                if program.location and self.driver.location(program.handle) != program.location:
                    program.reason = "identity_changed"
                    continue
                ready.append(program)
            except _DRIVER_ERRORS:
                program.reason = "identity_unverified"
        if not ready and not retry:
            return
        try:
            self.driver.synchronize()
        except _DRIVER_ERRORS:
            for program in ready:
                program.needs_drain = True
            return
        for program in retry:
            program.needs_drain = False
        for program in ready:
            try:
                self.driver.unload(program.handle)
            except _DRIVER_ERRORS:
                program.reason = "unload_failed"
                continue
            self.closed[program.kind] += 1
            if self._retired is not None and program.retired_with == self._retired.key:
                self._retired.closed[program.kind] += 1
            program.handle = 0
            self.pending.remove(program)

    def backlog(self):
        # Framework ownership events are not a count of outstanding binaries.
        # Once observed at retirement, use runtime pressure for admission.
        return {**_pending(self.pending), "framework_managed": dict(self.borrowed)}

    def report(self, current, history, staged):
        active = _owners([current])
        staging = _owners([staged]) - active
        rollback = _owners(history) - active - staging
        live = {p for r in active | staging | rollback | self.pinned for p in r.programs}
        resident = Counter(p.kind for p in live | self.pending)
        if self.opened != self.closed + resident:
            raise RuntimeError("device program ledger lost a live handle")
        borrowed = self.borrowed.copy()
        for revision in active | staging | rollback | self.pinned:
            borrowed.update(revision.borrowed)
        return {
            "generation": self.generation,
            "active_tx": getattr(getattr(current, "_programs", None), "tx", None),
            "opened": dict(self.opened), "closed": dict(self.closed),
            "active": sum(len(r.programs) for r in active),
            "staged": sum(len(r.programs) for r in staging),
            "rollback": sum(len(r.programs) for r in rollback),
            "graph_pinned": sum(len(r.programs) for r in self.pinned),
            **_pending(self.pending),
            "retired": self._retired.report(self.pending) if self._retired is not None else None,
            "framework_managed": dict(borrowed),
            "live": dict(resident),
            "device_code_bytes": sum(p.location[1] for p in live | self.pending if p.location),
            "bindings": [p.receipt(r.graph) for r in active for p in r.programs[:32]],
            "omitted_bindings": sum(max(0, len(r.programs) - 32) for r in active),
        }

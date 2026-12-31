"""Reversible installation at declared Python -> Triton call sites.

The engine owner must drain the rank before install/restore, rebuild any
captured graphs afterwards and verify execution before resuming requests.
Aliases are resolved by identity in explicitly declared namespaces. Compiled
callers, arbitrary closures and already-recorded graphs are outside this API.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import FunctionType, ModuleType
from typing import Any, Callable
import json
import sys
import threading
from functools import partial

from .triton_variants import NumericalMismatch, catalog


def variants() -> dict[str, list[str]]:
    """Known recipes, not evidence that the running model uses any of them."""
    return {site: list(entry.variants) for site, entry in catalog().items()}


def active_variants() -> dict[str, list[str]]:
    """Read loaded owners only. No imports, launches or device initialization."""
    result = {}
    for site, entry in catalog().items():
        owner = sys.modules.get(entry.module)
        if owner and all(callable(getattr(vars(owner).get(k), "__getitem__", None)) for k in entry.kernels):
            result[site] = list(entry.variants)
    return result


def in_model(site: str, *, runner=None) -> bool:
    """Never infer graph membership from an unrecognized name."""
    entry = catalog().get(site) if isinstance(site, str) else None
    if not entry:
        raise ValueError("unknown Triton site")
    if entry.in_model or runner is None:
        return entry.in_model
    owner = sys.modules.get(entry.module)
    if owner is None:
        raise ValueError("Triton owner is no longer loaded")
    return _model_uses_owner(runner, owner, entry.kernels)


def _model_uses_owner(runner, owner, symbols):
    """Widen a normally eager recipe if a live layer holds its launch path.

    A module reference deliberately covers sibling launchers. Never narrow a
    graph recipe, import a module or invoke a layer/property during planning.
    """
    from .live.graph_runtime import model_root, registered_layers

    namespace = vars(owner)
    targets = {id(namespace[key]) for key in symbols}
    functions = [f for f in namespace.values()
                 if type(f) is FunctionType and f.__globals__ is namespace]
    # Follow local wrapper chains backwards, including imported aliases.
    while True:
        before = len(targets)
        for fn in functions:
            if any(id(namespace[name]) in targets for name in fn.__code__.co_names if name in namespace):
                targets.add(id(fn))
        if len(targets) == before:
            break
    targets.add(id(owner))
    seen = set()
    root = model_root(runner)
    if root is None:
        return False
    for _, layer, fields in registered_layers(root):
        if any(id(value) in targets for value in fields.values()):
            return True
        for cls in type(layer).__mro__:
            if cls in seen:
                continue
            seen.add(cls)
            for fn in vars(cls).values():
                if type(fn) in (staticmethod, classmethod):
                    fn = fn.__func__
                if id(fn) in targets:
                    return True
                if type(fn) is FunctionType and any(
                        id(fn.__globals__[name]) in targets
                        for name in fn.__code__.co_names if name in fn.__globals__):
                    return True
    return False


def private_caller(owner, launchers, *names):
    """Probe candidates through an isolated copy of the Python launch chain."""
    scope = dict(vars(owner), **launchers)
    for name in names:
        fn = scope[name]
        if fn.__globals__ is not vars(owner):
            raise ValueError("Triton probe caller is not defined in the declared owner")
        copied = FunctionType(fn.__code__, scope, name, fn.__defaults__, fn.__closure__)
        copied.__kwdefaults__ = fn.__kwdefaults__
        scope[name] = copied
    return scope[names[0]]


@dataclass(frozen=True)
class Launch:
    """One reviewed kernel launcher, including its original JIT signature."""

    owner: ModuleType
    symbol: str
    caller: str
    arguments: tuple[str, ...]
    invoke: Callable[..., Any]
    aliases: tuple[ModuleType, ...] = ()
    outputs: tuple[int, ...] = ()
    # Only names known to be shape-independent in the native caller.
    parent_constants: tuple[str, ...] = ()

    def guarded(self, grid, args, meta):
        """Observe 256-element guards on both sides of each preflight output."""
        args = list(args)
        windows = []
        for index in self.outputs:
            output = args[index]
            if not output.is_contiguous():
                raise ValueError("probe requires a contiguous output buffer")
            storage = output.new_full((output.numel() + 512,), -73)
            args[index] = storage[256:-256].view_as(output)
            windows.append((output, storage, args[index]))
        compiled = self.invoke(grid, *args, **meta)
        for output, storage, result in windows:
            if not storage[:256].eq(-73).all().item() or not storage[-256:].eq(-73).all().item():
                raise ValueError("Triton preflight output sentinel damaged")
            output.copy_(result)
        return compiled

    def resolve(self):
        namespace = vars(self.owner)
        fn = namespace.get(self.caller)
        kernel = namespace.get(self.symbol)
        if (
            getattr(fn, "__globals__", None) is not namespace
            or self.symbol not in fn.__code__.co_names
            or not callable(getattr(kernel, "__getitem__", None))
            or tuple(getattr(kernel, "arg_names", ())) != self.arguments
        ):
            raise ValueError(f"unsupported Triton call site: {self.owner.__name__}.{self.symbol}")
        return kernel


class _Launcher:
    """Keep the upstream launch syntax kernel[grid](*args, **meta)."""

    def __init__(self, owner: KernelPatch, target: Launch):
        self.patch = owner
        self.target = target

    def __getitem__(self, grid):
        def invoke(*args, **meta):
            patch = self.patch
            if patch.sealed or not (patch.installed or patch._probing):
                raise RuntimeError("retired Triton binding")
            if patch._watch is not None:
                patch._watch.local.symbol = self.target.symbol
            if patch._probing and self.target.parent_constants:
                # The private copy calls the same native launcher with the original
                # ABI. Learn its actual constants before the candidate adapter
                # transforms the arguments, independently on every Worker.
                values = dict(zip(self.target.arguments, args))
                values.update(meta)
                params = {k: values.get(k) for k in self.target.parent_constants}
                if (any(type(v) is not int for v in params.values())
                        or patch.parent_parameters.setdefault(self.target.symbol, params) != params):
                    raise ValueError("native launch constants absent or shape-dependent")
            if patch._probing and self.target.outputs:
                compiled = self.target.guarded(grid, args, meta)
            else:
                compiled = self.target.invoke(grid, *args, **meta)
            patch._record(self.target.symbol, args[0], compiled)
            return compiled

        return invoke


class _Published:
    """Serve the validated invoke function without an event, counter or branch."""

    def __init__(self, target):
        self.target = target

    def __getitem__(self, grid):
        return partial(self.target.invoke, grid)


_mutation = threading.RLock()


class KernelPatch:
    """One rank-local patch. The caller owns the transaction and old graphs."""

    def __init__(self, site: str, variant: str, targets: list[Launch], digest: str, capture: Callable):
        if not targets:
            raise ValueError("empty Triton recipe")
        self.site = site
        self.variant = variant
        self.digest = digest
        self.installed = self._probing = self._validated = False
        self._capture = capture
        self.sealed = False
        self.fixed_dispatch = False
        self._watch = None
        self._proof = {}
        self._bindings = []
        self._modules = {}
        self._scopes = []
        self._callers = []
        self._launchers = {}
        self.parent_parameters = {}
        self._probes = Counter()
        self._calls = Counter()
        self._captures = Counter()
        self._shapes = Counter()
        self._binaries = Counter()
        self._probe_binaries = Counter()
        self._private_binaries = None
        self._worker_probe = None
        self._unidentified = 0
        self._verification_finished = False
        self.edited_symbol = None
        self.rebuilt_chain = ()
        self.prepare_ms = 0.0
        slots = set()
        for target in targets:
            original = target.resolve()
            launcher = _Launcher(self, target)
            if target.symbol in self._launchers:
                raise ValueError("duplicate Triton target")
            self._launchers[target.symbol] = launcher
            self._callers.append((target.owner, target.caller, vars(target.owner)[target.caller]))
            for module in (target.owner, *target.aliases):
                name = module.__name__
                if sys.modules.get(name) is module or name.startswith(("vllm.", "vllm_ascend.")):
                    self._modules[name] = module
                names = {key for key, value in vars(module).copy().items() if value is original}
                self._scopes.append((module, names, original, launcher))
                for name in sorted(names):
                    slot = (id(module), name)
                    if slot in slots:
                        raise ValueError("overlapping Triton aliases")
                    slots.add(slot)
                    self._bindings.append((module, name, original, launcher))

    def _record(self, symbol: str, tensor, compiled) -> None:
        if self._probing:
            self._probes[symbol] += 1
        else:
            self._calls[symbol] += 1
            # Never synchronize a device or copy a tensor during graph recording.
            if self._capture():
                self._captures[symbol] += 1
            shape = "x".join(map(str, getattr(tensor, "shape", ())))
            self._shapes[shape if shape in self._shapes or len(self._shapes) < 32 else "other"] += 1
        binary = getattr(compiled, "hash", None)
        if not isinstance(binary, (str, bytes)) or not binary.strip():
            self._unidentified += 1
        else:
            cache = self._probe_binaries if self._probing else self._binaries
            cache[str(binary)] += 1

    def _record_private(self, symbol, tensor, compiled):
        """Verify only the changed launcher's actual dispatch while drained."""
        if symbol == self.edited_symbol and not self._probing:
            from .live.paths import dispatched_program
            compiled = dispatched_program(compiled)
            binary = getattr(compiled, "hash", None)
            if (not isinstance(binary, (str, bytes)) or not binary.strip()
                    or not self._programs.verified_jit(compiled, self._capture(), launcher=symbol)):
                self._unidentified += 1
                return
            raw = binary.encode() if isinstance(binary, str) else binary
            self._private_binaries[sha256(raw).hexdigest()] += 1
        KernelPatch._record(self, symbol, tensor, compiled)

    def validate(self, probe: Callable):
        """Exercise private candidates without writing into live call sites."""
        if self._probing or self.installed:
            raise RuntimeError("validation requires an uninstalled candidate")
        self._validated = False
        self.parent_parameters.clear()
        self._probes.clear()
        self._probe_binaries.clear()
        self._probing = True
        try:
            probe(dict(self._launchers))
        finally:
            self._probing = False
        if not self._probes:
            raise ValueError("preflight did not launch a candidate")
        if set(self._probes) != set(self._launchers):
            raise ValueError("preflight missed a declared Triton branch")
        self._validated = True

    def _drift(self):
        for name, module in self._modules.items():
            if sys.modules.get(name) is not module:
                return name
        # An importer outside the declared namespaces is a stale reference.
        # Do not silently broaden the patch to arbitrary loaded modules.
        identities = {id(obj) for _, _, original, replacement in self._bindings
                      for obj in (original, replacement)}
        declared = {(id(mod), key) for mod, key, _, _ in self._bindings}
        pair = self._bindings[0][2:] if len(identities) == 2 and self._bindings else None
        for name, mod in sys.modules.copy().items():
            if not name.startswith(("vllm.", "vllm_ascend.")) or type(mod) is not ModuleType:
                continue
            if pair is not None:
                before, after = pair
                for key, value in vars(mod).copy().items():
                    if (value is before or value is after) and (id(mod), key) not in declared:
                        return f"{name}.{key}"
            else:
                for key, value in vars(mod).copy().items():
                    if id(value) in identities and (id(mod), key) not in declared:
                        return f"{name}.{key}"
        for module, key, wrapper in self._callers:
            if vars(module).get(key) is not wrapper:
                return f"{module.__name__}.{key}"
        for module, key, original, replacement in self._bindings:
            if vars(module).get(key) is not (replacement if self.installed else original):
                return f"{module.__name__}.{key}"
        # A new alias appearing between prepare and install would silently
        # run old code. Refuse the change instead of widening its scope.
        for module, names, old, new in self._scopes:
            for key, value in vars(module).copy().items():
                if (value is old or value is new) and key not in names:
                    return f"{module.__name__}.{key}"
        return None

    def _swap(self, install: bool):
        with _mutation:
            if install and not self._validated:
                raise RuntimeError("unverified Triton patch")
            drift = self._drift()
            if drift:
                raise RuntimeError(f"Triton binding drift: {drift}")
            if install == self.installed:
                return
            # Mutation is restricted to normal module dictionaries. No user
            # descriptors, imports or kernel launches occur in this section.
            for module, name, before, after in self._bindings:
                vars(module)[name] = after if install else before
            self.installed = install

    @property
    def required(self):
        return [self.edited_symbol] if self.edited_symbol else list(self._launchers)

    def watch(self):
        from .live.kernel_window import KernelWindow
        self._watch = watch = KernelWindow(self._capture)
        for name in self.required:
            invocation = self._launchers[name].target.invoke
            current = getattr(invocation, "jit", None)
            if current is None:
                raise ValueError("no terminal JIT identity on launch recipe")
            watch.add(name, current, getattr(invocation, "expected", {}))
            original = next(old for _, _, old, new in self._bindings if new.target.symbol == name)
            watch.add(name, original, retired=True)
        # A unique terminal needs no intermediate launcher for attribution.
        # Use the final dispatch even in the verified run. The private preflight
        # still goes through _Launcher and its guard buffers.
        if len(self._launchers) == 1:
            self._publish_targets()
            self.fixed_dispatch = True
            watch.on_launch = self._record
        watch.start()

    def _publish_targets(self):
        replacements = {k: _Published(v.target) for k, v in self._launchers.items()}
        self._bindings = [(m, k, old, replacements[new.target.symbol]) for m, k, old, new in self._bindings]
        self._scopes = [(m, keys, old, replacements[new.target.symbol]) for m, keys, old, new in self._scopes]

    @property
    def capture_vector(self):
        return tuple(self._captures[key] for key in self.required)

    @property
    def capture_members(self):
        from types import SimpleNamespace
        return tuple(SimpleNamespace(site=name) for name in self.required)

    def _unwatch(self):
        if self._watch is not None:
            self._watch.close()
            self._proof = self._watch.export()
            self._watch = None

    def seal(self):
        with _mutation:
            if self.sealed or not self.installed or self._drift():
                raise RuntimeError("Triton binding changed before seal")
            self._unwatch()
            if not self.fixed_dispatch:
                self._publish_targets()
                for module, key, _, replacement in self._bindings:
                    vars(module)[key] = replacement
                if self._drift():
                    raise RuntimeError("sealed Triton owner drifted")
            self.sealed = True

    def install(self):
        self._swap(True)
        owner = getattr(self, "_programs", None)
        if (not self._verification_finished and self.edited_symbol and owner is not None
                and (self.edited_symbol in owner.private_jit or None in owner.private_jit)):
            if self._private_binaries is None:
                self._private_binaries = Counter()
            self._record = self._record_private

    def finish_verification(self):
        # Undo can fail and reinstall the previously published patch. Its
        # temporary ownership check must not reappear on normal requests.
        self._verification_finished = True
        vars(self).pop("_record", None)

    def restore(self):
        self._unwatch()
        try:
            self._swap(False)
        finally:
            vars(self).pop("_record", None)

    @property
    def calls(self):
        if self.edited_symbol is not None:
            return self._calls[self.edited_symbol]
        return sum(self._calls.values())

    @property
    def capture_calls(self):
        if self.edited_symbol is not None:
            return self._captures[self.edited_symbol]
        return sum(self._captures.values())

    def stats(self) -> dict:
        intact = self._drift() is None
        result = {
            "site": self.site,
            "variant": self.variant,
            "digest": self.digest,
            "installed": self.installed, "sealed": self.sealed, "required_launches": self.required,
            **(self._watch.export() if self._watch else self._proof),
            "bindings": [f"{m.__name__}.{n}" for m, n, _, _ in self._bindings],
            "intact": intact,
            "current": self.installed and intact,
            "calls": self.calls,
            "capture_calls": self.capture_calls,
            "edited_symbol": self.edited_symbol,
            "rebuilt_chain": list(self.rebuilt_chain),
            "launches": dict(self._calls),
            "recorded_launches": dict(self._captures),
            "not_observed": sorted(set(self._launchers) - set(self._calls)),
            "parent_parameters": self.parent_parameters.copy(),
            "probe_launches": dict(self._probes),
            "shapes": dict(self._shapes),
            "jit": dict(self._binaries),
            "probe_jit": dict(self._probe_binaries),
            "unidentified_jit_launches": self._unidentified,
            "prepare_ms": self.prepare_ms,
        }
        if self._worker_probe is not None:
            result["worker_probe_launches"] = dict(self._worker_probe[0])
            result["worker_probe_jit"] = dict(self._worker_probe[1])
        if self._private_binaries is not None:
            result["private_binaries"] = dict(self._private_binaries)
        return result


def prepare_signed(site: str, variant: str, proposal: KernelPatch) -> KernelPatch:
    """Use approved invoke functions only. The Worker owns every binding and probe.

    Signed Python is trusted to execute. This contract catches mistakes such as
    labelling a model kernel as an out-of-graph sampler or omitting a branch.
    """
    entry = catalog().get(site)
    if (entry is None or type(proposal) is not KernelPatch or proposal.site != site
            or proposal.installed or proposal._probing or not proposal._validated or proposal.calls
            or proposal._unidentified or set(proposal._probes) != set(entry.kernels)
            or set(proposal._launchers) != set(entry.kernels)):
        raise ValueError("expected a validated, unbound kernel at the approved site")
    owner = sys.modules.get(entry.module)
    if owner is None:
        raise ValueError("approved Triton owner is not loaded")
    targets, probe, capture, _ = entry.contract()
    if tuple(t.symbol for t in targets) != entry.kernels:
        raise ValueError("registered kernel set changed")
    launches = []
    for target in targets:
        launcher = proposal._launchers[target.symbol]
        if (type(launcher) is not _Launcher or launcher.patch is not proposal or type(launcher.target) is not Launch
                or target.owner is not owner or launcher.target.owner is not owner
                or replace(launcher.target, invoke=target.invoke) != target or not callable(launcher.target.invoke)):
            raise ValueError("signed Triton launch does not match the approved owner, caller or ABI")
        launches.append(replace(target, invoke=launcher.target.invoke))
    digest = sha256((variant + ":" + proposal.digest).encode()).hexdigest()
    managed = KernelPatch(site, variant, launches, digest, capture)
    if proposal.edited_symbol is not None:
        if proposal.edited_symbol not in entry.kernels or sum(proposal._calls.values()):
            raise ValueError("invalid edited symbol or unverified proposal dispatch")
        managed.edited_symbol = proposal.edited_symbol
        managed.rebuilt_chain = proposal.rebuilt_chain

    def slots(patch):
        return Counter((id(mod), name, id(old), new.target.symbol) for mod, name, old, new in patch._bindings)

    if slots(proposal) != slots(managed) or proposal._drift() or managed._drift():
        raise ValueError("signed Triton binding drift")
    # Run the trusted numerical and guard suite even if a candidate provides a
    # narrower probe. Keep both preflight series independent from model calls.
    managed.validate(probe)
    if managed._unidentified or not managed._probe_binaries or managed._drift():
        raise ValueError("unidentified or changed Triton binding during worker preflight")
    managed._worker_probe = (managed._probes, managed._probe_binaries)
    managed._probes = proposal._probes.copy()
    managed._probe_binaries = proposal._probe_binaries.copy()
    return managed


def prepare(site: str, variant: str) -> KernelPatch:
    """Select a packaged recipe only. No request-controlled imports or source."""
    entry = catalog().get(site) if isinstance(site, str) else None
    if entry is None or not isinstance(variant, str) or variant not in entry.variants:
        raise ValueError("unapproved Triton site or variant")
    start = perf_counter()
    targets, probe, capture, sources = entry.build(variant)
    manifest = {
        "site": site, "variant": variant,
        "runtime": sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": {
            m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in sources
        },
    }
    digest = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    patch = KernelPatch(site, variant, targets, digest, capture)
    patch.validate(probe)
    patch.prepare_ms = round((perf_counter() - start) * 1000, 3)
    return patch


def _negative_probe(site, variant):
    """Isolated synthetic check only. No real call site is modified."""
    targets, probe, capture, _ = catalog()[site].build(variant)

    def broken(target):
        if not target.outputs:
            raise ValueError("test requires a declared output")

        def invoke(grid, *args, **meta):
            result = target.invoke(grid, *args, **meta)
            # A deterministic in-bounds error, confined to the probe's private output.
            args[target.outputs[0]].fill_(-123)
            return result

        return replace(target, invoke=invoke)

    bad = KernelPatch(site, variant, [broken(t) for t in targets], "synthetic-only", capture)
    try:
        bad.validate(probe)
    except NumericalMismatch as error:
        if bad.installed or not bad.stats()["intact"] or not bad.stats()["probe_launches"]:
            raise RuntimeError("unexpected intervention during the negative probe") from error
        return {"rejected": True, "reason": str(error)}
    raise RuntimeError("incorrect synthetic candidate passed validation")


def _microcheck():
    """Run only in an isolated, idle worker on one NPU, never on a live engine."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=variants())
    parser.add_argument("--variant")
    parser.add_argument("--repeat", type=int, default=2, help="synthetic dispatches after install (2-100)")
    parser.add_argument("--negative", action="store_true", help="reject a deliberate output error in private buffers")
    args = parser.parse_args()
    if not 2 <= args.repeat <= 100:
        parser.error("--repeat must be between 2 and 100")
    if args.variant and args.variant not in variants().get(args.site, ()):
        parser.error("--variant must be approved for the selected --site")
    for site, choices in variants().items():
        if args.site and args.site != site:
            continue
        for variant in choices:
            if args.variant and args.variant != variant:
                continue
            patch = prepare(site, variant)
            exercise = catalog()[site].exercise
            if not exercise:
                raise RuntimeError("recipe has no synthetic dispatch probe")
            import torch

            def measure():
                # Includes deterministic input creation, the public wrapper and
                # device synchronization. Never interpret this as kernel latency.
                torch.npu.synchronize()
                start = perf_counter()
                values = exercise(site)
                torch.npu.synchronize()
                return values, round((perf_counter() - start) * 1000, 3)

            baseline, old_ms = measure()
            runs_ms = []
            patch.install()
            try:
                for _ in range(args.repeat):
                    previous = patch.calls
                    candidate, elapsed_ms = measure()
                    runs_ms.append(elapsed_ms)
                    if patch.calls <= previous or not patch.stats()["current"]:
                        raise RuntimeError("registered dispatch missed the candidate")
                    if not baseline.equal(candidate):
                        raise RuntimeError("registered dispatch output mismatch")
            finally:
                patch.restore()
            previous = patch.calls
            restored, restored_ms = measure()
            if not baseline.equal(restored) or patch.calls != previous or not patch.stats()["intact"]:
                raise RuntimeError("rollback check failed")
            report = {
                "scope": "synthetic_dispatch",
                "dispatch_ms_including_input": {"before": old_ms, "candidate": runs_ms, "restored": restored_ms},
                **patch.stats(),
            }
            if args.negative:
                report["negative"] = _negative_probe(site, variant)
                if not baseline.equal(exercise(site)):
                    raise RuntimeError("live output changed after the private negative probe")
            print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    _microcheck()

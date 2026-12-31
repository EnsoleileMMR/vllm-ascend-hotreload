"""Fresh witnesses for a restored revision, including the original (base) model."""
from collections import Counter
from contextlib import ExitStack
import inspect
from types import SimpleNamespace

from .bindings import declaration_owner
from .entry_window import EntryWindow
from .kernel_window import KernelWindow
from .sites import Binding


def _parameters(joint, symbol, reverting):
    wanted = joint.recipe.get("parameters", {}).get(symbol, {})
    if not reverting:
        return wanted
    prior = joint.prior
    previous = prior.recipe.get("parameters", {}).get(symbol, {}) if prior else {}
    original = joint.recipe.get("original_parameters", {}).get(symbol, {})
    return {**original, **previous}


def python_helpers(joint):
    """Use the retained recipe, including module and class-qualified names."""
    if not joint or not getattr(joint, "helpers", None):
        return
    for module, change in joint.recipe["modules"].items():
        for key, spec in change["definitions"].items():
            symbol = module + "." + key
            if symbol in joint.helpers and spec["kind"] == "python" and spec["source"]:
                yield symbol, module, key, spec["source"]


def helper_binding(joint, module, key):
    owner, field = declaration_owner(joint.live[module], key)
    raw = vars(owner)[field]
    fn = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
    if not inspect.isfunction(fn):
        raise ValueError("missing published Python helper")
    return owner, fn


def _live_joint(joint, reverting):
    return getattr(joint, "prior", None) if reverting else joint


def requirements(patch, plan, *, reverting):
    """Freeze what is running *before* a write. No hooks, imports or launches."""
    required, graphs, parameters = [], [], {}
    if plan.kind == "triton":
        for name in patch.required:
            wrapper = patch._launchers[name].target
            if reverting:
                params = patch.parent_parameters.get(name, {})
                if set(params) != set(wrapper.parent_constants):
                    raise ValueError("incomplete native preflight constants")
            else:
                params = getattr(wrapper.invoke, "expected", {})
            parameters[name] = dict(params)
            required.append(name)
            if plan.recapture and not getattr(plan, "decode_layers", 0):
                graphs.append(name)
    else:
        for member in getattr(patch, "members", (patch,)):
            required.append(member.site)
            if plan.recapture and member.target.in_model:
                graphs.append(member.site)
    joint = getattr(patch, "joint", None)
    if joint:
        live = _live_joint(joint, reverting)
        for symbol, *_ in python_helpers(live):
            required.append(symbol)
            if symbol in live.in_graph:
                graphs.append(symbol)
        for symbol in joint.launches:
            module, _, name = symbol.rpartition(".")
            if reverting and name not in vars(joint.live[module]):
                # Fresh declarations must be absent again after restoration.
                continue
            required.append(symbol)
            if symbol in joint.in_graph:
                graphs.append(symbol)
            parameters[symbol] = _parameters(joint, symbol, reverting)
    if not required or len(set(required)) != len(required) or (plan.recapture and not graphs and not getattr(plan, "decode_layers", 0)):
        raise ValueError("missing recovery coverage")
    return dict(required=sorted(required), graphs=sorted(graphs), parameters=parameters)


class Restored:
    """Observe the live predecessors at the *same* receiver and kernel slots."""

    def __init__(self, patch, plan, *, reverting=True):
        self.stack = ExitStack()
        self.window = EntryWindow()
        self.expected, self.graphs = [], []
        self.total, self.captures = Counter(), Counter()
        self.fallback = []
        self.errors = 0
        self.identities = []
        self.capture = None
        if plan.recapture:
            import torch
            self.capture = torch.npu.is_current_stream_capturing
        self.kernels = KernelWindow(self.capture)
        self.executor_probe = False
        self.reverting = reverting
        self.patch = patch
        self.plan = plan
        self.capture_owners = getattr(plan, 'capture_owners', ())

    def _expect(self, key, graph):
        if key in self.expected:
            raise ValueError("duplicate parent witness")
        self.expected.append(key)
        if graph:
            self.graphs.append(key)

    def body(self, method):
        fn = getattr(method, "__func__", method)
        if self.observe_body and inspect.isfunction(fn) and hasattr(fn, "__wrapped__"):
            # Use exactly the same validated guard chain as Definitions.install_plain.
            # Do not trust a user supplied __wrapped__ attribute or count guard-only calls.
            from ..managed.source import _definition
            return _definition(method)
        return fn

    def start(self, active=None, *, entries=None, only=None, observe_body=False):
        self.observe_body = observe_body
        patch = self.patch
        joint = getattr(patch, "joint", None)
        if self.plan.kind == "triton":
            for name in patch.required:
                if only is not None and name not in only:
                    continue
                wrapper = patch._launchers[name].target
                if self.reverting:
                    kernel = wrapper.resolve()
                    params = patch.parent_parameters.get(name, {})
                    if set(params) != set(wrapper.parent_constants):
                        raise ValueError("missing original launch parameter baseline")
                else:
                    kernel = wrapper.invoke.jit
                    params = getattr(wrapper.invoke, "expected", {})
                self._expect(name, self.plan.recapture and not getattr(self.plan, "decode_layers", 0))
                self.kernels.add(name, kernel, params)
        else:
            members = getattr(patch, "members", (patch,))
            by_code = {}
            jit_only = only and joint and set(only).issubset(joint.launches)
            if jit_only:
                # No Python listener for a selection of terminal dispatch sites.
                monitor = True
            elif entries is None:
                self.stack.callback(self.window.close)
                monitor = self.window.claim()
            else:
                # A standalone check can observe several independent patches
                # in one rank. The outer window owns their shared callback.
                self.window = entries.window
                monitor = entries.enabled
            fallback = not monitor and hasattr(patch, "observe_restored")
            if fallback:
                self.fallback = patch.observe_restored(self.stack, active, reverting=self.reverting,
                                                       **({"only": only} if only is not None else {}))
            for member in members:
                if only is not None and member.site not in only:
                    continue
                target = member.target
                self._expect(member.site, self.plan.recapture and target.in_model)
                if fallback:
                    continue
                method = target.method
                fn = self.body(method) if monitor else getattr(method, "__func__", method)
                if monitor and inspect.isfunction(fn):
                    code = fn.__code__
                    self.identities.append((target, getattr(method, "__func__", method), fn, code))
                    receivers = by_code.setdefault(id(code), (fn, {}))[1]
                    if by_code[id(code)][0] is not fn:
                        raise ValueError("ambiguous restored receiver code")
                    owner = id(method.__self__) if inspect.ismethod(method) else None
                    if owner in receivers:
                        raise ValueError("duplicate restored receiver")
                    receivers[owner] = member.site
                else:
                    spy = Binding(target, member.site, "restore")
                    self.fallback.append(spy)
                    self.stack.callback(spy.restore)
                    spy.install()
            # A future active check needs the helper's own per-program
            # recording from the restored recipe, not a root's scalar count.
            live = _live_joint(joint, self.reverting)
            for symbol, module, key, source in python_helpers(live):
                if only is not None and symbol not in only:
                    continue
                self._expect(symbol, symbol in live.in_graph)
                _, fn = helper_binding(live, module, key)
                if monitor:
                    if id(fn.__code__) in by_code:
                        raise ValueError("ambiguous helper code")
                    by_code[id(fn.__code__)] = fn, {None: symbol}
                else:
                    self._helper_probe(fn, symbol, source, module, key)
            for fn, owners in by_code.values():
                if entries is None:
                    self.window.add(fn, fn.__code__, None not in owners, self._observe(owners))
                else:
                    entries.watch(fn, owners, self._observe(owners))
        if joint:
            for symbol in joint.launches:
                if only is not None and symbol not in only:
                    continue
                module, _, name = symbol.rpartition(".")
                obj = getattr(joint.live[module], name, None)
                if obj is None and self.reverting:
                    # A newly introduced declaration is absent from the parent.
                    continue
                self._expect(symbol, symbol in joint.in_graph)
                self.kernels.add(symbol, obj, _parameters(joint, symbol, self.reverting))
            if getattr(joint, "executors", None) and self.kernels.expected:
                self._watch_executors(joint, active, only)
        self.stack.callback(self.kernels.close)
        self.kernels.start()
        if not self.expected or (only is None and self.plan.recapture and not self.graphs
                                 and not getattr(self.plan, "decode_layers", 0)):
            raise ValueError("no observable parent path")

    def _watch_executors(self, joint, active, only=None):
        """A compiled holder bypasses JIT.run. Observe the restored cache itself."""
        from copy import copy
        from .bindings import Slots, read

        owner = getattr(active, "joint", None)
        hooks = owner.probes if owner else Slots()
        if hooks.entries or hooks.written:
            raise RuntimeError("executor observer already present")

        def listener(route, label):
            symbol = route.symbol

            def record(program):
                capturing = bool(self.capture and self.capture())
                self.kernels.counts[symbol] += 1
                self.kernels.captures[symbol] += int(capturing)
                self.kernels.events.record(symbol, route.fresh, (), {}, program, capturing, caller=label,
                                           path="compiled_cache")
            return record

        def close():
            hooks.write(False)
            joint.executors.unwatch(hooks, joint.roots)
            if not hooks.owned() or hooks.written:
                raise RuntimeError("restored executor observer escaped")
            hooks.entries.clear()

        for label, row in joint.executors.sites.items():
            if only is not None and row.symbol not in only:
                continue
            module, _, name = row.symbol.rpartition(".")
            kernel = getattr(joint.live[module], name)
            route = copy(row)
            if self.reverting:
                route.previous, route.cache = row.cache, row.previous
                # Reverse the group-wide anti-alias guard as well. The
                # forward route rejects the very programs being restored.
                route.retired = frozenset(id(pair[0]) for item in joint.executors.tables
                                          for pair in item.cache.values())
            route.fresh = kernel
            if (row.symbol not in self.kernels.expected or read(row.holder, "kernel") is not kernel
                    or read(row.holder, "_compiled_cache") is not route.cache):
                raise RuntimeError("wrong restored executor binding")
            route.probe(hooks, listener(route, label))
        self.stack.callback(close)
        self.executor_probe = True
        hooks.write(True)

    def _helper_probe(self, fn, symbol, source, module, key):
        # Fallback for an unavailable PEP 669 tool. Use only the pinned
        # in-memory definition. Its aliases continue to call the same function.
        from .definitions import Definitions, _Member, _Probe
        code = fn.__code__
        spec = SimpleNamespace(identity={"qualname": key, "module": module}, source=source, code=code)
        member = _Member(SimpleNamespace(in_model=True), symbol)
        import ast
        probe = _Probe(fn, False, spec.identity, ast.parse(source).body[0], code, device=self.plan.recapture)
        probe.add(member)
        self.fallback.append(member)
        self.stack.callback(member.restore)
        member.install()
        probe.install()
        try:
            fn.__code__ = probe.code
        except BaseException:
            probe.remove()
            raise
        self.stack.callback(Definitions._close_restored, fn, probe, code, None)

    def _observe(self, receivers):
        def hit(owner):
            name = receivers.get(id(owner) if owner is not None else None)
            if name:
                self.total[name] += 1
                if self.capture and self.capture():
                    self.captures[name] += 1
        return hit

    def _counts(self, capture):
        result = (self.captures if capture else self.total).copy()
        result.update(self.kernels.captures if capture else self.kernels.counts)
        for item in self.fallback:
            result[item.site] = item.capture_calls if capture else item.calls
        return {name: result[name] for name in self.expected}

    @property
    def calls(self):
        return sum(self._counts(False).values())

    @property
    def capture_members(self):
        targets = {m.site: m.target for m in getattr(self.patch, "members", ())}
        return tuple(SimpleNamespace(site=name, target=targets.get(name)) for name in self.graphs)

    @property
    def capture_vector(self):
        counts = self._counts(True)
        return tuple(counts[name] for name in self.graphs)

    @property
    def capture_calls(self):
        return sum(self.capture_vector)

    def snapshot(self):
        return {"calls": self._counts(False), "captures": self._counts(True), "required": self.expected,
                "in_graph": self.graphs, "errors": self.errors + self.window.errors + sum(i.errors for i in self.fallback),
                "kernel_calls": self.kernels.counts.copy(), **self.kernels.export()}

    def close(self):
        self.stack.close()
        for target, outer, fn, code in self.identities:
            method = target.method
            if (getattr(method, "__func__", method) is not outer
                    or self.body(method) is not fn or fn.__code__ is not code):
                raise RuntimeError("parent receiver changed during verification")

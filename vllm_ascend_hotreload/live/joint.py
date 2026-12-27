"""Prepare live Python and Triton declarations as one reversible Worker patch.

Only the trusted controller can sign these declarations. Preparing definitions
uses private globals and the existing runtime imports. No user checkout is
imported, and no source probe remains on the serving path.
"""
import ast
import __future__
from collections import Counter
from hashlib import sha256
from importlib.machinery import ModuleSpec, PathFinder
import os
from pathlib import Path
import sys
from types import CodeType, FunctionType, ModuleType
from uuid import uuid4

from ..managed.source import _compile_body, _installed_node, _tree_hash
from .packages import _pin

_MISSING = object()


def _read(owner, name):
    if type(owner) is dict:
        return owner.get(name, _MISSING)
    if type(owner) is FunctionType:
        return getattr(owner, name)
    return vars(owner).get(name, _MISSING)


def _same_tile(value, expected):
    if expected is None:
        return value is _MISSING
    return type(value) is int and value == expected


class _Slots:
    """Compare exact identities before writing, including on a partial abort."""

    def __init__(self):
        self.entries = {}
        self.written = set()

    def add(self, owner, name, value):
        key = (id(owner), name)
        old = _read(owner, name)
        if key in self.entries:
            if self.entries[key][3] is not value:
                raise ValueError("conflicting changes to " + name)
            return
        if old is not value:
            self.entries[key] = owner, name, old, value

    def owned(self, covered=()):
        return all(key in covered or _read(owner, name) is (new if key in self.written else old)
                   for key, (owner, name, old, new) in self.entries.items())

    def write(self, active):
        for key in self.entries if active else reversed(self.entries):
            if (key in self.written) == active:
                continue
            owner, name, old, new = self.entries[key]
            if _read(owner, name) is not (old if active else new):
                raise RuntimeError("lost ownership of " + name)
            value = new if active else old
            if type(owner) is dict:
                if value is _MISSING:
                    del owner[name]
                else:
                    owner[name] = value
            elif value is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, value)
            if active:
                self.written.add(key)
            else:
                self.written.remove(key)


def _module(name):
    mod = sys.modules.get(name)
    if not isinstance(mod, ModuleType):
        raise ValueError("dependency not loaded: " + name)
    return mod


def _owner(module, name):
    parent, _, key = name.rpartition(".")
    owner = vars(module).get(parent) if parent else module
    if parent and not isinstance(owner, type):
        raise ValueError("missing class " + parent)
    return owner, key


def _check_function(original, item, name):
    if item["operation"] == "add":
        if original is not _MISSING:
            raise ValueError("definition already exists: " + name)
        return
    if isinstance(original, staticmethod):
        original = original.__func__
    fn = getattr(original, "fn", None) if item["kind"] == "triton" else original
    if type(fn) is not FunctionType or _tree_hash(_installed_node(fn)) != item["before"]:
        raise ValueError("baseline definition changed: " + name)
    from .definitions import _compiled_body
    _compiled_body(fn, {"qualname": fn.__qualname__})
    if item["kind"] == "triton" and not callable(getattr(original, "run", None)):
        raise ValueError("unrecognized Triton launcher: " + name)


def consumers(symbols):
    """Follow live direct and module-qualified JIT references, including unchanged importers."""
    from ..managed.jit_chain import _inner
    sites = set(symbols)
    result = set()
    modules = [(name, module) for name, module in tuple(sys.modules.items())
               if name.startswith(("vllm.", "vllm_ascend.")) and isinstance(module, ModuleType)]
    for _ in range(16):
        identities, parents = set(), {}
        for site in sites:
            namespace, _, key = site.rpartition(".")
            owner = sys.modules.get(namespace)
            if isinstance(owner, ModuleType) and key in vars(owner):
                identities.add(id(vars(owner)[key]))
                parents.setdefault(id(owner), set()).add(key)
        if not identities:
            break
        more = set()
        for name, mod in modules:
            items = vars(mod).copy()
            aliases = {key for key, obj in items.items() if id(obj) in identities}
            qualified = {key: parents[id(obj)] for key, obj in items.items() if id(obj) in parents}
            if not aliases and not qualified:
                continue
            for key, value in items.items():
                if id(value) in identities:
                    continue
                inner = _inner(value)
                fn = inner[1] if inner else value
                if type(fn) is not FunctionType or fn.__globals__ is not vars(mod):
                    continue
                names = set(fn.__code__.co_names)
                if aliases & names or any(q in names and names & members for q, members in qualified.items()):
                    site = name + "." + key
                    result.add(site)
                    if inner:
                        more.add(site)
        if more <= sites:
            break
        sites.update(more)
    else:
        raise ValueError("JIT dependency depth exceeds the discovery budget")
    return sorted(result)


def _changed_kernels(recipe):
    return [name + "." + key for name, row in recipe["modules"].items()
            for key, item in row["definitions"].items()
            if item["kind"] == "triton" and item["operation"] != "add"]


def _same_layout(a, b):
    def definitions(row):
        return {key: (v["kind"], v["operation"], v["before"]) for key, v in row["definitions"].items()}
    return (a["base"] == b["base"] and a["imports"] == b["imports"]
            and a.get("constants", {}).keys() == b.get("constants", {}).keys()
            and definitions(a) == definitions(b))


def inspect_modules(bundle, prior=None):
    """Dry-run validation. Do not import lazy modules or create a JIT object."""
    loaded = {}
    if bundle.get("artifacts"):
        from .extensions import authenticate, _LIMIT, _RESIDENT
        images = {authenticate(k, row).digest for k, row in bundle["artifacts"].items()}
        if len(images | _RESIDENT.keys()) > _LIMIT:
            raise ValueError("native residency budget reached, recycle Worker")
    if prior and (not prior.sealed or not prior.owned() or prior.live.keys() != bundle["modules"].keys()):
        raise ValueError("joint predecessor changed")
    for name, change in bundle["modules"].items():
        if prior:
            if (prior.live[name] is not _module(name)
                    or not _same_layout(prior.recipe["modules"][name], change)):
                raise ValueError("joint predecessor has different bindings: " + name)
        elif change["base"] is None:
            parent, _, leaf = name.rpartition(".")
            owner = _module(parent)
            if (name in sys.modules or leaf in vars(owner) or not hasattr(owner, "__path__")
                    or PathFinder.find_spec(name, owner.__path__) is not None):
                raise ValueError("module already exists or parent is unavailable: " + name)
            continue
        mod = _module(name)
        file = vars(mod).get("__file__")
        if change["base"] is not None and (not file or sha256(Path(file).read_bytes()).hexdigest() != change["base"]):
            raise ValueError("installed dependency differs: " + name)
        loaded[name] = mod
        if prior:
            # The previous version owns these live slots. Their installed
            # source hashes were checked on first activation, before mutation.
            continue
        for key, (old, _) in change.get("constants", {}).items():
            if not _same_tile(_read(mod, key), old):
                raise ValueError("stale launch constant: " + name + "." + key)
        for key, item in change["definitions"].items():
            owner, field = _owner(mod, key)
            _check_function(_read(owner, field), item, name + "." + key)
    changed = _changed_kernels(bundle)
    if prior:
        changed.extend(prior.launches)
    missing = set(consumers(changed)) - {row["symbol"] for row in bundle["changes"]}
    if missing:
        raise ValueError("unresolved compiled dependency: " + sorted(missing)[0])
    return loaded


def _leaf_scope(node, code, env):
    """A leaf may keep Triton objects, never an application module or another JIT."""
    if len(node.decorator_list) != 1 or ast.unparse(node.decorator_list[0]) != "triton.jit":
        return
    fn = next((x for x in code.co_consts if type(x) is CodeType and x.co_name == node.name), None)
    if fn is None or any(type(x) is CodeType for x in fn.co_consts):
        return
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    free = names.difference(fn.co_varnames)
    if ("triton" not in free or not free <= {"tl", "triton"} or not isinstance(env.get("triton"), ModuleType)
            or env["triton"] is not sys.modules.get("triton")):
        return
    if "tl" in free and ("tl" not in env or env["tl"] is not sys.modules.get("triton.language")):
        return
    return {key: env[key] for key in free | {"__name__"}}


class Joint:
    def __init__(self, recipe, graph_roots, *, standby=None, revision=None, prior=None, sites=None):
        self.live = inspect_modules(recipe, prior)
        self.mirrors, self.view_evidence = [], []
        if recipe.get("private_methods"):
            from .mirrors import capture
            self.mirrors, self.view_evidence = capture(recipe, sites)
        self.prior = prior
        self.sealed = False
        self.installed = False
        self.guards = {}
        self.recipe = recipe
        self.slots = _Slots()
        self.probes = _Slots()
        self.pins = []
        self.launches = dict.fromkeys(recipe["launches"], 0)
        self.captures = dict.fromkeys(recipe["launches"], 0)
        self.helpers = {}
        self.native = {}
        self.entries = {}
        self.binaries = Counter()
        self.parameters = {}
        self.parameter_misses = 0
        self.unidentified = self.retired_calls = 0
        self.standby = standby
        self.revision = revision
        self.leaves = {}
        self.reused = []
        self.recording_specs = [] if graph_roots else None
        self._build()
        from ..managed.changes import _closure
        self.in_graph = sorted((self.launches.keys() | self.helpers.keys())
                               & _closure(recipe["dependencies"], graph_roots))
        self.recordings = {}

    def capture_vector(self):
        return tuple(self.captures[key] for key in self.in_graph)

    def record(self, size, start, end):
        hits = {key: b - a for key, a, b in zip(self.in_graph, start, end)}
        if len(hits) != len(self.in_graph) or any(n <= 0 for n in hits.values()):
            missing = [key for key in self.in_graph if hits.get(key, 0) <= 0]
            raise ValueError(f"missing joint capture: shape={size}, first={missing[0]}")
        self.recordings[str(size)] = hits

    def _build(self):
        modules = self.recipe["modules"]
        scopes = {}
        for name, change in modules.items():
            if name in self.live:
                scopes[name] = dict(vars(self.live[name]))
                continue
            parent, _, leaf = name.rpartition(".")
            mod = self.live[name] = ModuleType(name)
            mod.__package__ = parent
            mod.__file__ = "<ascend-hr-" + name + ">"
            mod.__spec__ = ModuleSpec(name, loader=None, origin=mod.__file__)
            self.slots.add(sys.modules, name, mod)
            self.slots.add(_module(parent), leaf, mod)
            scopes[name] = vars(mod)
        # Resolve imports only from this snapshot and modules loaded before
        # the fence. Do not execute a parent module or its __getattr__.
        def imported(binding, updated):
            if not binding:
                return _MISSING
            parent, key = binding
            if updated and parent in scopes:
                owner = self.live[parent]
                table = scopes[parent]
            else:
                owner = _module(parent)
                table = vars(owner)
            if key is None:
                return owner
            if key not in table:
                raise ValueError("missing import " + parent + "." + key)
            return table[key]

        # Acyclic from-import dependencies define preparation order. Helpers
        # and callers in one module share one dictionary of candidate globals.
        pending = set(modules)
        replaced = {}
        while pending:
            ready = [name for name in sorted(pending) if not any(
                new and new[0] in pending and new[0] != name
                for old, new in modules[name]["imports"].values())]
            if not ready:
                raise ValueError("cyclic change to module imports")
            for name in ready:
                change, owner, env = modules[name], self.live[name], scopes[name]
                linked = self.prior is not None or change["base"] is not None
                for key, (old, new) in change.get("constants", {}).items():
                    if self.prior:
                        old = self.prior.recipe["modules"][name]["constants"][key][1]
                    if not _same_tile(_read(owner, key), old):
                        raise ValueError("launch constant changed: " + name + "." + key)
                    self.slots.add(owner, key, new)
                    env[key] = new
                for key, (old, new) in change["imports"].items():
                    if self.prior:
                        old = new
                    symbol = name + "." + key
                    artifact = self.recipe.get("artifacts", {}).get(symbol)
                    previous = self.prior.entries[symbol] if self.prior and artifact else imported(old, False)
                    if _read(owner, key) is not previous:
                        raise ValueError("stale import: " + name + "." + key)
                    if artifact:
                        from .extensions import prepare
                        if tuple(new) != (artifact["module"], artifact["entry"]):
                            raise ValueError("extension binding differs from declaration")
                        value = prepare(symbol, artifact)
                        if self.prior and value is not previous:
                            replaced[id(previous)] = previous, value, symbol
                        self._observe(Joint._watch_native, owner, key, symbol, artifact["sha256"], value)
                    else:
                        value = imported(new, True)
                    if linked:
                        self.slots.add(owner, key, value)
                    if value is _MISSING:
                        env.pop(key, None)
                    else:
                        env[key] = value
                for key, item in change["definitions"].items():
                    obj, field = _owner(owner, key)
                    old = _read(obj, field)
                    full = name + "." + key
                    fresh = _MISSING
                    if item["source"]:
                        fresh = self._definition(name, key, change, item, env)
                    if item["kind"] == "triton":
                        if old is not _MISSING:
                            replaced[id(old)] = (old, fresh, full)
                            self._observe(Joint._watch_kernel, old, full, True)
                        if full in self.launches:
                            self._observe(Joint._watch_kernel, fresh, full)
                    elif fresh is not _MISSING:
                        if old is not _MISSING:
                            if type(old) is not FunctionType or type(fresh) is not FunctionType or old.__closure__:
                                raise ValueError("unsupported helper signature change: " + full)
                            for attr in ("__code__", "__defaults__", "__kwdefaults__", "__annotations__", "__doc__"):
                                self.slots.add(old, attr, getattr(fresh, attr))
                            fresh = old
                        self._observe(Joint._watch_helper, fresh, full, item["source"], name, key)
                    elif old is not _MISSING:
                        replaced[id(old)] = (old, fresh, full)
                    if linked:
                        self.slots.add(obj, field, fresh)
                    if obj is owner:
                        if fresh is _MISSING:
                            env.pop(field, None)
                        else:
                            env[field] = fresh
                pending.remove(name)
        self._aliases(replaced)

    def _definition(self, module, key, change, item, env):
        text = item["source"] + "\n"
        filename = "<ascend-hr-" + sha256(text.encode()).hexdigest() + ".py>"
        self.pins.append(_pin(filename, text))
        node = ast.parse(text).body[0]
        if node.name != key.split(".")[-1]:
            raise ValueError("unexpected declaration")
        flags = __future__.annotations.compiler_flag if change["future"] else 0
        code = compile(text, filename, "exec", flags=flags, dont_inherit=True)
        symbol = module + "." + key
        lease = None
        if self.standby is not None and item["kind"] == "triton" and symbol in self.launches:
            leaf = _leaf_scope(node, code, env)
            if leaf is not None:
                # Retain only a private namespace and its linecache pin. Keep
                # Triton's normal argument specialization and dispatch intact.
                env = leaf
                env["__rsi_source_pin__"] = self.pins[-1]
                lease = (self.revision, symbol, filename, flags, env["triton"], env.get("tl"),
                         env["triton"].jit, sha256(repr(sorted(os.environ.items())).encode()).digest())
                cached = self.standby.pop(lease, None)
                if cached is not None:
                    self.leaves[symbol] = lease, cached
                    self.reused.append(symbol)
                    return cached
        local = {}
        exec(code, env, local)
        value = local[node.name]
        if item["kind"] == "triton":
            if not callable(getattr(value, "run", None)):
                raise ValueError("no executable JIT object: " + key)
            if lease is not None:
                self.leaves[symbol] = lease, value
            return value
        static = isinstance(value, staticmethod)
        fn = value.__func__ if static else value
        if type(fn) is not FunctionType or fn.__closure__ or "." in key and "__class__" in fn.__code__.co_names:
            raise ValueError("unsupported new helper: " + key)
        # Regular helpers see subsequent changes to the application's module
        # globals. Only the JIT specialization owns a private compile namespace.
        fresh = FunctionType(fn.__code__, vars(self.live[module]), fn.__name__, fn.__defaults__)
        fresh.__kwdefaults__, fresh.__annotations__ = fn.__kwdefaults__, fn.__annotations__
        fresh.__qualname__ = key
        return staticmethod(fresh) if static else fresh

    def _observe(self, watch, *args):
        # Keep the recipe for an interrupted undo, never the probe closures.
        if self.recording_specs is not None:
            self.recording_specs.append((watch, args))
        watch(self, *args)

    def reprobe(self):
        if (not self.sealed or not self.installed or not self.owned() or self.recording_specs is None
                or self.probes.entries):
            raise RuntimeError("cannot observe recovered graph bindings")
        self.binaries.clear()
        self.recordings.clear()
        self.parameters.clear()
        self.native.clear()
        self.launches = dict.fromkeys(self.launches, 0)
        self.captures = dict.fromkeys(self.captures, 0)
        for watch, args in self.recording_specs:
            watch(self, *args)
        self.probes.write(True)

    def _watch_native(self, owner, key, symbol, digest, entry):
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        self.entries[symbol] = entry
        self.helpers[symbol] = self.captures[symbol] = 0

        def observed(*args, **kwargs):
            in_graph = capture and capture()
            result = entry(*args, **kwargs)
            self.helpers[symbol] += 1
            if in_graph:
                self.captures[symbol] += 1
            self.native[symbol] = digest
            return result

        # The module slot first receives the built-in, then its temporary probe.
        self.probes.entries[id(owner), key] = owner, key, entry, observed

    def _watch_helper(self, raw, full, source, module, key):
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        fn = raw.__func__ if isinstance(raw, staticmethod) else raw
        self.helpers[full] = 0
        self.captures[full] = 0

        def enter():
            self.helpers[full] += 1
            if capture and capture():
                self.captures[full] += 1

        marker = "_ascend_hr_helper_" + uuid4().hex
        self.probes.add(fn.__globals__, marker, enter)
        node = ast.parse(source).body[0]
        node.body.insert(int(ast.get_docstring(node) is not None), ast.parse(marker + "()").body[0])
        updated = self.slots.entries.get((id(fn), "__code__"))
        code = updated[3] if updated else fn.__code__
        probe = _compile_body(node, {"qualname": key, "module": module}, code.co_filename)
        self.probes.add(fn, "__code__", probe)
        # A signature replacement first writes the real code, then its probe.
        self.probes.entries[(id(fn), "__code__")] = fn, "__code__", code, probe

    def _watch_kernel(self, kernel, symbol, retired=False):
        import torch
        run = kernel.run
        parameters = self.recipe.get("parameters", {}).get(symbol)
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)

        def observed(*args, **kwargs):
            compiled = run(*args, **kwargs)
            if not kwargs.get("warmup"):
                if retired:
                    self.retired_calls += 1
                else:
                    self.launches[symbol] += 1
                    if parameters:
                        actual = {key: kwargs.get(key) for key in parameters}
                        if all(type(v) is int for v in actual.values()) and actual == parameters:
                            self.parameters[symbol] = actual
                        else:
                            self.parameter_misses += 1
                    if capture and capture():
                        self.captures[symbol] += 1
                    binary = getattr(compiled, "hash", None)
                    if not isinstance(binary, (str, bytes)) or not binary.strip():
                        self.unidentified += 1
                    else:
                        raw = binary.encode() if isinstance(binary, str) else binary
                        self.binaries[sha256(raw).hexdigest()] += 1
            return compiled

        self.probes.add(kernel, "run", observed)

    def _aliases(self, replaced):
        if not replaced:
            return
        # Include already imported aliases outside the edited files. An
        # explicit source import change owns its own slot and takes priority.
        for name, module in tuple(sys.modules.items()):
            if not isinstance(module, ModuleType) or name.partition(".")[0] not in ("vllm", "vllm_ascend"):
                continue
            for key, value in tuple(vars(module).items()):
                entry = replaced.get(id(value))
                if not entry or (id(module), key) in self.slots.entries:
                    continue
                old, fresh, full = entry
                if fresh is _MISSING:
                    raise ValueError(f"removed definition {full} still bound at {name}.{key}")
                self.slots.add(module, key, fresh)

    def _late_aliases(self):
        # from-import can also occur *after* publication. Recheck at the
        # rollback fence before changing any binding, preserving abort state.
        prior = {}
        created = set()
        for owner, key, old, new in self.slots.entries.values():
            if owner is sys.modules and old is _MISSING:
                created.add(new)
            if not isinstance(owner, ModuleType) or new is _MISSING:
                continue
            if (type(new) is FunctionType or isinstance(new, ModuleType) or callable(getattr(type(new), "run", None))
                    or any(new is v for v in self.entries.values())):
                previous = prior.setdefault(id(new), old)
                if previous is _MISSING and old is not _MISSING:
                    prior[id(new)] = old
        for value in self.entries.values():
            prior.setdefault(id(value), _MISSING)
        if not prior:
            return
        for name, module in tuple(sys.modules.items()):
            if (name.partition(".")[0] not in ("vllm", "vllm_ascend")
                    or not isinstance(module, ModuleType) or module in created):
                continue
            for attr, value in tuple(vars(module).items()):
                slot = (id(module), attr)
                if slot in self.slots.entries or id(value) not in prior:
                    continue
                old = prior[id(value)]
                if old is _MISSING:
                    raise RuntimeError(f"new external binding has no previous implementation: {name}.{attr}")
                self.slots.entries[slot] = module, attr, old, value
                self.slots.written.add(slot)

    def owned(self):
        if not all(row.valid() for row in self.mirrors):
            return False
        if not self.slots.owned(self.probes.written) or self.probes.written and not self.probes.owned():
            return False
        if self.sealed and self.installed:
            return all(slot in self.probes.written or _read(obj, key) is expected
                       for slot, (obj, key, expected) in self.guards.items())
        return True

    def install(self, observe):
        self.slots.write(True)
        self.installed = True
        if observe:
            self.probes.write(True)

    def seal(self):
        self.probes.write(False)
        if self.entries and self.probes.entries:
            # A late from-import during verification can retain an observer
            # even when the declaring module already has its built-in back.
            # Never reopen if the previous owner of that alias is unknown.
            escaped = {id(value) for obj, _, _, value in self.probes.entries.values()
                       if isinstance(obj, ModuleType)}
            for name, module in tuple(sys.modules.items()):
                if isinstance(module, ModuleType) and name.partition(".")[0] in ("vllm", "vllm_ascend"):
                    for key, value in tuple(vars(module).items()):
                        if id(value) in escaped:
                            raise RuntimeError(f"native probe escaped to {name}.{key}")
        # Observers close over this revision. Release their references as
        # soon as all slots have been restored, even if cyclic GC is frozen.
        self.probes.entries.clear()
        if self.sealed or not self.installed:
            return
        # Freeze the exact installed version, including declarations in a
        # newly added module and unchanged aliases inherited from any parent.
        self.guards = self.prior.guards.copy() if self.prior else {}
        for entry, (owner, key, _, value) in self.slots.entries.items():
            self.guards[entry] = owner, key, value
        for name, change in self.recipe["modules"].items():
            for key in change["imports"].keys() | change["definitions"].keys():
                owner, field = _owner(self.live[name], key)
                obj = _read(owner, field)
                self.guards[id(owner), field] = owner, field, obj
                item = change["definitions"].get(key)
                if not item or obj is _MISSING:
                    continue
                fn = obj.fn if item["kind"] == "triton" else obj.__func__ if isinstance(obj, staticmethod) else obj
                if type(fn) is FunctionType:
                    self.guards[id(fn), "__code__"] = fn, "__code__", fn.__code__
        self.sealed = True

    def restore(self):
        self.seal()
        if self.slots.written:
            self._late_aliases()
        if self.installed:
            for row in self.mirrors:
                row.restore()
        self.slots.write(False)
        self.installed = False

    def retire_trial(self):
        """Exclusively lend back bounded programs after verified immediate undo."""
        if (self.slots.written or self.probes.entries or self.retired_calls or self.unidentified
                or self.parameter_misses):
            return
        for symbol, (lease, obj) in self.leaves.items():
            namespace = getattr(obj, "__dict__", {})
            caches = namespace.get("device_caches")
            if (not self.launches[symbol] or not isinstance(caches, dict) or "run" in namespace
                    or namespace.get("pre_run_hooks")):
                continue
            # Unknown backend layouts and large specialization sets expire.
            if (len(caches) != 1 or not all(isinstance(row, tuple) and row and
                    isinstance(row[0], dict) and 0 < len(row[0]) <= 8 for row in caches.values())):
                continue
            if len(self.standby) >= 4:
                self.standby.pop(next(iter(self.standby)))
            self.standby[lease] = obj
        self.leaves.clear()

    def stats(self):
        return {"helpers": dict(self.helpers), "launches": dict(self.launches),
                **({"cpu_mirrors": self.view_evidence} if self.mirrors else {}),
                **({"native": dict(self.native)} if self.entries else {}),
                "reused_jit": list(self.reused),
                "parameters": self.parameters.copy(), "parameter_misses": self.parameter_misses,
                "captures": dict(self.captures), "binaries": dict(self.binaries),
                "in_graph": self.in_graph, "recordings": self.recordings,
                "unidentified": self.unidentified, "retired_calls": self.retired_calls,
                "live_bindings": len(self.slots.written), "probes": len(self.probes.written)}

"""Prepare live Python and Triton declarations as one reversible Worker patch.

Only the trusted controller can sign these declarations. Preparing definitions
uses private globals and the existing runtime imports. No user checkout is
imported, and no source probe remains on the serving path.
"""
import ast
import __future__
from collections import ChainMap, Counter
from hashlib import sha256
from importlib.machinery import ModuleSpec, PathFinder
import os
from pathlib import Path
import sys
from types import CellType, CodeType, FunctionType, ModuleType
from uuid import uuid4

from ..managed.source import _compile_body, _installed_node, _tree_hash
from .bindings import _MISSING, Slots as _Slots, declaration_owner as _owner, read as _read, references


def _same_constant(value, expected):
    if expected is None:
        return value is _MISSING
    return type(value) is type(expected) and type(value) in (int, bool, float) and repr(value) == repr(expected)


def _module(name):
    mod = sys.modules.get(name)
    if not isinstance(mod, ModuleType):
        raise ValueError("dependency not loaded: " + name)
    return mod


def _jit_body(kernel):
    from ..managed.jit_chain import _inner
    from ..managed.source import joint_jit
    inner = _inner(kernel)
    if inner:
        depth, fn = inner
        node = _installed_node(fn)
        if depth == len(node.decorator_list) and joint_jit(node):
            return fn
    raise ValueError("unrecognized Triton decorator chain")


def _check_function(original, item, name, compiled_files=None):
    if "previous_import" in item:
        provider, field = item["previous_import"]
        if not field or original is _MISSING or _read(_module(provider), field) is not original:
            raise ValueError("imported provider changed: " + name)
        return
    if item["operation"] == "add":
        if original is not _MISSING:
            raise ValueError("definition already exists: " + name)
        return
    if isinstance(original, (staticmethod, classmethod)):
        original = original.__func__
    is_jit = item.get("previous_kind", item["kind"]) == "triton"
    fn = _jit_body(original) if is_jit else original
    if type(fn) is not FunctionType or _tree_hash(_installed_node(fn)) != item["before"]:
        raise ValueError("baseline definition changed: " + name)
    from .definitions import _compiled_body
    _compiled_body(fn, {"qualname": fn.__qualname__}, compiled_files)
    if is_jit and not callable(getattr(original, "run", None)):
        raise ValueError("unrecognized Triton launcher: " + name)


def consumers(symbols):
    from .dependencies import index
    return index.consumers(symbols)


def _changed_kernels(recipe):
    return [name + "." + key for name, row in recipe["modules"].items()
            for key, item in (row["definitions"] | row.get("displaced", {})).items()
            if item.get("previous_kind", item["kind"]) == "triton" and "previous_import" not in item
            and item["operation"] != "add"]


def _extends(a, b, withdrawn=(), restored=()):
    def origins(row):
        # A rename appears as deletion of the startup slot plus a new JIT.
        # The startup hash still has to match. The old slot stays absent,
        # and reference discovery rejects aliases with no known successor.
        result = {key: ("import", binding) for key, binding in row["imports"].items()}
        for key, item in row["definitions"].items():
            if (item["kind"] == "triton" and item["operation"] in ("modify", "rebuild", "delete")
                    and item["before"] and not item.get("previous_kind") and "previous_import" not in item):
                result[key] = ("jit", item["before"])
            else:
                result[key] = (item["kind"], item["operation"], item["before"],
                               item.get("previous_kind"), item.get("previous_import"))
        for key, item in row.get("displaced", {}).items():
            result[key] = (("jit", item["before"]) if item["kind"] == "triton"
                           else ("displaced", item, row["imports"][key]))
        return result

    current = origins(b)
    return (a["base"] == b["base"] and a.get("constants", {}).keys() <= b.get("constants", {}).keys() | set(restored)
            and all(current.get(key) == origin or (key in withdrawn or key in restored) and key not in current
                    for key, origin in origins(a).items()))


def inspect_modules(bundle, prior=None):
    """Dry-run validation. Do not import lazy modules or create a JIT object."""
    loaded, compiled_files = {}, {}
    for name, alias, parent, field, source in bundle.get("module_stores", ()):
        namespace = vars(_module(name))
        target = _module(parent)
        if (type(target) is not ModuleType or namespace.get(alias) is not target
                or source not in namespace or vars(target).get(field) is not namespace[source]):
            raise ValueError("framework module binding changed: " + parent + "." + field)
    if bundle.get("artifacts"):
        from .extensions import preflight
        preflight(bundle["artifacts"])
    if prior and (not prior.sealed or not prior.owned() or not prior.live.keys() <= bundle["modules"].keys()):
        raise ValueError("joint predecessor changed")
    from ..managed.changes import withdrawn_additions
    from .restore_bindings import validate
    restored = validate(prior, bundle)
    removed = withdrawn_additions(prior.recipe, bundle) if prior else {}
    if bundle.get("withdrawn", {}) != removed:
        raise ValueError("incomplete withdrawal of added bindings")
    for name, change in bundle["modules"].items():
        for key in change.get("displaced", {}):
            if key not in change["imports"] or name + "." + key not in bundle.get("artifacts", {}):
                raise ValueError("unverified native substitute: " + name + "." + key)
        retained = prior.recipe["modules"].get(name, {}) if prior else {}
        private = bool(retained) and name in prior.recipe.get("retired_modules", ())
        if private and name not in bundle.get("retired_modules", ()):
            raise ValueError("restore a retired module before changing its declarations: " + name)
        if retained:
            if (not private and prior.live[name] is not _module(name)
                    or not _extends(retained, change, removed.get(name, ()), restored.get(name, ()))):
                raise ValueError("joint predecessor has different bindings: " + name)
            for key in removed.get(name, ()):
                # A slot introduced over an absent startup binding can be
                # removed. Never infer this from a missing diff alone.
                symbol = name + "." + key
                old = _read(prior.live[name], key)
                item = retained["definitions"].get(key)
                added = (item and item["operation"] == "add" and not item["before"]
                         and "previous_import" not in item and "previous_kind" not in item)
                native = (symbol in prior.entries and prior.entries[symbol] is old
                          and key not in retained.get("displaced", {})
                          and key in retained["imports"] and retained["imports"][key][0] is None)
                imported = False
                origin, target = retained["imports"].get(key, (None, None))
                if origin is None and target and symbol not in prior.entries:
                    provider = _module(target[0])
                    imported = old is (provider if target[1] is None else _read(provider, target[1]))
                if old is _MISSING or not (added or native or imported):
                    raise ValueError("cannot retire an unverified binding: " + symbol)
        elif change["base"] is None:
            parent, _, leaf = name.rpartition(".")
            owner = _module(parent)
            if (name in sys.modules or leaf in vars(owner) or not hasattr(owner, "__path__")
                    or PathFinder.find_spec(name, owner.__path__) is not None):
                raise ValueError("module already exists or parent is unavailable: " + name)
            continue
        mod = prior.live[name] if private else _module(name)
        file = vars(mod).get("__file__")
        if change["base"] is not None and (not file or sha256(Path(file).read_bytes()).hexdigest() != change["base"]):
            raise ValueError("installed dependency differs: " + name)
        loaded[name] = mod
        for key, digest in change.get("bridges", {}).items():
            _check_function(_read(mod, key), {"kind": "python", "operation": "observe", "before": digest},
                            name + "." + key, compiled_files)
        for key, (old, _) in change.get("constants", {}).items():
            if key in retained.get("constants", {}):
                continue
            if not _same_constant(_read(mod, key), old):
                raise ValueError("stale launch constant: " + name + "." + key)
        for key, item in (change["definitions"] | change.get("displaced", {})).items():
            if key in retained.get("definitions", {}) or key in retained.get("displaced", {}):
                continue
            owner, field = _owner(mod, key)
            _check_function(_read(owner, field), item, name + "." + key, compiled_files)
    if bundle.get("owned_state"):
        if prior:
            raise ValueError("restore the retained workspace before changing its owner")
        checked = set()
        for symbol, row in bundle["owned_state"].items():
            module, cls, _ = symbol.rsplit(".", 2)
            if (module, cls) in checked:
                continue
            owner = vars(loaded[module])[cls]
            _check_function(_read(owner, "__init__"),
                            {"kind": "python", "before": row["init"], "operation": "observe"},
                            module + "." + cls + ".__init__", compiled_files)
            checked.add((module, cls))
    changed = _changed_kernels(bundle)
    changed.extend(name + "." + key for name, keys in restored.items() for key, row in keys.items()
                   if row["kind"] == "triton")
    if prior:
        changed.extend(prior.launches)
    from .dependencies import index
    aliases = {}
    if bundle.get("jit_tables") and index.table_consumers(changed) != bundle["jit_tables"]:
        raise ValueError("live kernel table changed after planning")
    from ..managed.changes import executor_metadata
    # Only validated withdrawals are covered consumers. Other compiled
    # callers, including those outside the edited files, must still resolve.
    retired = {name + "." + key for name, keys in removed.items() for key in keys}
    retired.update(name + "." + key for name, keys in restored.items() for key in keys)
    missing = (set(index.consumers(changed, aliases_out=aliases)) - retired
               - {row["symbol"] for row in bundle["changes"]} - executor_metadata(bundle))
    for symbol, provider in bundle.get("overrides", {}).items():
        if aliases.get(symbol) != provider:
            raise ValueError("platform JIT override changed: " + symbol)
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


def _trim_scope(scope, change):
    """Drop unrelated module state from private JIT namespaces after linking."""
    keep = {"__name__", "__file__", "__package__", "__builtins__", "__spec__", "tl", "triton", "__rsi_source_pin__"}
    for item in change["definitions"].values():
        if item["kind"] != "triton" or not item["source"]:
            continue
        for node in ast.walk(ast.parse(item["source"])):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                keep.add(node.id)
            elif isinstance(node, ast.Constant) and type(node.value) is str:
                # Runtime annotation resolution may consult a quoted type.
                keep.add(node.value.partition(".")[0])
    if keep.intersection({"globals", "locals", "eval", "exec", "vars"}):
        return
    for key in scope.keys() - keep:
        del scope[key]


class Joint:
    def __init__(self, recipe, graph_roots, *, sources, standby=None, revision=None, prior=None, sites=None, roots=(),
                 drivers=(), compiled=False, plain=False):
        self.plain = plain
        from .programs import preparing
        self.programs = preparing()
        self.live = inspect_modules(recipe, prior)
        self.mirrors, self.view_evidence = [], []
        if recipe.get("private_methods"):
            from .mirrors import capture
            self.mirrors, self.view_evidence = capture(recipe, sites)
        self.prior = prior
        self.sealed = False
        self.installed = False
        self.guards = ChainMap()
        self.recipe = recipe
        # The worker and sites already own these roots. Never retain an inventory.
        self.roots = tuple(roots) + tuple(t.owner for t in (sites or {}).values())
        self.slots = _Slots()
        self.probes = _Slots()
        self.sources = sources
        self.launches = dict.fromkeys(recipe["launches"], 0)
        self.captures = dict.fromkeys(recipe["launches"], 0)
        self.trace = self.paths = None
        self.eager_launches = Counter()
        self.helpers = {}
        self.helper_digests = {}
        self.compiler_codes = {} if compiled else None
        self.native = {}
        self.host_images = {}
        self.entries = {}
        self.binaries = Counter()
        from ..verifier.adapters.triton import Launches
        self.observations = Launches()
        self.parameters = {}
        self.parameter_misses = 0
        self.unidentified = self.retired_calls = 0
        self.standby = standby
        self.revision = revision
        self.leaves = {}
        self.reused = []
        self.recording_specs = [] if graph_roots and not plain else None
        self._build()
        self.retired = set()
        if recipe.get("retired_modules"):
            from .retirement import isolate
            self.retired = isolate(recipe, self.live, self.slots, self.replacements, prior)
        from .executors import CompiledLaunches
        self.executors = CompiledLaunches(recipe, sites or {}, self.slots, self.replacements, prior, self.roots)
        from .saved_programs import SavedPrograms
        self.saved = SavedPrograms(recipe, sites or {}, self.replacements)
        for entry in self.saved.reverse.values():
            self._observe(Joint._watch_saved, *entry)
        self._discover_bindings()
        self.executors.attach(self.slots)
        from ..managed.changes import _closure, driver_helpers
        driver_only = driver_helpers(recipe["dependencies"], graph_roots, drivers, self.helper_digests)
        self.driver_helpers = dict.fromkeys(sorted(driver_only), 0)
        self.in_graph = sorted((self.launches.keys() | self.helpers.keys())
                               & _closure(recipe["dependencies"], graph_roots) - driver_only
                               - set(self.compiler_codes or ()))
        captured = {path + "@executor" for name, route in recipe.get("executors", {}).items()
                    if name in graph_roots for path in route["receivers"]}
        for label, row in self.executors.sites.items():
            self.helpers[label] = self.captures[label] = 0
            if label in captured:
                self.in_graph.append(label)
            self._observe(Joint._watch_executor, row, label)
        self.recordings = {}
        self.workspaces = None
        if recipe.get("owned_state"):
            from .owned_state import Workspaces
            if compiled:
                raise ValueError("compiled execution requires a known workspace owner")
            self.workspaces = Workspaces(recipe["owned_state"], sites, self.live, self.roots, self.slots)

    def capture_vector(self):
        return tuple(self.captures[key] for key in self.in_graph)

    def record(self, size, start, end):
        hits = {key: b - a for key, a, b in zip(self.in_graph, start, end)}
        warm = self.paths["capture"][str(size)] if self.paths else None
        for key in self.in_graph:
            if warm is not None and (key in self.launches or key in self.entries or key in self.helper_digests):
                if hits.get(key) != sum(warm.get(key, {}).values()):
                    raise ValueError(f"inconsistent joint capture: shape={size}, symbol={key}")
            elif hits.get(key, 0) <= 0:
                raise ValueError(f"missing joint capture: shape={size}, first={key}")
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

        def link(old, fresh, symbol):
            if replaced.setdefault(id(old), (old, fresh, symbol))[1] is not fresh:
                raise ValueError("ambiguous successor for shared binding: " + symbol)

        self.restored, self.startup_guards, self.undo_guards = {}, {}, set()
        if self.recipe.get("restored_bindings"):
            from .restore_bindings import stage
            self.restored = stage(self, scopes, link)

        while pending:
            ready = [name for name in sorted(pending) if not any(
                new and new[0] in pending and new[0] != name
                for old, new in modules[name]["imports"].values())]
            if not ready:
                raise ValueError("cyclic change to module imports")
            for name in ready:
                change, owner, env = modules[name], self.live[name], scopes[name]
                retained = self.prior.recipe["modules"].get(name, {}) if self.prior else {}
                linked = bool(retained) or change["base"] is not None
                for key in self.recipe.get("withdrawn", {}).get(name, ()):
                    # Save the exact value for rollback. Discovery rejects any
                    # aliases still reachable outside this update's own slots.
                    previous = _read(owner, key)
                    symbol = name + "." + key
                    self.slots.add(owner, key, _MISSING)
                    # Withdrawing a from-import owns its local slot only.
                    # Its provider may still serve unrelated layers. If this
                    # revision also withdraws the provider, its own definition
                    # will independently check for escaping references.
                    if key not in retained["imports"] or symbol in self.prior.entries:
                        link(previous, _MISSING, symbol)
                    env.pop(key)
                    if key in retained["definitions"]:
                        self._retain(previous, retained["definitions"][key]["kind"], symbol)
                for key, (old, new) in change.get("constants", {}).items():
                    if key in retained.get("constants", {}):
                        old = retained["constants"][key][1]
                    if not _same_constant(_read(owner, key), old):
                        raise ValueError("launch constant changed: " + name + "." + key)
                    self.slots.add(owner, key, new)
                    env[key] = new
                for key, (old, new) in change["imports"].items():
                    inherited = key in retained.get("imports", {})
                    if inherited:
                        old = new
                    symbol = name + "." + key
                    artifact = self.recipe.get("artifacts", {}).get(symbol)
                    displaced = change.get("displaced", {}).get(key)
                    if displaced and not inherited:
                        previous = _read(owner, key)
                        if key not in retained.get("definitions", {}):
                            _check_function(previous, displaced, symbol)
                        if previous is not _MISSING:
                            self._retain(previous, displaced["kind"], symbol)
                    else:
                        previous = self.prior.entries[symbol] if inherited and artifact else imported(old, False)
                    if _read(owner, key) is not previous:
                        raise ValueError("stale import: " + name + "." + key)
                    if artifact:
                        from .extensions import bind
                        if tuple(new) != (artifact["module"], artifact["entry"]):
                            raise ValueError("extension binding differs from declaration")
                        value = bind(symbol, artifact, self.host_images)
                        if (inherited or displaced) and previous is not _MISSING and value is not previous:
                            link(previous, value, symbol)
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
                    if item.get("executor_method"):
                        # Keep saved method identities. Its body runs against
                        # the new holder during warmup, before launch probes.
                        node = self.sources.parse(name, key, item["source"]).body[0]
                        body = _compile_body(node, {"module": name, "qualname": key}, self.sources.filename)
                        if type(old) is not FunctionType or old.__code__.co_freevars != body.co_freevars:
                            raise ValueError("compiled executor method changed: " + full)
                        self.slots.add(old, "__code__", body)
                        continue
                    fresh = _MISSING
                    if item["source"]:
                        fresh = self._definition(name, key, change, item, env)
                    previous_kind = (item["kind"] if key in retained.get("definitions", {}) else
                                     "native" if key in retained.get("displaced", {}) else
                                     "import" if "previous_import" in item
                                     else item.get("previous_kind", item["kind"]))
                    if previous_kind == "native" and (
                            self.prior.entries.get(full) is not old
                            or sum(entry is old for entry in self.prior.entries.values()) != 1):
                        raise ValueError("ambiguous native predecessor: " + full)
                    if (old is not _MISSING and previous_kind in ("triton", "python")
                            and (previous_kind == "triton" or item["kind"] != previous_kind or fresh is _MISSING)):
                        self._retain(old, previous_kind, full)
                    if old is not _MISSING and previous_kind != "import" and (
                            item["kind"] == "triton" or item["kind"] != previous_kind):
                        link(old, fresh, full)
                    if item["kind"] == "triton":
                        if full in self.launches:
                            self._observe(Joint._watch_kernel, fresh, full)
                    elif fresh is not _MISSING:
                        if old is not _MISSING and previous_kind == "python":
                            if type(old) is not type(fresh):
                                raise ValueError("helper descriptor changed: " + full)
                            before, after = ((old.__func__, fresh.__func__) if type(old) in (staticmethod, classmethod)
                                             else (old, fresh))
                            if type(before) is not FunctionType or before.__closure__:
                                raise ValueError("unsupported helper signature change: " + full)
                            for attr in ("__code__", "__defaults__", "__kwdefaults__", "__annotations__", "__doc__"):
                                self.slots.add(before, attr, getattr(after, attr))
                            fresh = old
                        self._observe(Joint._watch_helper, fresh, full, item["source"], name, key)
                    elif old is not _MISSING:
                        link(old, fresh, full)
                        if type(old) in (staticmethod, classmethod):
                            link(old.__func__, fresh, full)
                    if linked and name not in self.recipe.get("retired_modules", ()):
                        self.slots.add(obj, field, fresh)
                    if obj is owner:
                        if fresh is _MISSING:
                            env.pop(field, None)
                        else:
                            env[field] = fresh
                pending.remove(name)
        for name, scope in scopes.items():
            if moves := modules[name].get("warmup_moves"):
                from .jit_scope import transfer
                transfer(self.live[name], scope, moves, replaced, _MISSING)
            # New modules own their public namespace. Never trim one of those.
            if scope is not vars(self.live[name]):
                _trim_scope(scope, modules[name])
        self.replacements = replaced
        self.rebound = 0

    def _discover_bindings(self):
        """Discover newly stored references as well as aliases present at prepare."""
        if self.retired:
            from .retirement import check_readers
            check_readers(self.recipe, self.live, self.roots, self.retired)
        bound = references(self.replacements, self.roots, skip=self.slots.entries, excluded=self.retired,
                           check_owner=self.executors.check_owner if self.executors.holders else None)
        self.rebound += len(bound.entries)
        self.slots.entries.update(bound.entries)

    def _definition(self, module, key, change, item, env):
        filename = self.sources.filename
        tree = self.sources.parse(module, key, item["source"])
        node = tree.body[0]
        if node.name != key.split(".")[-1]:
            raise ValueError("unexpected declaration")
        flags = __future__.annotations.compiler_flag if change["future"] else 0
        code = compile(tree, filename, "exec", flags=flags, dont_inherit=True)
        symbol = module + "." + key
        lease = None
        if self.standby is not None and item["kind"] == "triton" and symbol in self.launches:
            leaf = _leaf_scope(node, code, env)
            if leaf is not None:
                # Retain only a private namespace and its linecache pin. Keep
                # Triton's normal argument specialization and dispatch intact.
                env = leaf
                lease = (self.revision, symbol, filename, flags, env["triton"], env.get("tl"),
                         env["triton"].jit, sha256(repr(sorted(os.environ.items())).encode()).digest())
                cached = self.standby.pop(lease, None)
                if cached is not None:
                    self.leaves[symbol] = lease, cached
                    self.reused.append(symbol)
                    return cached
        if item["kind"] == "triton":
            # A cached JIT can outlive the trial. Pin its lazy source in
            # private globals only, never in an application's live module.
            if env is not vars(self.live[module]):
                env["__rsi_source_pin__"] = self.sources.pin
            from ..managed.source import joint_jit
            from ..managed.jit_config import named_default
            if not joint_jit(node, env):
                raise ValueError("invalid or unbounded live tuning parameters: " + symbol)
            for default in node.args.defaults + node.args.kw_defaults:
                if isinstance(default, (ast.Subscript, ast.Name)) and not named_default(default, env):
                    raise ValueError("unverified kernel default: " + symbol)
        local = {}
        exec(code, env, local)
        value = local[node.name]
        if item["kind"] == "triton":
            if not callable(getattr(value, "run", None)):
                raise ValueError("no executable JIT object: " + key)
            from .triton_programs import attach
            if not attach(value, launcher=symbol) and lease is not None:
                self.leaves[symbol] = lease, value
            return value
        descriptor = type(value) if type(value) in (staticmethod, classmethod) else None
        fn = value.__func__ if descriptor else value
        if type(fn) is not FunctionType or fn.__closure__:
            raise ValueError("unsupported new helper: " + key)
        body, closure = fn.__code__, None
        if "." in key:
            # Compile the class lexical scope just as the temporary probe does.
            # Preserve name mangling and bind super() to the existing class.
            body = _compile_body(node, {"module": module, "qualname": key}, filename)
            if body.co_freevars == ("__class__",):
                closure = (CellType(_owner(self.live[module], key)[0]),)
            elif body.co_freevars:
                raise ValueError("unknown helper closure: " + key)
        # Regular helpers see subsequent changes to the application's module
        # globals. Only the JIT specialization owns a private compile namespace.
        fresh = FunctionType(body, vars(self.live[module]), fn.__name__, fn.__defaults__, closure)
        fresh.__kwdefaults__, fresh.__annotations__ = fn.__kwdefaults__, fn.__annotations__
        fresh.__qualname__ = key
        return descriptor(fresh) if descriptor else fresh

    def _retain(self, value, kind, symbol):
        # Every withdrawn implementation can become live on undo, including
        # the parent's temporary kernel when a successor restores a fallback.
        from .restore_bindings import remember
        remember(self, value, kind, inverse=True)
        if kind == "triton":
            self._observe(Joint._watch_kernel, value, symbol, True)

    def _observe(self, watch, *args):
        if self.plain:
            if watch is Joint._watch_helper:
                self.helpers[args[1]] = self.captures[args[1]] = 0
            return
        # Keep the recipe for an interrupted undo, never the probe closures.
        if self.recording_specs is not None:
            self.recording_specs.append((watch, args))
        watch(self, *args)

    def reprobe(self):
        if (not self.sealed or not self.installed or not self.owned() or self.recording_specs is None
                or self.probes.entries):
            raise RuntimeError("cannot observe recovered graph bindings")
        # Launch and helper totals belong to this revision. Graph evidence
        # belongs only to the current generation. Graph-external helpers do
        # not have to run during capture to retain their verified totals.
        self.recordings.clear()
        self.paths = None
        self.captures = dict.fromkeys(self.captures, 0)
        for watch, args in self.recording_specs:
            watch(self, *args)
        self.probes.write(True)

    def _watch_native(self, owner, key, symbol, digest, entry):
        import torch
        from .programs import Entry
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        self.entries[symbol] = entry
        self.helpers.setdefault(symbol, 0)
        self.captures[symbol] = 0

        def observed(*args, **kwargs):
            in_graph = capture and capture()
            result = entry(*args, **kwargs)
            if isinstance(entry, Entry):
                entry.program.verified(in_graph, self.trace)
            self.helpers[symbol] += 1
            if in_graph:
                self.captures[symbol] += 1
            elif self.trace is None:
                self.eager_launches[symbol] += 1
            if self.trace is not None:
                self.trace.record(symbol, digest, in_graph)
            self.native[symbol] = digest
            return result

        # The module slot first receives the built-in, then its temporary probe.
        self.probes.entries[id(owner), key] = owner, key, entry, observed

    def _watch_helper(self, raw, full, source, module, key):
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        fn = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
        self.helpers.setdefault(full, 0)
        self.captures[full] = 0
        digest = self.helper_digests[full] = sha256(source.encode()).hexdigest()
        updated = self.slots.entries.get((id(fn), "__code__"))
        code = updated[3] if updated else fn.__code__
        if self.compiler_codes is not None:
            # AOT inlines ordinary helpers. An entry probe would be compiled
            # into the graph itself. Observe Dynamo's exact code objects instead.
            self.compiler_codes[full] = code
            return

        def enter():
            on_stream = capture and capture()
            self.helpers[full] += 1
            if on_stream:
                self.captures[full] += 1
            elif self.trace is None and full not in self.driver_helpers:
                self.eager_launches[full] += 1
            if self.trace is not None:
                self.trace.record(full, digest, on_stream)

        marker = "_ascend_hr_helper_" + uuid4().hex
        self.probes.add(fn.__globals__, marker, enter)
        node = self.sources.parse(module, key, source).body[0]
        call = ast.increment_lineno(ast.parse(marker + "()"), node.lineno - 1).body[0]
        node.body.insert(int(ast.get_docstring(node) is not None), call)
        probe = _compile_body(node, {"qualname": key, "module": module}, code.co_filename)
        self.probes.add(fn, "__code__", probe)
        # A signature replacement first writes the real code, then its probe.
        self.probes.entries[(id(fn), "__code__")] = fn, "__code__", code, probe

    def _record_program(self, symbol, compiled, capture, frame=None, kernel=None):
        from .paths import dispatched_program
        plan = compiled
        compiled = dispatched_program(compiled)
        if (self.programs is not None and compiled is not None
                and not self.programs.verified_jit(compiled, capture, self.trace, symbol)):
            # Returning an old compiled object is not evidence for the fresh
            # launcher, even when the compiler reused the same binary digest.
            self.unidentified += 1
            return
        self.launches[symbol] += 1
        if capture:
            self.captures[symbol] += 1
        elif self.trace is None:
            self.eager_launches[symbol] += 1
        binary = getattr(compiled, "hash", None)
        if not isinstance(binary, (str, bytes)) or not binary.strip():
            self.unidentified += 1
        else:
            raw = binary.encode() if isinstance(binary, str) else binary
            digest = sha256(raw).hexdigest()
            self.binaries[digest] += 1
            if frame is not None:
                self.trace.note(symbol, compiled, digest, capture, frame, plan, kernel)

    def _watch_saved(self, fresh, old, symbol):
        self.saved.probe(self, fresh, old, symbol)

    def _watch_executor(self, row, label):
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)

        def record(program):
            active = capture and capture()
            self._record_program(row.symbol, program, active)
            self.observations.record(row.symbol, row.fresh, (), {}, program, bool(active), caller=label)
            self.helpers[label] += 1
            if active:
                self.captures[label] += 1

        row.probe(self.probes, record)

    def _watch_kernel(self, kernel, symbol, retired=False):
        import torch
        # An autotuner can discard the compiled handle returned by run().
        # Observe the innermost JIT launch, preserving the outer tuning cache.
        body = _jit_body(kernel)
        while kernel.fn is not body:
            kernel = kernel.fn
        run = kernel.run
        parameters = self.recipe.get("parameters", {}).get(symbol)
        positional = body.__code__.co_varnames[:body.__code__.co_argcount] if parameters else ()
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)

        def observed(*args, **kwargs):
            if not self.saved.reverse:
                return dispatch(*args, **kwargs)
            thread = self.saved.local
            previous = getattr(thread, "jit", False)
            thread.jit = True
            try:
                return dispatch(*args, **kwargs)
            finally:
                thread.jit = previous

        def dispatch(*args, **kwargs):
            frame = None
            control = self.trace is not None and getattr(self.trace.thread, "previous", False)
            if self.trace is not None and symbol in self.trace.symbols and (not retired or control):
                with self.trace.launch() as frame:
                    compiled = run(*args, **kwargs)
            else:
                compiled = run(*args, **kwargs)
            if not kwargs.get("warmup"):
                if control and retired and frame is not None:
                    from .paths import dispatched_program
                    program = dispatched_program(compiled)
                    binary = getattr(program, "hash", None)
                    if not binary:
                        raise ValueError("missing reference program")
                    raw = binary.encode() if isinstance(binary, str) else binary
                    self.trace.note(symbol, program, sha256(raw).hexdigest(), False, frame)
                elif retired:
                    self.retired_calls += 1
                else:
                    recording = bool(capture and capture())
                    self._record_program(symbol, compiled, recording, frame, kernel)
                    self.observations.record(symbol, kernel, args, kwargs, compiled, recording)
                    if parameters:
                        self._record_parameters(symbol, parameters, positional, args, kwargs)
            return compiled

        self.probes.add(kernel, "run", observed)

    def _record_parameters(self, symbol, expected, positional, args, kwargs):
        from ..managed.changes import tile_sample
        values = dict(zip(positional, args))
        if values.keys() & kwargs.keys():
            self.parameter_misses += 1
            return
        values.update(kwargs)
        actual = {}
        for name, declaration in expected.items():
            value = values.get(name)
            if type(declaration) is int:
                sample = target = declaration
            else:
                sample = tile_sample(declaration, values.get(declaration["dimension"]))
                target = sample["value"] if sample else None
            if type(value) is not int or value != target:
                self.parameter_misses += 1
                return
            # Check each launch, retaining a bounded witness per parameter.
            # If any input can distinguish two caps, the widest one can.
            prior = self.parameters.get(symbol, {}).get(name)
            actual[name] = (prior if isinstance(prior, dict) and prior["size"] > sample["size"] else sample)
        self.parameters[symbol] = actual

    def _late_aliases(self):
        # Late imports/registrations are not part of the original write set.
        # Only reverse implementations actually created by this revision.
        reverse, created = {}, set()
        for owner, key, old, new in self.slots.entries.values():
            if owner is sys.modules and old is _MISSING:
                created.add(id(new))
                reverse[id(new)] = new, old, key
        for name, change in self.recipe["modules"].items():
            mod = self.live[name]
            restored = self.recipe.get("restored_bindings", {}).get(name, {})
            moves = {after: before for before, after in change.get("warmup_moves", {}).values()}
            functions = {key for key, row in restored.items() if row["kind"] in ("python", "triton")}
            for key in change["definitions"].keys() | change["imports"].keys() | functions:
                owner, field = _owner(mod, key)
                current = _read(owner, field)
                symbol = name + "." + key
                if current is _MISSING or (key in change["imports"] and symbol not in self.entries):
                    continue
                entry = self.slots.entries.get((id(owner), field))
                if entry is None and id(mod) not in created:
                    continue  # An in-place body update preserves all aliases.
                previous = entry[2] if entry else _MISSING
                if key in moves:
                    # The added global had no previous value. The live
                    # holder did, so a late alias has an unambiguous undo.
                    previous = self.slots.entries[(id(mod), moves[key])][2]
                if type(current) in (staticmethod, classmethod):
                    current = current.__func__
                    if type(previous) in (staticmethod, classmethod):
                        previous = previous.__func__
                # Two old kernels may now share one fused native callable.
                # Existing aliases have individual undo records, but a new
                # alias cannot be assigned to either predecessor by guessing.
                if id(current) in reverse and reverse[id(current)][1] is not previous:
                    previous = _MISSING
                reverse[id(current)] = current, previous, symbol
        if self.executors and self.sealed:
            reverse.update(self.executors.undo_links())
        reverse.update(self.saved.reverse)
        late = references(reverse, self.roots, skip=self.slots.entries, excluded=created, rollback=True)
        self.slots.adopt_undo(late)

    def owned(self):
        if self.workspaces and not self.workspaces.valid(self.slots):
            return False
        if not all(row.valid() for row in self.mirrors):
            return False
        if not self.slots.owned(self.probes.written) or self.probes.written and not self.probes.owned():
            return False
        if self.sealed and self.installed:
            if not self.executors.current():
                return False
            return all(slot in self.probes.written or _read(obj, key) is expected
                       for slot, (obj, key, expected) in self.guards.items())
        return all(slot in self.probes.written or _read(obj, key) is expected
                   for slot, (obj, key, expected) in self.startup_guards.items())

    def install(self, observe):
        self._discover_bindings()
        for row in self.executors.tables:
            if row.rebuilt:
                row.rebuild(self.slots)
        self.slots.write(True)
        if self.executors:
            for row in self.executors.tables:
                if not row.rebuilt:
                    row.rebuild()
            self.rebound += self.executors.bind(self.roots, self.slots)
        self.installed = True
        if observe:
            self.probes.write(True)

    def seal(self):
        if self.probes.written:
            self.probes.write(False)
        if self.executors and self.probes.entries and self.installed:
            self.executors.unwatch(self.probes, self.roots)
        if self.entries and self.probes.entries:
            # A late from-import during verification can retain an observer
            # even when the declaring module already has its built-in back.
            # Never reopen if the previous owner of that alias is unknown.
            escaped = {id(value): (value, entry, key) for obj, key, entry, value in self.probes.entries.values()
                       if isinstance(obj, ModuleType)}
            if references(escaped, self.roots).entries:
                raise RuntimeError("native probe escaped to an external binding")
        # Observers close over this revision. Release their references as
        # soon as all slots have been restored, even if cyclic GC is frozen.
        self.probes.entries.clear()
        if self.sealed or not self.installed:
            return
        # The canary may have lazily initialized a registry. Include its slots
        # in the same undo log before the final uninstrumented verification.
        self._discover_bindings()
        self.slots.write(True)
        self.rebound += self.executors.bind(self.roots, self.slots)
        # Freeze the exact installed version, including declarations in a
        # newly added module and unchanged aliases inherited from any parent.
        self.guards = self.prior.guards.new_child() if self.prior else ChainMap()
        self.guards.update(self.startup_guards)
        if self.workspaces:
            self.workspaces.check_links(self.slots, self.roots)
        self.executors.guard(self.guards)
        for entry, (owner, key, _, value) in self.slots.entries.items():
            self.guards[entry] = owner, key, value
        for name, change in self.recipe["modules"].items():
            restored = self.recipe.get("restored_bindings", {}).get(name, {})
            for key in change["imports"].keys() | change["definitions"].keys() | restored.keys():
                owner, field = _owner(self.live[name], key)
                obj = _read(owner, field)
                self.guards[id(owner), field] = owner, field, obj
                item = change["definitions"].get(key) or restored.get(key)
                if not item or item["kind"] not in ("python", "triton") or obj is _MISSING:
                    continue
                fn = _jit_body(obj) if item["kind"] == "triton" else obj.__func__ if isinstance(obj, (staticmethod, classmethod)) else obj
                if type(fn) is FunctionType:
                    self.guards[id(fn), "__code__"] = fn, "__code__", fn.__code__
        self.sealed = True

    def prepare_restore(self):
        if self.slots.written:
            if self.workspaces:
                self.workspaces.check_links(self.slots, self.roots, retiring=True)
            self._late_aliases()

    def restore(self, *, checked=False):
        self.seal()
        if not checked:
            self.prepare_restore()
        if self.installed:
            for row in self.mirrors:
                row.restore()
        self.slots.write(False)
        self.installed = False

    def retire_workspace(self):
        if self.workspaces:
            receipt = self.workspaces.retire(self.slots, self.guards)
            self.workspaces = None
            return receipt

    def retire_trial(self):
        """Exclusively lend back bounded programs after verified immediate undo."""
        if (self.executors or self.slots.written or self.probes.entries or self.retired_calls or self.unidentified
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
        from .paths import boundary_kernels
        return {"helpers": dict(self.helpers), "launches": dict(self.launches),
                **({"boundary_kernels": boundary_kernels(self.recipe)}
                   if self.paths and self.paths.get("boundaries") else {}),
                **({"helper_digests": dict(self.helper_digests)} if self.helper_digests else {}),
                **({"driver_helpers": dict(self.driver_helpers)} if self.driver_helpers else {}),
                **({"paths": self.paths, "eager_launches": dict(self.eager_launches)} if self.paths else {}),
                **self.executors.stats(),
                **({"saved_dispatches": {k: dict(v[0]) for k, v in self.saved.counters.items()},
                    "saved_captures": {k: dict(v[1]) for k, v in self.saved.counters.items()}}
                   if self.saved.counters else {}),
                **({"restored_bindings": dict(self.restored)} if self.restored and self.installed else {}),
                **({"cpu_mirrors": self.view_evidence} if self.mirrors else {}),
                **({"workspaces": self.workspaces.evidence} if self.workspaces and self.installed else {}),
                **({"native": dict(self.native)} if self.entries else {}),
                **({"host_images": dict(self.host_images)} if self.host_images else {}),
                "reused_jit": list(self.reused),
                "parameters": self.parameters.copy(), "parameter_misses": self.parameter_misses,
                "captures": dict(self.captures), "binaries": dict(self.binaries),
                "in_graph": self.in_graph, "recordings": self.recordings,
                "unidentified": self.unidentified + int(self.observations.overflow), "retired_calls": self.retired_calls,
                "observations": self.observations.export(),
                "expected_parameters": self.recipe.get("parameters", {}),
                "rebound_references": self.rebound, "live_bindings": len(self.slots.written),
                "invalidated_caches": (sum(key == "_compiled_cache" for _, key in self.slots.written)
                                       + sum(row.rebuilt for row in self.executors.tables)),
                "probes": len(self.probes.written)}

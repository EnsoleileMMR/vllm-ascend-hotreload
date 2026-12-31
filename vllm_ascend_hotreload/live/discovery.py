"""Demand-driven discovery for *one frozen edit*. Never import the edited package.

Only management RPCs construct an inventory. Paths in receipts are labels, never
instructions for getattr. Do not traverse devices, arbitrary iterators or properties.
"""
import ast
from collections import deque
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import sys
import types

from .family import definition_path, local_targets, receiver_budget
from .jit_scope import bindings as _jit_bindings
from . import jit_scope
from .sites import Target
from ..managed.planner import digest
from ..managed.source import _definition, _installed_node, dispatch_declarations, matches

_PACKAGES = ("vllm.", "vllm_ascend.")
# Bound traversal by the size of the host object graph, independent of tensor size.
_MAX_OBJECTS, _MAX_ENTRIES, _MAX_DEPTH = 65536, 1000000, 12


def _mapping(obj):
    """Read plain storage without invoking a user-defined __dict__ property."""
    cls = type(obj)
    for base in type.__getattribute__(cls, "__mro__"):
        descriptor = vars(base).get("__dict__")
        if descriptor is not None:
            if type(descriptor) in (types.GetSetDescriptorType, types.MemberDescriptorType):
                try:
                    value = descriptor.__get__(obj, cls)
                except (AttributeError, TypeError):
                    break
                if type(value) is dict:
                    return value
            break
    return {}


def stored_slots(obj):
    """Yield initialized Python storage slots, including inherited ones, without properties."""
    cls = type(obj)
    for base in type.__getattribute__(cls, "__mro__"):
        if "__slots__" not in vars(base):
            continue
        for name, slot in vars(base).items():
            if type(slot) is types.MemberDescriptorType and _descriptor(cls, name) is slot:
                try:
                    value = slot.__get__(obj, cls)
                except AttributeError:
                    continue
                yield name, value


def stored_fields(obj):
    """Read inherited slots before falling back to instance storage."""
    data = _mapping(obj)
    slots = dict(stored_slots(obj))
    return data | slots if slots else data


def _fields(obj):
    if type(obj) in (tuple, list):
        return enumerate(obj)
    if type(obj) is dict:
        return obj.items()
    return stored_fields(obj).items()


def _function(value):
    if type(value) in (classmethod, staticmethod, types.MethodType):
        value = value.__func__
    return value if type(value) is types.FunctionType else None


def _symbol(func):
    return (func.__module__, func.__qualname__) if func is not None else None


def _cached_methods(obj, func):
    """Find cached calls on this very instance, without running descriptors."""
    return tuple(sorted(name for name, value in stored_fields(obj).items()
                        if type(name) is str and type(value) is types.MethodType
                        and value.__self__ is obj and value.__func__ is func))


def _name(value):
    if type(value) is int and value >= 0:
        return str(value)
    if type(value) is str and not value.startswith("__") and value.isascii() and value.isidentifier():
        return value
    return None


def _supported(obj, module):
    cls = type(obj)
    if cls in (dict, tuple, list, types.SimpleNamespace):
        return True
    name = type.__getattribute__(cls, "__module__")
    return type(name) is str and (name == module or name.startswith(_PACKAGES))


def _descriptor(cls, name):
    for base in type.__getattribute__(cls, "__mro__"):
        if name in vars(base):
            return vars(base)[name]
    return None


def _owner(obj, symbol):
    module, qualname = symbol
    owner, _, name = qualname.rpartition(".")
    if not owner:
        return False
    return any(c.__module__ == module and c.__qualname__ == owner for c in type(obj).__mro__)


def _forward_provider(symbol):
    """Find a startup patch by the descriptor it actually installed.

    vLLM-Ascend can bind the same module function to several imported
    model classes. A matching spelling, an assignment in source or an
    inactive class alone is insufficient to accept an edit.
    """
    module, name = symbol
    mod = sys.modules.get(module)
    if "." in name or mod is None:
        return None, None
    fn = vars(mod).get(name)
    if type(fn) is not types.FunctionType or _symbol(fn) != symbol:
        return None, None
    classes = set()
    for cls in tuple(vars(mod).values()):
        if not issubclass(type(cls), type):
            continue
        fields = type.__getattribute__(cls, "__dict__")
        if fields.get("forward") is fn and isinstance(fields.get("__module__"), str):
            classes.add(fields["__module__"] + "." + type.__getattribute__(cls, "__qualname__"))
    if not classes:
        return None, None
    return fn, digest([module, name, sorted(classes)])


def _delegation(cls, name, symbol):
    """Resolve overrides that delegate to the requested definition via super().

    For example Ascend's scheduler chooses between its own policy and vLLM's.
    A syntactic call only permits preparation. Actual entry is still required.
    """
    chain = []
    for base in cls.__mro__:
        if name not in vars(base):
            continue
        fn = vars(base)[name]
        if type(fn) is not types.FunctionType:
            break
        if _symbol(fn) == symbol:
            return tuple(chain)
        if ("super" in fn.__globals__ or "__class__" not in fn.__code__.co_freevars
                or name not in fn.__code__.co_names):
            break
        try:
            cell = fn.__closure__[fn.__code__.co_freevars.index("__class__")]
            if cell.cell_contents is not base or not any(
                isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                and item.func.attr == name and ast.unparse(item.func.value) == "super()"
                for item in ast.walk(_installed_node(fn))
            ):
                break
        except (AttributeError, IndexError, OSError, SyntaxError, TypeError, ValueError):
            break
        chain.append((base, fn, fn.__code__))
    return ()


def _local_driver(roots):
    """Identify the exact managed object behind UniProcExecutor.driver_worker.

    The extension may live on the wrapper or on the driver. Never infer this
    relationship from parallel sizes, executor class names or a shared PID.
    """
    from .worker import Participant
    core = next((obj for label, obj in roots if label == "engine"), None)
    executor = stored_fields(core).get("model_executor")
    wrapper = stored_fields(executor).get("driver_worker")
    worker = stored_fields(wrapper).get("worker")
    if worker is not None:
        for obj in (worker, wrapper):
            participant = stored_fields(obj).get("_live_participant")
            if (type(participant) is Participant and participant.worker is worker
                    and participant.runner is stored_fields(worker).get("model_runner")
                    and participant.managed and participant.inventory_owner):
                return participant
    return None


def _registered_launchers(runner_fields, module):
    """Resolve vLLM's live warmup objects, which are dictionary keys, not layers.

    Only the direct launcher of a registered module singleton belongs here.
    Registration selects a potential model path. The ordinary call and capture
    probes must still attest execution. Never call get_warmup_keys or compile.
    """
    registry = runner_fields.get("jit_warmup_registry")
    root = "vllm.model_executor.warmup.jit_warmup"
    api, owner = sys.modules.get(root), sys.modules.get(module)
    config = runner_fields.get("vllm_config")
    if (registry is None or config is None or api is None or type(owner) is not types.ModuleType
            or type(registry) is not vars(api).get("JitWarmupRegistry")):
        return
    data = stored_fields(registry)
    table = data.get("_registrations")
    if type(table) is not dict or data.get("vllm_config") is not config:
        return
    if len(table) > _MAX_OBJECTS or len(vars(owner)) > _MAX_ENTRIES:
        raise ValueError("JIT warmup inventory exceeds discovery budget")
    base = jit_scope.warmup_base()
    names = {}
    for key, value in vars(owner).items():
        if _name(key):
            names.setdefault(id(value), []).append(key)
    for obj, entries in table.items():
        cls = type(obj)
        if (type(entries) is not list or not entries or id(obj) not in names
                or type.__getattribute__(cls, "__module__") != module
                or jit_scope.idle_warmup(obj, base) is None):
            continue
        yield "model._jit_" + digest([module, sorted(names[id(obj)])])[:24], obj


def _registered_receivers(module, symbol):
    """Read a module-local registry or one of its imported class's sibling registries.

    A registry may use shape tuples or enums as keys. Neither stringify those
    keys nor call a provider. Labels are re-resolved at prepare, never eval'd.
    Only direct receivers and one hop through a framework holder are eligible.
    """
    source = sys.modules.get(module)
    if type(source) is not types.ModuleType or not module.startswith(_PACKAGES):
        return
    owner = vars(source).get(symbol[1].split(".", 1)[0])
    if not isinstance(owner, type):
        return
    prefix = module.rpartition(".")[0] + "."
    seen, budget = set(), _MAX_ENTRIES
    for name, mod in sorted((k, m) for k, m in tuple(sys.modules.items())
                            if type(k) is str and k.startswith(prefix) and type(m) is types.ModuleType):
        namespace = vars(mod)
        if not any(v is owner for v in namespace.values()):
            continue
        for attr, table in tuple(namespace.items()):
            if type(table) is not dict or not _name(attr):
                continue
            budget -= len(table)
            if budget < 0:
                raise ValueError("registry discovery budget exceeded")
            for i, host in enumerate(table.values()):
                cls = type(host)
                origin = type.__getattribute__(cls, "__module__")
                if type(origin) is not str or not origin.startswith(prefix):
                    continue
                fields = stored_fields(host)
                budget -= len(fields)
                if budget < 0:
                    raise ValueError("registry holder budget exceeded")
                for key, obj in (("self", host), *fields.items()):
                    if not _name(key) or id(obj) in seen or not _owner(obj, symbol):
                        continue
                    seen.add(id(obj))
                    label = digest([name, attr, i, key])[:24]
                    yield "model._registry_" + label, obj


class Inventory:
    """Anchor a bounded walk at live engines, not every object in the interpreter."""

    def __init__(self, roots, module, *, shared=None, driver=None):
        self.owners = {}
        self.warmup_sites = set()
        self.file_hashes = {}
        self.compiled_files = {}
        self.call_imports = None
        self.shared = shared or {}
        self.aliases = []
        self.jit_refs = set()
        jit_classes = {id(t) for t in jit_scope.runtime_types()}
        warmup = jit_scope.warmup_base()
        self.driver_owner = driver.inventory_owner if driver is not None else None
        self.truncated = False
        self.limit = None
        depth_limit = int(os.getenv("ASCEND_HOTRELOAD_DISCOVERY_DEPTH", str(_MAX_DEPTH)))
        object_limit = int(os.getenv("ASCEND_HOTRELOAD_DISCOVERY_OBJECTS", str(_MAX_OBJECTS)))
        entry_limit = int(os.getenv("ASCEND_HOTRELOAD_DISCOVERY_ENTRIES", str(_MAX_ENTRIES)))
        if not (1 <= depth_limit <= 64 and 1 <= object_limit <= 1_000_000 and 1 <= entry_limit <= 10_000_000):
            raise ValueError("invalid discovery budget")
        queue = deque()
        seen = set()
        size = 0

        def visit(path, obj, depth):
            if id(obj) in seen or obj is None:
                return
            if depth > depth_limit or len(seen) >= object_limit:
                self.truncated = True
                self.limit = self.limit or ("depth" if depth > depth_limit else "objects")
                return
            seen.add(id(obj))
            if type(obj) not in (tuple, list, dict):
                self.owners[path] = obj
            queue.append((path, obj, depth))

        # Register all native module labels first. An alternate attribute pointing
        # to a layer cannot silently win over its canonical named_modules() path.
        for path, obj in roots:
            visit(path, obj, 0)
        while queue:
            path, obj, depth = queue.popleft()
            for key, value in _fields(obj):
                size += 1
                if size > entry_limit:
                    self.truncated = True
                    self.limit = "entries"
                    return
                field = _name(key)
                if field is None or (path.startswith("model") and field in ("_parameters", "_buffers", "_modules")):
                    continue
                # Never traverse the participant itself or its approval/probe objects.
                if field == "_live_participant":
                    continue
                if driver is not None and value is driver.worker and field == "worker" and (
                        path == "engine.model_executor.driver_worker"):
                    # Only this ownership edge is covered by the independently
                    # scanned worker. Still inspect callbacks, scheduler aliases,
                    # extra references and every other executor field.
                    continue
                label = path + "." + field
                ref = value.func if type(value) is partial else value
                if jit_classes:
                    owner = ref.__self__ if type(ref) is types.MethodType else ref
                    if id(type(owner)) in jit_classes or (warmup is not None and path.startswith(("api", "engine"))
                            and any(t is warmup for t in type.__getattribute__(type(owner), "__mro__"))):
                        self.jit_refs.add(id(owner))
                func = _function(ref)
                if func is not None:
                    # A host can save an upper-level launcher instead of the
                    # callee itself. Include direct callbacks from its other
                    # vLLM modules in the same bounded inventory walk.
                    if func.__module__ == module or (
                            path.startswith(("api", "engine")) and type(func.__module__) is str
                            and func.__module__.startswith(_PACKAGES)):
                        self.aliases.append((label, ref))
                elif id(value) not in seen and _supported(value, module):
                    visit(label, value, depth + 1)

    @classmethod
    def worker(cls, runner, module, worker=None):
        paths = [(("model." + key) if key else "model", obj)
                 for key, obj in runner.get_model().named_modules(remove_duplicate=False)]
        # named_modules(remove_duplicate=False) lists every registration. Its
        # first path wins the same way as the bounded walk below. Keep the
        # other paths as evidence for that owner, never as additional probes.
        registered, labels, shared = set(), set(), {}
        for path, obj in paths:
            if path in labels:
                raise ValueError("duplicate registered model path")
            labels.add(path)
            if id(obj) in registered:
                shared.setdefault(id(obj), []).append(path)
            registered.add(id(obj))
        shared = {key: tuple(sorted(names)) for key, names in shared.items()}
        # Static forward context is a second root for opaque operators. Its
        # layer names often contain dots and are not object expressions.
        # Prefer named_modules() and visit each additional layer only once.
        fields = stored_fields(runner)
        if fields.get("speculator") is not None:
            # The generic object walk stops at torch.nn.ModuleList. Use the
            # same registered tree as graph attribution, including on Draft.
            from .graph_runtime import model_root, registered_layers
            draft = model_root(fields["speculator"])
            if draft is not None and id(draft) not in registered and "_modules" in stored_fields(draft):
                for suffix, layer, _ in registered_layers(draft):
                    if id(layer) in registered:
                        continue  # A tied target/Draft layer has one receiver probe.
                    label = "model._draft" + suffix
                    if label in labels:
                        raise ValueError("ambiguous draft layer")
                    labels.add(label)
                    registered.add(id(layer))
                    paths.append((label, layer))
        config = stored_fields(fields.get("vllm_config")).get("compilation_config")
        contexts = {}
        for parent in (fields.get("compilation_config"), config):
            context = stored_fields(parent).get("static_forward_context")
            if type(context) is dict:
                contexts[id(context)] = context
        if contexts:
            for context in contexts.values():
                if len(context) > _MAX_ENTRIES:
                    raise ValueError("static forward context exceeds discovery budget")
                for key, layer in context.items():
                    if (type(key) is not str or id(layer) in registered or not _supported(layer, module)):
                        continue
                    label = "model._ctx_" + digest(key)[:24]
                    if label in labels:
                        raise ValueError("ambiguous static forward context layer")
                    labels.add(label)
                    registered.add(id(layer))
                    paths.append((label, layer))
        result = cls([("runner", runner), ("worker", worker), *paths], module, shared=shared)
        if fields.get("jit_warmup_registry") is not None:
            known = {id(obj) for obj in result.owners.values()}
            for label, launcher in _registered_launchers(fields, module):
                if id(launcher) in known:
                    continue
                if label in result.owners or len(result.owners) >= _MAX_OBJECTS:
                    raise ValueError("ambiguous or excessive JIT warmup owners")
                result.owners[label] = launcher
                result.warmup_sites.add(label)
        return result

    def receivers(self, identity):
        """Find original descriptors, shadowed methods and saved references."""
        symbol = identity["module"], identity["qualname"]
        name = symbol[1].rsplit(".", 1)[-1]
        provider, _ = _forward_provider(symbol)
        if provider is not None:
            name = "forward"

        def owns(obj):
            if provider is None:
                return _owner(obj, symbol)
            return _descriptor(type(obj), name) is provider

        sites, issues, refs = {}, [], []
        matched_classes, bound_classes, scopes = {}, set(), set()
        for path, obj in self.owners.items():
            if path in self.warmup_sites and name != "__call__":
                continue
            cls = type(obj)
            if cls not in matched_classes:
                matched_classes[cls] = owns(obj)
            if not matched_classes[cls]:
                continue
            key = path + "." + name
            descriptor = _descriptor(cls, name)
            func = _function(descriptor)
            delegates = _delegation(cls, name, symbol) if _symbol(func) != symbol else ()
            if name in _mapping(obj):
                issues.append({"site": key, "reason": "INSTANCE_OVERRIDE"})
            elif type(descriptor) not in (types.FunctionType, staticmethod, classmethod) or (_symbol(func) != symbol and not delegates):
                issues.append({"site": key, "reason": "OVERRIDDEN_METHOD",
                               "module": func.__module__ if func else None,
                               "qualname": func.__qualname__ if func else None})
            elif _descriptor(cls, "__getattribute__") is not object.__getattribute__:
                issues.append({"site": key, "reason": "DYNAMIC_DISPATCH"})
            else:
                if type(descriptor) in (classmethod, staticmethod):
                    # cls is shared by all instances of a concrete subclass.
                    # A static method has no receiver; attribute it to its defining function.
                    binding = cls if type(descriptor) is classmethod else func
                    scope = (binding, path.partition(".")[0], cls)
                    if binding in bound_classes:
                        # One probe per callable, but a class used by a runner
                        # and a model must still contribute both dependency paths.
                        if scope not in scopes:
                            refs.append(key)
                            scopes.add(scope)
                        continue
                    bound_classes.add(binding)
                    scopes.add(scope)
                target = Target(obj, name, path == "model" or path.startswith("model."), delegates)
                if delegates:
                    func = target.base_method()
                aliases = self.shared.get(id(obj), ())
                if aliases and (not target.in_model or not receiver_budget(aliases)
                                or any(not definition_path(p + "." + name) for p in aliases)):
                    issues.append({"site": key, "reason": "UNVERIFIED_RECEIVER"})
                sites[key] = replace(target, model_aliases=aliases, cached_methods=_cached_methods(obj, func))
                for base in cls.__mro__:
                    for attr, value in vars(base).items():
                        if attr != name and _function(value) is func:
                            refs.append(path + "." + attr)
        covered = {id(t.owner) for t in sites.values()} | {id(cls) for cls in bound_classes}
        for label, ref in self.aliases:
            if _symbol(_function(ref)) != symbol:
                continue
            refs.append(label)
            if type(ref) is types.MethodType and id(ref.__self__) not in covered:
                issues.append({"site": label, "reason": "UNVERIFIED_RECEIVER"})
        return sites, issues, sorted(set(refs))


def _host_dispatch_state(index, dispatch, implementation=None, *, helpers=()):
    """A shared NPU runtime can be initialized just by loading platform plugins."""
    names = {implementation} if implementation else set()
    names.update(helpers)
    if dispatch:
        names.add(dispatch.split("::", 1)[1].partition("(")[0])
    for cls in {type(obj) for obj in index.owners.values()}:
        for base in type.__getattribute__(cls, "__mro__"):
            for raw in vars(base).values():
                fn = _function(raw)
                if fn and names.intersection(fn.__code__.co_names):
                    return {"operator_user": True}
    npu = getattr(sys.modules.get("torch"), "npu", None)
    if not callable(getattr(npu, "is_initialized", None)):
        return {}
    try:
        if npu.is_initialized() is False:
            return {"device_uninitialized": True}
        width = npu.device_count()
        if type(width) is int and width > 0:
            allocated = [npu.memory_allocated(i) for i in range(width)]
            return {"device_uninitialized": False,
                    "no_device_tensors": all(type(v) is int and v == 0 for v in allocated)}
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return {}


def _helper_imports(identity, imports):
    """Only the participating model modules may hold direct imports of this helper."""
    callers = identity.get("model_callers")
    return bool(callers and imports is not None and set(imports) <= {n.rsplit(".", 2)[0] for n in callers})


def _caller_guards(index, identity, fn, checkout):
    """Guard unchanged model callers without installing probes on them."""
    from .definitions import _compiled_body
    module, name = identity["module"], identity["qualname"]
    if fn.__globals__ is not vars(sys.modules[module]) or fn.__globals__.get(name) is not fn:
        return
    guards, checked, files = [], set(), {}
    for key, stamp in identity["caller_bodies"].items():
        caller = {"module": module, "qualname": key, "kind": "python",
                  "file_hash": identity["file_hash"], "before": stamp}
        sites, issues, refs = index.receivers(caller)
        if (issues or not receiver_budget(sites) or not receiver_budget(refs)
                or any(not path.startswith("model.") for path in refs)):
            return
        for path, target in sites.items():
            if not target.in_model or not definition_path(path):
                return
            method = target.method
            body = _function(method)
            if body in checked:
                continue
            if (not matches(method, caller, checkout, file_hashes=index.file_hashes)
                    or body.__globals__ is not fn.__globals__ or name not in body.__code__.co_names
                    or name in body.__code__.co_varnames):
                return
            try:
                _compiled_body(body, caller, files)
            except (OSError, SyntaxError, ValueError, TypeError):
                return
            checked.add(body)
        guards.append((key, len(sites), _evidence(sites, refs)))
    return tuple(guards) if checked else None


def process(role, identity, roots, *, resolved=None, index=None):
    """A loaded module is evidence of import, not evidence of an active receiver."""
    if index is None and role == "engine":
        roots = tuple(roots)
        driver = _local_driver(roots)
        if driver is not None:
            index = Inventory(roots, identity["module"], driver=driver)
    if identity.get("kind") == "definition_group" and resolved is None:
        from ..managed.inventory import observe
        module = identity["module"]
        shared = index or (Inventory(roots, module) if sys.modules.get(module) is not None else None)
        return observe(identity, role, lambda item: process(role, item, roots, index=shared))
    module, name = identity["module"], identity["qualname"]
    mod = sys.modules.get(module)
    info = {"role": role, "pid": os.getpid(), "loaded": mod is not None, "receivers": [], "references": []}
    if mod is None:
        return info
    index = index or Inventory(roots, module)
    if index.driver_owner is not None:
        info["worker_owner"] = index.driver_owner
    sites, issues, refs = index.receivers(identity)
    if not receiver_budget(sites) or not receiver_budget(refs):
        issues.append({"reason": "RECEIVER_BUDGET", "receivers": len(sites), "references": len(refs)})
    else:
        info.update(receivers=sorted(sites), references=refs)
    if "." not in name and _function(vars(mod).get(name)) is not None:
        info["module_function"] = True
        host = identity
        if (role in ("api", "engine") and not index.driver_owner and identity.get("parent")
                and (identity.get("host_before") or identity.get("dispatch_base")) and identity.get("file_hash")):
            host = dict(identity, before=identity.get("host_before") or identity["dispatch_base"])
            del host["parent"]
        if (role in ("api", "engine") and not sites and not refs
                and matches(vars(mod)[name], host, file_hashes=index.file_hashes, compiled_files=index.compiled_files)):
            imports = _operator_imports(mod, name)
            graph = (identity.get("dependencies") or {}).get("graph", ())
            dispatch = _dispatcher(mod, name, graph=graph if not imports else ()) if imports is not None else None
            if identity.get("jit_slots") and not (attested := _jit_bindings(mod, identity, index.compiled_files)):
                issues.append({"reason": "UNVERIFIED_JIT_BINDING"})
            elif dispatch:
                info.update(dispatcher=dispatch, **_host_dispatch_state(index, dispatch, name))
            elif _helper_imports(identity, imports):
                from .reachability import _module_callers
                helpers, _ = _module_callers((module, name), index)
                names = {attr for fn in helpers for _, attr in index.call_imports.get(fn, ())}
                info.update(model_helper=module + "." + name,
                            **_host_dispatch_state(index, None, name, helpers=names))
                if any(fn in helpers or fn.__module__ == module and fn.__qualname__ in identity.get("caller_bodies", {})
                       for fn in (_function(ref) for _, ref in index.aliases)):
                    info["operator_user"] = True
            elif identity.get("jit_slots"):
                from .jit_scope import aliases
                counts, guard = attested
                names, saved = aliases(index, module, name, counts, guard)
                fields = {item[1] for item in names} | counts.keys() | {link[0] for link in guard[1]}
                info.update(jit_entry=module + "." + name, jit_specializations=counts,
                            **_host_dispatch_state(index, None, name, helpers=fields))
                if saved or (not index.driver_owner and any(counts.values())):
                    info["operator_user"] = True
            elif imports is not None and identity.get("jit_entry") and not identity.get("dependencies"):
                info.update(jit_entry=module + "." + name, **_host_dispatch_state(index, None, name))
            else:
                _, provider = _forward_provider((module, name))
                if provider:
                    info.update(forward_provider=provider, **_host_dispatch_state(index, None, name))
    if index.truncated or issues:
        info["incomplete"] = True
        info["diagnostics"] = (issues + ([{"reason": "DISCOVERY_LIMIT", "limit": index.limit}]
                                        if index.truncated else []))[:4]
    if role == "engine" and sites and not info.get("incomplete"):
        from .reachability import dependencies
        impact = dependencies(index, identity, sites, refs)
        info["dependencies"] = impact
        if (not impact.keys() & {"startup", "graph"} and
                all(t.owner is index.owners.get("engine.scheduler") and
                    matches(t.method, identity, file_hashes=index.file_hashes)
                    for t in sites.values())):
            info.update(level="L0", guard=_evidence(sites, refs))
            if resolved is not None:
                resolved.update(sites)
    return info


def _evidence(sites, references):
    # Private per-process guard. No object addresses leave the Worker.
    rows = [(key, t.in_model, t.dispatch, id(t.owner), id(_definition(t.method)), id(_definition(t.method).__code__),
             [[id(cls), id(fn), id(code)] for cls, fn, code in t.delegates], t.model_aliases, t.cached_methods)
            for key, t in sorted(sites.items())]
    return digest([os.getpid(), rows, references])


def _registered_overrides(mod, tree, name, fn):
    """Read the Ascend table and vLLM's installed dispatch, without invoking either."""
    from .reachability import _implementation

    dispatcher = sys.modules.get("vllm.triton_utils.dispatcher")
    if type(dispatcher) is not types.ModuleType:
        return
    registry = vars(dispatcher).get("_registry")
    mapping = vars(mod).get("TRITON_KERNEL_OVERRIDES")
    if type(registry) is not dict or type(mapping) is not dict:
        return
    for stmt in tree.body:
        if (not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name)
                or stmt.target.id != "TRITON_KERNEL_OVERRIDES" or not isinstance(stmt.value, ast.Dict)):
            continue
        for key, value in zip(stmt.value.keys, stmt.value.values):
            if (not isinstance(value, ast.Name) or value.id != name or not isinstance(key, ast.Constant)
                    or type(key.value) is not str or mapping.get(key.value) is not fn):
                continue
            path, _, attr = key.value.rpartition(".")
            host = sys.modules.get(path)
            pair = registry.get(key.value)
            if (type(pair) is tuple and len(pair) == 2 and pair[1] is fn and type(host) is types.ModuleType
                    and _implementation(vars(host).get(attr)) is fn):
                yield value, key.value


def _operator_imports(module, name):
    """Only accept direct imports that share the function updated by __code__."""
    fn = vars(module)[name]
    found = []
    for key, mod in tuple(sys.modules.items()):
        if (mod is module or not isinstance(key, str) or not key.startswith(_PACKAGES)
                or not isinstance(mod, types.ModuleType)):
            continue
        names = [k for k, value in tuple(vars(mod).items()) if value is fn]
        if not names:
            continue
        if names != [name] or not vars(mod).get("__file__"):
            return None
        try:
            tree = ast.parse(Path(vars(mod)["__file__"]).read_bytes())
        except (OSError, TypeError, ValueError, SyntaxError):
            return None
        if not any(isinstance(n, ast.ImportFrom) and not n.level and n.module == module.__name__
                   and any(a.name == name and not a.asname for a in n.names) for n in tree.body):
            return None
        if any(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)
               for n in ast.walk(tree)):
            return None
        # An import-time invocation or saved value cannot be refreshed by
        # switching the function body. Only permit reads inside function bodies.
        deferred = {id(n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for stmt in fn.body for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id == name}
        if key == "vllm_ascend.triton_kernel_overrides":
            for node, registered in _registered_overrides(mod, tree, name, fn):
                deferred.add(id(node))
                found.append(registered)
        if any(isinstance(n, ast.Name) and n.id == name and id(n) not in deferred for n in ast.walk(tree)):
            return None
        found.append(key)
    return tuple(sorted(found))


def _paired_schema(tree, ref, function, schema):
    """A shared output buffer must have the same name and mutation contract on both routes."""
    code = function.__code__
    if tuple(a.name for a in schema.arguments) != code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]:
        return False
    written = {a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        args = {kw.arg: kw.value for kw in stmt.value.keywords}
        if args.get("op_func") is ref:
            declared = ast.literal_eval(args["mutates_args"]) if "mutates_args" in args else []
            return type(declared) in (tuple, list) and written == set(declared)
    return False


def _paired_dispatch(module, tree, graph, symbol, direct, index):
    """QSA can invoke the same implementation through torch.ops or a direct fallback."""
    from ..managed.restart import _methods
    from .definitions import _compiled_body
    if (len(graph) != 2 or not graph[0].endswith(".forward") or graph[1] != direct.id
            or vars(module).get("torch") is not sys.modules.get("torch")):
        return False
    caller = _methods(tree).get(graph[0])
    cls = vars(module).get(graph[0].rpartition(".")[0])
    fn = vars(cls).get("forward") if isinstance(cls, type) else None
    if (not caller or type(fn) is not types.FunctionType or fn.__globals__ is not vars(module)
            or fn.__code__.co_filename != vars(module)["__file__"]
            or not {"torch", direct.id} <= set(fn.__code__.co_names)):
        return False
    _compiled_body(fn, {"qualname": graph[0]})
    if index is not None:
        # A class in the installed file alone does not establish a live graph path.
        sites, issues, _ = index.receivers({"module": module.__name__, "qualname": graph[0]})
        if issues or not sites or not all(
                t.in_model and not t.delegates and _definition(t.method) is fn for t in sites.values()):
            return False
    expected = "torch.ops." + symbol.replace("::", ".")
    for branch in caller.body:
        if not isinstance(branch, ast.If) or len(branch.body) != 1 or len(branch.orelse) != 1:
            continue
        a, b = branch.body[0], branch.orelse[0]
        if (type(a) is not type(b) or not isinstance(a, (ast.Expr, ast.Return))
                or not isinstance(a.value, ast.Call) or not isinstance(b.value, ast.Call)):
            continue
        x, y = (a.value, b.value) if a.value.func is direct else (b.value, a.value)
        if (x.func is direct and ast.unparse(y.func) == expected
                and list(map(ast.dump, [*x.args, *x.keywords])) == list(map(ast.dump, [*y.args, *y.keywords]))):
            return True
    return False


def _dispatcher(module, name, *, graph=(), index=None, declared=None):
    """Prove one stable callback and, where present, its direct model fallback."""
    utils = sys.modules.get("vllm.utils.torch_utils")
    register = vars(module).get("direct_register_custom_op")
    if declared is None and not register:
        return
    try:
        tree = ast.parse(Path(vars(module)["__file__"]).read_bytes())
        refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
        saved = dispatch_declarations(tree)
        registrations = [node for node in refs if node in saved]
        if declared is not None:
            declared.extend(saved[node] for node in registrations)
        if (len(registrations) != 1 or not register or not utils
                or vars(utils).get("direct_register_custom_op") is not register):
            return
        symbol = saved[registrations[0]]
        extra = [n for n in refs if n not in saved]
        if len(extra) > 1 or (graph and index is not None and not extra):
            return
        if extra and not _paired_dispatch(module, tree, graph, symbol, extra[0], index):
            return
        # No registration or mutation here. Keep the existing schema, fake
        # implementation and compiled call site, then require real capture hits.
        c = sys.modules["torch"]._C
        if c._dispatch_has_kernel_for_dispatch_key(symbol, "PrivateUse1"):
            schema = c._dispatch_find_schema_or_throw(symbol, "").schema()
            if extra and not _paired_schema(tree, registrations[0], vars(module)[name], schema):
                return
            if str(schema).startswith(symbol + "("):
                return str(schema)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, SyntaxError, RuntimeError):
        return


class ClassBody(Target):
    """A provisional function root. Never use this target as instance storage."""

    @property
    def method(self):
        return vars(self.owner).get(self.name)

    def accepts(self, obj, fn):
        # A call through a saved method or an alias is valid only for
        # an actual receiver with the same ordinary dispatch today.
        cls = type(obj)
        return (any(c is self.owner for c in type.__getattribute__(cls, "__mro__"))
                and _descriptor(type(cls), "__getattribute__") is type.__getattribute__
                and _descriptor(cls, "__getattribute__") is object.__getattribute__
                and _descriptor(cls, self.name) is fn and self.name not in _mapping(obj))


def _class_body(module, qualname):
    """One unbound function is a provisional graph root, not evidence of use."""
    source = sys.modules.get(module)
    if (type(source) is not types.ModuleType or not module.startswith(_PACKAGES)
            or qualname.count(".") != 1):
        return
    owner, name = qualname.split(".")
    cls = vars(source).get(owner)
    if (name.startswith("__") or not issubclass(type(cls), type)
            or _descriptor(type(cls), "__getattribute__") is not type.__getattribute__
            or cls.__module__ != module or cls.__qualname__ != owner
            or _descriptor(cls, "__getattribute__") is not object.__getattribute__):
        return
    fn = vars(cls).get(name)
    if (type(fn) is types.FunctionType and _symbol(fn) == (module, qualname)
            and fn.__globals__ is vars(source) and not hasattr(fn, "__wrapped__")):
        return ClassBody(cls, name, True)


def discover_definition(runner, identity, checkout=None, *, worker=None, compiled=False, graphs=False, index=None):
    """Return the concrete local targets and a serializable explanation for the controller."""
    from .lifecycle import check
    from .reachability import dependencies
    module, qualname = identity["module"], identity["qualname"]
    index = index or Inventory.worker(runner, module, worker)
    sites, issues, references = index.receivers(identity)
    if (not sites and not issues and not compiled and identity.get("class_body") is True
            and not identity.get("jit_entry") and identity.get("file_hash")):
        direct = _class_body(module, qualname)
        if direct:
            sites["model._definition." + module + "." + qualname] = direct
    if not sites and not issues and "." in qualname:
        # Cold imports alone are not execution evidence. Keep the existing
        # descriptor, source, ownership, graph and hit checks for these roots.
        extra = dict(_registered_receivers(module, (module, qualname)))
        if extra:
            if not receiver_budget(extra) or extra.keys() & index.owners.keys():
                raise ValueError("ambiguous or excessive registered receivers")
            index.owners.update(extra)
            sites, issues, references = index.receivers(identity)
    mod = sys.modules.get(module)
    info = {"role": "worker", "pid": os.getpid(), "loaded": bool(sites) or mod is not None,
            "compiled": bool(compiled), "graphs": bool(graphs),
            "references": references if receiver_budget(references) else []}
    if any(isinstance(t, ClassBody) for t in sites.values()):
        info["scope_basis"] = "class_body"
    if index.truncated:
        issues.append({"reason": "DISCOVERY_LIMIT", "limit": index.limit})
    if not receiver_budget(references):
        issues.append({"reason": "REFERENCE_LIMIT", "references": len(references)})
    if "." not in qualname and mod is not None:
        func = _function(vars(mod).get(qualname))
        if sites:
            # A bound probe attributes hits to every active layer. A
            # second, unbound module probe would collapse them into one.
            _, provider = _forward_provider((module, qualname))
            if not provider or not all(t.in_model for t in sites.values()):
                issues.append({"reason": "UNVERIFIED_RECEIVER"})
            else:
                info["forward_provider"] = provider
        elif _symbol(func) == (module, qualname):
            sites["runner.function." + module + "." + qualname] = Target(mod, qualname, False)
    if not sites and not issues:
        issues.append({"reason": "NO_LIVE_RECEIVER" if info["loaded"] else "MODULE_NOT_LOADED"})
    if not receiver_budget(sites):
        issues.append({"reason": "RECEIVER_BUDGET", "receivers": len(sites)})
    if not issues:
        originals = set()
        for key, target in sites.items():
            if not definition_path(key):
                issues.append({"site": key[:512], "reason": "INVALID_RECEIVER_PATH"})
                continue
            fn = _function(target.method)
            if fn not in originals and not matches(target.method, identity, checkout,
                                                   file_hashes=index.file_hashes, compiled_files=index.compiled_files):
                issues.append({"site": key, "reason": "BASELINE_NOT_VERIFIED"})
                break
            originals.add(fn)
        if len(originals) > 1:
            issues.append({"reason": "DUPLICATE_DEFINITION"})
        for label, ref in index.aliases:
            fn = _function(ref)
            if _symbol(fn) == (module, qualname) and fn not in originals:
                issues.append({"site": label, "reason": "DETACHED_REFERENCE"})
    if not issues:
        if extra := sum(len(t.model_aliases) for t in sites.values()):
            info["model_aliases"] = extra
        local = [] if identity.get("jit_entry") and "." not in qualname else None
        impact = dependencies(index, identity, sites, references, local_imports=local)
        helper = impact.pop("model_helper", None)
        caller_guards = None
        imports = ()
        if (helper and not compiled and not references and not impact.keys() & {"startup", "step"}
                and _helper_imports(identity, verified := _operator_imports(mod, qualname))):
            imports = verified
            impact.setdefault("graph", helper)
            info["model_helper"] = module + "." + qualname
            if identity.get("caller_bodies"):
                caller_guards = _caller_guards(index, identity, func, checkout)
                if not caller_guards:
                    issues.append({"reason": "UNVERIFIED_MODEL_CALLER"})
                else:
                    info["model_callers"] = {key: count for key, count, _ in caller_guards if count}
        if info.get("forward_provider"):
            impact.setdefault("graph", [min(sites), qualname])
        required = impact.pop("dispatcher_required", None)
        dispatch = None
        # Sampling launchers run after graph replay. Preserve the observed
        # step boundary, but attest the same entry as the host inventory.
        step_entry = local is not None and impact.keys() == {"step"}
        jit_guard = ()
        if identity.get("jit_slots") and not (attested := _jit_bindings(mod, identity, index.compiled_files)):
            # A planned object binding cannot fall back to the old import-based route.
            issues.append({"reason": "UNVERIFIED_JIT_BINDING"})
        elif identity.get("jit_slots") and not required and not compiled and not info.get("model_helper"):
            from .jit_scope import aliases
            counts, guard = attested
            names, _ = aliases(index, module, qualname)
            if jit_scope.references(guard) & index.jit_refs:
                issues.append({"reason": "SAVED_JIT_REFERENCE"})
            jit_guard = (guard, names)
            info.update(jit_entry=module + "." + qualname, jit_specializations=counts)
            if local:
                info["local_imports"] = len(local)
            if not impact.keys() & {"graph", "step", "startup"}:
                # A live JIT owner is enough to prepare the update, not
                # to publish it. In the absence of a proved step boundary
                # invalidate the graph group and require real device hits.
                impact["graph"] = [qualname, *sorted(counts)]
                info["scope_basis"] = "live_jit_binding"
        elif (step_entry or (local and impact.keys() == {"graph"})) and not references and not required:
            imports = _operator_imports(mod, qualname)
            if (imports is None or type(mod) is not types.ModuleType or vars(mod).get("__name__") != module
                    or func not in originals or func.__globals__ is not vars(mod)):
                issues.append({"reason": "UNVERIFIED_LOCAL_IMPORT"})
            else:
                info.update(jit_entry=module + "." + qualname, local_imports=len(local))
                if imports:
                    info["direct_imports"] = list(imports)
        elif ("." not in qualname and impact.keys() == {"graph"}
                and "direct_register_custom_op" in vars(mod)):
            declared = []
            dispatch = _dispatcher(mod, qualname, graph=impact["graph"], index=index, declared=declared)
            required = required or declared
            if dispatch and not compiled and not references and _operator_imports(mod, qualname) == ():
                info["dispatcher"] = dispatch
            else:
                dispatch = None
        elif "." not in qualname and not impact and not references:
            imports = _operator_imports(mod, qualname)
            if imports and compiled:
                imports = None
            dispatch = _dispatcher(mod, qualname) if imports is not None else None
            if dispatch:
                info["dispatcher"] = dispatch
                impact["graph"] = [dispatch.partition("(")[0], qualname]
            elif imports and not required and identity.get("jit_entry"):
                # For an imported JIT launcher require hits in every recorded
                # descriptor, or actual post-install launches in eager mode.
                info["jit_entry"] = module + "." + qualname
                impact["graph"] = [*imports, qualname]
            if imports:
                info["direct_imports"] = list(imports)
        if required and (not dispatch or required != [dispatch.partition("(")[0]]):
            issues.append({"reason": "DISPATCHER_DEPENDENCY"})
        if "startup" in impact:
            issues.append({"reason": "INITIALIZER_DEPENDENCY", "chain": impact["startup"]})
        if "." not in qualname and not (impact.keys() & {"graph", "step"} or references):
            issues.append({"reason": "NO_RUNTIME_REFERENCE"})
        graph = "graph" in impact or any(t.in_model for t in sites.values())
        if graph:
            sites = {key: replace(t, in_model=True, dispatch=dispatch or "", caller_guards=caller_guards or ())
                     for key, t in sites.items()}
        from .graph_runtime import capture_only
        if compiled and graph and not dispatch and not (graphs and capture_only(sites, runner)):
            from .aot import root_for
            if not graphs or root_for(runner, sites) is None:
                issues.append({"reason": "COMPILED_DEPENDENCY"})
            else:
                info["requires_recompile"] = True
        elif (compiled or graphs) and not graph and "step" not in impact:
            issues.append({"reason": "UNKNOWN_GRAPH_SCOPE"})
        info.update(dependencies=impact, graph_sensitive=graph)
    # A transient startup receiver may already be gone. Its result still
    # prevents us from declaring this a scheduler-only change.
    issues.extend(check(worker, identity, graphs, info, bool(sites)))
    if not issues:
        evidence = [*references, *(imports or ())]
        if jit_guard:
            evidence.append(jit_guard)
        if local:
            evidence.append(local)
        if info.get("model_helper"):
            evidence.append(helper)
        if caller_guards:
            evidence.append(caller_guards)
        info.update(level="L2" if graph and graphs else "L0", guard=_evidence(sites, evidence))
    if issues:
        info["receivers"] = sorted(sites) if receiver_budget(sites) else []
        if any(item["reason"] not in ("MODULE_NOT_LOADED", "NO_LIVE_RECEIVER") for item in issues):
            # An ambiguous Worker is not evidence of sole EngineCore ownership.
            info.update(incomplete=True, diagnostics=issues[:4])
        return {}, {"matches": [], "diagnostics": issues[:4], "process": info}
    return sites, {"matches": sorted(sites), "process": info}


def resolve_signed(grant, participant, targets, *, bundle=None, owner_lookup=None, thresholds=None, effects=None):
    """Read inert metadata from an authenticated grant, without executing the candidate."""
    engine = owner_lookup is not None
    local = local_targets(targets, engine)
    if not local:
        raise ValueError("participant has no signed targets")
    statements = ast.parse(grant.payload).body
    changes = [stmt for stmt in statements if isinstance(stmt, ast.Assign)
               and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
               and stmt.targets[0].id == "__rsi_bundle__"]
    if changes and engine and local == targets:
        raise ValueError("joint module declarations require Worker ownership")
    if effects is not None:
        records = [stmt for stmt in statements if isinstance(stmt, ast.Assign)
                   and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                   and stmt.targets[0].id == "__rsi_trial_state__"]
        if records:
            record, = records
            effects.extend(ast.literal_eval(record.value))
    active = getattr(participant, "active", None)
    if active is not None:
        from .definitions import Definitions
        if (not isinstance(active, Definitions) or active.joint and not changes
                or not active.sealed or not active.installed or not active._owned()):
            raise ValueError("cannot continue from this publication")
    recipe = {}
    if changes:
        declaration, = changes
        recipe = ast.literal_eval(declaration.value)
    if changes and not engine:
        from .joint import inspect_modules
        inspect_modules(recipe, active.joint if active else None)
        if bundle is not None:
            bundle.update(recipe)
    declaration, = [stmt for stmt in statements if isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "__rsi_bindings__"]
    bindings = ast.literal_eval(declaration.value)
    if type(bindings) is not tuple or not 1 <= len(bindings) <= len(targets):
        raise ValueError("invalid definition inventory")
    if tuple(sorted(key for _, keys, _ in bindings for key in keys)) != targets:
        raise ValueError("signed inventory does not cover complete scope")
    required = {m.site for m in active.members} if active is not None else set()
    sites, indices = {}, {}

    def resolve(identity):
        if owner_lookup is not None:
            return owner_lookup(identity)
        module = identity["module"]
        if module not in indices:
            indices[module] = Inventory.worker(participant.runner, module, participant.worker)
        return discover_definition(participant.runner, identity, worker=participant.worker,
                                   compiled=participant.compiled, graphs=participant.graphs.plan,
                                   index=indices[module])

    for identity, keys, guards in bindings:
        if not keys or local_targets(keys, engine) not in ((), keys):
            raise ValueError("a definition must have one owner role")
        own = keys[0] in local
        if own and (required.intersection(keys) or "parent" in identity):
            if not required.issuperset(keys) or not active or identity.get("parent") != active.digest:
                raise ValueError("wrong parent definition")
            required.difference_update(keys)
        found, row = resolve(identity)
        if not own:
            info = row["process"]
            if found or any(info.get(k) for k in ("receivers", "references", "module_function", "incomplete")):
                raise ValueError("unexpected dependency on a different process role")
            continue
        if (not found or tuple(sorted(found)) != keys or sites.keys() & found.keys()
                or row["process"]["guard"] not in guards):
            raise ValueError("live definition or dependencies changed since discovery")
        if thresholds is not None:
            thresholds.update(identity.get("thresholds", ()))
        sites.update(found)
    if required or tuple(sorted(sites)) != local:
        raise ValueError("incomplete definition inventory")
    if not engine:
        for symbol, helper in recipe.get("model_helpers", {}).items():
            found, row = resolve(helper["identity"])
            info = row["process"]
            if (not found or info.get("model_helper") != symbol or info.get("references")
                    or info.get("guard") not in helper["guards"]):
                raise ValueError("model helper binding or caller changed: " + symbol)
    for method in recipe.get("private_methods", {}).values():
        identity = method["identity"]
        found, row = resolve(identity)
        if engine:
            if found or any(row["process"].get(k) for k in ("receivers", "references", "incomplete")):
                raise ValueError("private Worker method also used in scheduler")
            continue
        if (not found or sorted(found) != method["receivers"] or row["process"]["references"]
                or row["process"]["guard"] not in method["guards"] or any(t.in_model for t in found.values())):
            raise ValueError("private method has unverified consumers")
    if not engine and recipe.get("private_methods"):
        from .mirrors import inspect
        inspect(recipe, sites)
    return sites


def check_owners(runner, worker, members):
    """During activation code and probes can change, but object owners must not."""
    indices = {}
    for member in members:
        obj = member.target.owner
        if isinstance(member.target, ClassBody):
            target = _class_body(obj.__module__, obj.__qualname__ + "." + member.target.name)
            if not target or target.owner is not obj:
                raise ValueError("class definition replaced or removed")
            continue
        if type(obj) is types.ModuleType:
            module = obj.__name__
            current = sys.modules.get(module)
            if member.target.caller_guards:
                if module not in indices:
                    indices[module] = Inventory.worker(runner, module, worker)
                index = indices[module]
                for key, count, guard in member.target.caller_guards:
                    callers, issues, refs = index.receivers({"module": module, "qualname": key})
                    if index.truncated or issues or len(callers) != count or _evidence(callers, refs) != guard:
                        raise ValueError("model caller changed for " + member.site)
        else:
            module = type(obj).__module__
            if module not in indices:
                indices[module] = Inventory.worker(runner, module, worker)
            path, _, method = member.site.rpartition(".")
            current = indices[module].owners.get(path)
            if current is None and path.startswith("model._registry_"):
                # Re-read the registry during activation. A cached owner here
                # would conceal removal or replacement between prepare and use.
                symbol = (module, type(obj).__qualname__ + "." + method)
                current = dict(_registered_receivers(module, symbol)).get(path)
        if current is not obj:
            raise ValueError("discovered owner replaced or removed")
        if type(obj) is not types.ModuleType:
            target = member.target
            if indices[module].shared.get(id(obj), ()) != target.model_aliases:
                raise ValueError("registered aliases changed for " + member.site)
            if _cached_methods(obj, _function(target.method)) != target.cached_methods:
                raise ValueError("cached method binding changed for " + member.site)

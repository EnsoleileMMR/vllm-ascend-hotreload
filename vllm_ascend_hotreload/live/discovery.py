"""Demand-driven discovery for *one frozen edit*. Never import the edited package.

Only management RPCs construct an inventory. Paths in receipts are labels, never
instructions for getattr. Do not traverse devices, arbitrary iterators or properties.
"""
import ast
from collections import Counter, deque
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import sys
import types

from .family import definition_path, local_targets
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


class Inventory:
    """Anchor a bounded walk at live engines, not every object in the interpreter."""

    def __init__(self, roots, module, *, shared=()):
        self.owners = {}
        self.shared = shared
        self.aliases = []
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
                label = path + "." + field
                ref = value.func if type(value) is partial else value
                func = _function(ref)
                if func is not None:
                    if func.__module__ == module:
                        self.aliases.append((label, ref))
                elif id(value) not in seen and _supported(value, module):
                    visit(label, value, depth + 1)

    @classmethod
    def worker(cls, runner, module, worker=None):
        paths = [(("model." + key) if key else "model", obj)
                 for key, obj in runner.get_model().named_modules(remove_duplicate=False)]
        counts = Counter(id(obj) for _, obj in paths)
        shared = [(path, obj) for path, obj in paths if counts[id(obj)] > 1]
        # Static forward context is a second root for opaque operators. Its
        # layer names often contain dots and are not object expressions.
        # Prefer named_modules() and visit each additional layer only once.
        fields = stored_fields(runner)
        config = stored_fields(fields.get("vllm_config")).get("compilation_config")
        contexts = {}
        for parent in (fields.get("compilation_config"), config):
            context = stored_fields(parent).get("static_forward_context")
            if type(context) is dict:
                contexts[id(context)] = context
        if contexts:
            labels = {name for name, _ in paths}
            for context in contexts.values():
                if len(context) > _MAX_ENTRIES:
                    raise ValueError("static forward context exceeds discovery budget")
                for key, layer in context.items():
                    if (type(key) is not str or id(layer) in counts or not _supported(layer, module)):
                        continue
                    label = "model._ctx_" + digest(key)[:24]
                    if label in labels:
                        raise ValueError("ambiguous static forward context layer")
                    labels.add(label)
                    counts[id(layer)] = 1
                    paths.append((label, layer))
        return cls([("runner", runner), ("worker", worker), *paths], module, shared=shared)

    def receivers(self, identity):
        """Find original descriptors, shadowed methods and saved references."""
        symbol = identity["module"], identity["qualname"]
        name = symbol[1].rsplit(".", 1)[-1]
        sites, issues, refs = {}, [], []
        matched_classes, bound_classes, scopes = {}, set(), set()
        for path, obj in self.shared:
            if _owner(obj, symbol):
                issues.append({"site": (path + "." + name)[:512], "reason": "UNVERIFIED_RECEIVER"})
        for path, obj in self.owners.items():
            cls = type(obj)
            if cls not in matched_classes:
                matched_classes[cls] = _owner(obj, symbol)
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
                sites[key] = target
                if delegates:
                    func = target.base_method()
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


def _host_dispatch_state(index, dispatch):
    """A shared NPU runtime can be initialized just by loading platform plugins."""
    npu = getattr(sys.modules.get("torch"), "npu", None)
    if not callable(getattr(npu, "is_initialized", None)):
        return {}
    name = dispatch.split("::", 1)[1].partition("(")[0]
    for cls in {type(obj) for obj in index.owners.values()}:
        for base in type.__getattribute__(cls, "__mro__"):
            for raw in vars(base).values():
                fn = _function(raw)
                if fn and name in fn.__code__.co_names:
                    return {"operator_user": True}
    if npu.is_initialized() is False:
        return {"device_uninitialized": True}
    try:
        width = npu.device_count()
        if type(width) is int and width > 0:
            allocated = [npu.memory_allocated(i) for i in range(width)]
            return {"device_uninitialized": False,
                    "no_device_tensors": all(type(v) is int and v == 0 for v in allocated)}
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return {}


def process(role, identity, roots, *, resolved=None):
    """A loaded module is evidence of import, not evidence of an active receiver."""
    module, name = identity["module"], identity["qualname"]
    mod = sys.modules.get(module)
    info = {"role": role, "pid": os.getpid(), "loaded": mod is not None, "receivers": [], "references": []}
    if mod is None:
        return info
    index = Inventory(roots, module)
    sites, issues, refs = index.receivers(identity)
    info.update(receivers=sorted(sites)[:128], references=refs[:64])
    if "." not in name and _function(vars(mod).get(name)) is not None:
        info["module_function"] = True
        # A non-executing host still imports the original registration.
        # Only the dispatch check uses this identity. Live receivers, aliases,
        # device users and the Workers retain the normal parent guards.
        registration = identity
        if identity.get("parent") and identity.get("dispatch_base") and identity.get("file_hash"):
            registration = dict(identity, before=identity["dispatch_base"])
            registration.pop("parent")
        if (role in ("api", "engine") and not sites and not refs
                and matches(vars(mod)[name], registration)):
            dispatch = _dispatcher(mod, name)
            if dispatch:
                info.update(dispatcher=dispatch, **_host_dispatch_state(index, dispatch))
    if index.truncated or issues or len(sites) > 128 or len(refs) > 64:
        info["incomplete"] = True
        info["diagnostics"] = (issues + ([{"reason": "DISCOVERY_LIMIT", "limit": index.limit}]
                                        if index.truncated else []))[:4]
    if role == "engine" and sites and not info.get("incomplete"):
        from .reachability import dependencies
        impact = dependencies(index, identity, sites, refs)
        info["dependencies"] = impact
        if (not impact.keys() & {"startup", "graph"} and
                all(t.owner is index.owners.get("engine.scheduler") and matches(t.method, identity)
                    for t in sites.values())):
            info.update(level="L0", guard=_evidence(sites, refs))
            if resolved is not None:
                resolved.update(sites)
    return info


def _evidence(sites, references):
    # Private per-process guard. No object addresses leave the Worker.
    rows = [(key, t.in_model, t.dispatch, id(t.owner), id(_definition(t.method)), id(_definition(t.method).__code__),
             [[id(cls), id(fn), id(code)] for cls, fn, code in t.delegates])
            for key, t in sorted(sites.items())]
    return digest([os.getpid(), rows, references])


def _dispatcher(module, name):
    """Prove a direct, separately dispatched implementation, not the fake or an inlined caller."""
    utils = sys.modules.get("vllm.utils.torch_utils")
    register = vars(module).get("direct_register_custom_op")
    if not register or not utils or vars(utils).get("direct_register_custom_op") is not register:
        return
    try:
        tree = ast.parse(Path(vars(module)["__file__"]).read_bytes())
        refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
        if len(refs) != 1:
            return
        symbol = dispatch_declarations(tree).get(refs[0])
        if not symbol:
            return
        fn = vars(module)[name]
        for key, mod in tuple(sys.modules.items()):
            if (mod is not module and key.startswith(_PACKAGES) and isinstance(mod, types.ModuleType)
                    and any(obj is fn for obj in tuple(vars(mod).values()))):
                return
        # No registration or mutation here. Keep the existing schema, fake
        # implementation and compiled call site, then require real capture hits.
        c = sys.modules["torch"]._C
        if c._dispatch_has_kernel_for_dispatch_key(symbol, "PrivateUse1"):
            schema = str(c._dispatch_find_schema_or_throw(symbol, "").schema())
            if schema.startswith(symbol + "("):
                return schema
    except (AttributeError, KeyError, OSError, TypeError, ValueError, SyntaxError, RuntimeError):
        return


def discover_definition(runner, identity, checkout=None, *, worker=None, compiled=False, graphs=False, index=None):
    """Return the concrete local targets and a serializable explanation for the controller."""
    from .lifecycle import check
    from .reachability import dependencies
    module, qualname = identity["module"], identity["qualname"]
    index = index or Inventory.worker(runner, module, worker)
    sites, issues, references = index.receivers(identity)
    mod = sys.modules.get(module)
    info = {"role": "worker", "pid": os.getpid(), "loaded": bool(sites) or mod is not None,
            "compiled": bool(compiled), "graphs": bool(graphs), "references": references[:64]}
    if index.truncated:
        issues.append({"reason": "DISCOVERY_LIMIT", "limit": index.limit})
    if len(references) > 64:
        issues.append({"reason": "REFERENCE_LIMIT"})
    if "." not in qualname and mod is not None:
        func = _function(vars(mod).get(qualname))
        if _symbol(func) == (module, qualname):
            sites["runner.function." + module + "." + qualname] = Target(mod, qualname, False)
    if not sites and not issues:
        issues.append({"reason": "NO_LIVE_RECEIVER" if info["loaded"] else "MODULE_NOT_LOADED"})
    if len(sites) > 128:
        issues.append({"reason": "RECEIVER_LIMIT"})
    if not issues:
        originals = set()
        for key, target in sites.items():
            if not definition_path(key):
                issues.append({"site": key[:512], "reason": "INVALID_RECEIVER_PATH"})
                continue
            fn = _function(target.method)
            if fn not in originals and not matches(target.method, identity, checkout):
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
        impact = dependencies(index, identity, sites, references)
        required = impact.pop("dispatcher_required", None)
        dispatch = None
        if "." not in qualname and not impact and not references:
            dispatch = _dispatcher(mod, qualname)
            if dispatch:
                info["dispatcher"] = dispatch
                impact["graph"] = [dispatch.partition("(")[0], qualname]
        if required and (not dispatch or required != [dispatch.partition("(")[0]]):
            issues.append({"reason": "DISPATCHER_DEPENDENCY"})
        if "startup" in impact:
            issues.append({"reason": "INITIALIZER_DEPENDENCY", "chain": impact["startup"]})
        if "." not in qualname and not (impact.keys() & {"graph", "step"} or references):
            issues.append({"reason": "NO_RUNTIME_REFERENCE"})
        graph = "graph" in impact or any(t.in_model for t in sites.values())
        if graph:
            sites = {key: replace(t, in_model=True, dispatch=dispatch or "") for key, t in sites.items()}
        if compiled and graph and not dispatch:
            issues.append({"reason": "COMPILED_DEPENDENCY"})
        elif (compiled or graphs) and not graph and "step" not in impact:
            issues.append({"reason": "UNKNOWN_GRAPH_SCOPE"})
        info.update(dependencies=impact, graph_sensitive=graph)
    # A transient startup receiver may already be gone. Its result still
    # prevents us from declaring this a scheduler-only change.
    issues.extend(check(worker, identity, graphs, info, bool(sites)))
    if not issues:
        info.update(level="L2" if graph and graphs else "L0", guard=_evidence(sites, references))
    if issues:
        info["receivers"] = sorted(sites)[:128]
        if any(item["reason"] not in ("MODULE_NOT_LOADED", "NO_LIVE_RECEIVER") for item in issues):
            # An ambiguous Worker is not evidence of sole EngineCore ownership.
            info.update(incomplete=True, diagnostics=issues[:4])
        return {}, {"matches": [], "diagnostics": issues[:4], "process": info}
    return sites, {"matches": sorted(sites), "process": info}


def resolve_signed(grant, participant, targets, *, bundle=None, owner_lookup=None, effects=None):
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
    if type(bindings) is not tuple or not 1 <= len(bindings) <= 8:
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
        sites.update(found)
    if required or tuple(sorted(sites)) != local:
        raise ValueError("incomplete definition inventory")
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
        if type(obj) is types.ModuleType:
            current = sys.modules.get(obj.__name__)
        else:
            module = type(obj).__module__
            if module not in indices:
                indices[module] = Inventory.worker(runner, module, worker)
            current = indices[module].owners.get(member.site.rpartition(".")[0])
        if current is not obj:
            raise ValueError("discovered owner replaced or removed")

"""Retain a withdrawn operator leaf privately and block CPython lazy reimports."""
import dis
import sys
from importlib.util import resolve_name
from types import CodeType, FunctionType, ModuleType

from .bindings import _MISSING, _framework, read


def _reads(code, namespace, retired, candidates):
    """Find imports that need not have executed yet, including local relative imports."""
    if ("import_module" in code.co_names or "__import__" in code.co_names) and any(
            type(c) is str and c in retired for c in code.co_consts):
        return True
    if not candidates.isdisjoint(code.co_names):
        ops = tuple(dis.get_instructions(code))
        for index, op in enumerate(ops):
            if op.opname == "IMPORT_NAME":
                level, names = ops[index - 2:index]
                module = op.argval
                if level.opname == "LOAD_CONST" and type(level.argval) is int and level.argval:
                    module = resolve_name("." * level.argval + module, namespace["__package__"])
                if module in retired or (names.opname == "LOAD_CONST" and type(names.argval) is tuple
                                          and any(module + "." + field in retired for field in names.argval)):
                    return True
            if op.opname == "LOAD_ATTR" and index and ops[index - 1].opname == "LOAD_GLOBAL":
                parent = namespace.get(ops[index - 1].argval)
                if type(parent) is ModuleType and parent.__name__ + "." + op.argval in retired:
                    return True
    return any(type(item) is CodeType and _reads(item, namespace, retired, candidates)
               for item in code.co_consts)


def _unmodified_readers(retired, changed, identities):
    names = {part for name in retired for part in (name, name.rpartition(".")[2])}
    for name, module in tuple(sys.modules.items()):
        if type(module) is not ModuleType or name in retired:
            continue
        namespace = vars(module)
        if not _framework(name):
            if any(id(v) in identities for v in tuple(namespace.values())):
                raise ValueError("retired operator referenced by an external module: " + name)
            continue
        for value in tuple(namespace.values()):
            if issubclass(type(value), type) and type.__getattribute__(value, "__module__") == name:
                members = tuple(type.__getattribute__(value, "__dict__").values())
            else:
                members = (value,)
            for fn in members:
                if type(fn) in (staticmethod, classmethod):
                    fn = fn.__func__
                if type(fn) is not FunctionType or fn.__globals__ is not namespace:
                    continue
                key = name + "." + fn.__qualname__
                if key not in changed and _reads(fn.__code__, namespace, retired, names):
                    raise ValueError("unchanged caller can still import a retired operator: " + key)


def isolate(recipe, live, slots, replacements, prior):
    """Neither delete the source file nor unload an extension. Undo restores both import slots."""
    retired = recipe["retired_modules"]
    modules = set()
    for name, imports in retired.items():
        module = live[name]
        parent, _, leaf = name.rpartition(".")
        package = sys.modules.get(parent)
        definitions = recipe["modules"][name]["definitions"]
        declared = set(imports) | definitions.keys()
        if recipe["modules"][name]["future"]:
            declared.add("annotations")
        inherited = prior is not None and name in prior.recipe.get("retired_modules", ())
        if (type(module) is not ModuleType or sys.modules.get(name, _MISSING) is not (None if inherited else module)
                or type(package) is not ModuleType or "__getattr__" in vars(package)
                or any(not k.startswith("__") and k not in declared for k in vars(module))
                or any(entry["operation"] != "delete" for entry in definitions.values())):
            raise ValueError("retired module has unverified state: " + name)
        bound = read(package, leaf)
        if bound is not _MISSING and (inherited or bound is not module):
            raise ValueError("retired module parent binding changed: " + name)
        # A missing entry would let Python load the installed file again.
        # None is the import system's explicit negative cache entry.
        slots.add(sys.modules, name, None)
        slots.add(package, leaf, _MISSING)
        replacements[id(module)] = module, _MISSING, name
        modules.add(id(module))
    return modules


def check_readers(recipe, live, roots, modules):
    """Recheck registrations made between prepare, installation and the canary."""
    retired = recipe["retired_modules"]
    identities = modules | {id(read(live[name], key)) for name in retired
                           for key in recipe["modules"][name]["definitions"]}
    if (any(id(obj) in identities for obj in roots)
            or any(id(obj) in modules and name not in retired for name, obj in tuple(sys.modules.items()))):
        raise ValueError("retired module has another live owner")
    changed = {row["symbol"] for row in recipe["changes"] if row["operation"] != "observe"}
    _unmodified_readers(retired, changed, identities)

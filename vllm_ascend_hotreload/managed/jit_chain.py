"""Resolve a linear chain of inlined Triton helpers without importing candidate code."""

import ast
from dataclasses import dataclass
import inspect
from pathlib import Path
import sys
import textwrap
from types import FunctionType, ModuleType

from .source import _tree_hash, plain_jit


@dataclass(frozen=True)
class Unit:
    name: str
    definition: ast.FunctionDef
    source: str


def _inner(value):
    """Inspect only stored fields. Distinguish wrapped/autotuned launchers."""
    for depth in range(1, 6):
        try:
            value = inspect.getattr_static(value, "fn", None)
        except (TypeError, AttributeError):
            return None
        if isinstance(value, FunctionType):
            return depth, value
        if value is None:
            return None
    return None


def _definition(owner, key, expected, checkout):
    original = vars(owner).get(key)
    inner = _inner(original)
    if not inner or inner[0] != 1:
        return None
    fn = inner[1]
    if fn.__globals__ is not vars(owner) or fn.__name__ != key or fn.__closure__:
        return None
    try:
        file = inspect.getsourcefile(fn)
        if not file or (checkout and Path(file).resolve().is_relative_to(checkout)):
            return None
        source = textwrap.dedent(inspect.getsource(fn))
        node = ast.parse(source).body[0]
        if _tree_hash(node) != expected or not plain_jit(node):
            return None
        return Unit(key, node, source)
    except (OSError, SyntaxError, IndexError, TypeError):
        return None


def _direct(caller, callee):
    """Reject conditional or indirect helper invocations as coverage evidence."""
    uses = [n for n in ast.walk(caller) if isinstance(n, ast.Name) and n.id == callee]
    if len(uses) != 1:
        return False
    for statement in caller.body:
        value = getattr(statement, "value", None)
        if isinstance(statement, (ast.Return, ast.Assign, ast.AnnAssign, ast.Expr)) and (
                isinstance(value, ast.Call) and value.func is uses[0]):
            return True
        if isinstance(statement, (ast.If, ast.Match, ast.Return, ast.For, ast.While, ast.Try, ast.With)):
            return False
    return False


def resolve(recipe, identity, checkout):
    owner = sys.modules.get(recipe.module)
    symbol = identity["qualname"]
    if not isinstance(owner, ModuleType) or recipe.module != identity["module"]:
        return None
    ns = vars(owner).copy()
    if not all(callable(getattr(ns.get(k), "__getitem__", None)) for k in recipe.kernels):
        return None
    # Loaded functions, not source-file names, are the authorities for aliases
    # and dependencies. Rebuild only a unique path to one registered entry.
    functions = {key: inner for key, val in ns.items() if (inner := _inner(val))}
    seen, units = set(), []
    key = symbol
    while True:
        if key in seen or key not in functions or len(units) >= 16:
            return None
        seen.add(key)
        baseline = identity["before"] if key == symbol else identity.get("jit_baseline", {}).get(key)
        unit = _definition(owner, key, baseline, checkout)
        if not unit or (units and not _direct(unit.definition, units[-1].name)):
            return None
        units.append(unit)
        aliases = {name for name, val in ns.items() if val is ns[key]}
        callers = [name for name, (_, fn) in functions.items() if aliases.intersection(fn.__code__.co_names)]
        if key in recipe.kernels:
            if callers:
                return None
            break
        if len(callers) != 1 or aliases != {key}:
            return None
        # An ordinary Python wrapper might launch this helper independently.
        if any(isinstance(v, FunctionType) and v.__globals__ is vars(owner) and key in v.__code__.co_names
               for v in ns.values()):
            return None
        key = callers[0]
    identities = {id(ns[k]) for k in seen}
    for name, module in sys.modules.copy().items():
        if module is owner or not name.startswith(("vllm.", "vllm_ascend.")) or not isinstance(module, ModuleType):
            continue
        external = vars(module).copy()
        if any(id(value) in identities for value in external.values()):
            return None
        aliases = {k for k, v in external.items() if v is owner}
        if aliases:
            for v in external.values():
                inner = _inner(v)
                fn = inner[1] if inner else v
                if (isinstance(fn, FunctionType) and aliases.intersection(fn.__code__.co_names)
                        and seen.intersection(fn.__code__.co_names)):
                    return None
    return owner, units

"""Build isolated, fresh JIT objects for verified launchers and inline dependencies."""

import ast
from dataclasses import replace
from hashlib import sha256
import linecache
import uuid
import weakref

from .. import triton_live
from .jit_chain import resolve as _live
from .source import _tree_hash, plain_jit


def find_kernels(identity, checkout):
    return sorted(key for key, recipe in triton_live.catalog().items() if _live(recipe, identity, checkout))


def _fresh_kernel(owner, old, source, replacements):
    new = ast.parse(source)
    if len(new.body) != 1 or not isinstance(new.body[0], ast.FunctionDef):
        raise ValueError("expected one Triton kernel")
    node = new.body[0]
    signature = ast.parse(source).body[0]
    signature.body = old.body = [ast.Pass()]
    if _tree_hash(signature) != _tree_hash(old) or not plain_jit(node):
        raise ValueError("kernel signature or decorators changed")
    namespace = dict(vars(owner))
    namespace.update(replacements)
    # Isolated source text is needed for Triton's lazy inspect.getsource().
    # A new JITFunction has a separate specialization cache. Keep the original
    # JIT object alive for restoration. Never purge process-global caches.
    filename = "<ascend-hr-triton-" + uuid.uuid4().hex + ".py>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    try:
        exec(compile(new, filename, "exec", dont_inherit=True), namespace)
        kernel = namespace[node.name]
        original = vars(owner)[node.name]
        if kernel is original or tuple(kernel.arg_names) != tuple(original.arg_names):
            raise ValueError("new JIT launch is not ABI-compatible")
        weakref.finalize(kernel, linecache.cache.pop, filename, None)
        return kernel
    except BaseException:
        linecache.cache.pop(filename, None)
        raise


def _invoke(kernel):
    def launch(grid, *args, **kwargs):
        return kernel[grid](*args, **kwargs)
    launch.jit = kernel
    launch.direct = True
    return launch


def build_edit(site, identity, source):
    recipe = triton_live.catalog().get(site)
    found = recipe and _live(recipe, identity, None)
    if not found:
        raise ValueError("kernel owner changed or an undeclared caller exists")
    owner, chain = found
    targets, probe, capture, _ = recipe.contract()
    if tuple(t.symbol for t in targets) != recipe.kernels or any(t.owner is not owner for t in targets):
        raise ValueError("kernel family differs from approved launch contract")
    rebuilt = {}
    symbols = {unit.name for unit in chain}
    if any(isinstance(node, ast.Name) and node.id in symbols for node in ast.walk(ast.parse(source))):
        raise ValueError("recursive or cyclic inline dependency")
    for index, unit in enumerate(chain):
        body = source if index == 0 else unit.source
        rebuilt[unit.name] = _fresh_kernel(owner, unit.definition, body, rebuilt)
    symbol = chain[-1].name
    kernel = rebuilt[symbol]
    from ..live.triton_programs import attach
    attach(kernel, launcher=symbol)
    # Keep sibling kernels native. Their dispatches must not count as proof
    # that this edited branch ran in a real canary or graph.
    launches = [replace(t, invoke=_invoke(kernel if t.symbol == symbol else t.resolve())) for t in targets]
    candidate = triton_live.KernelPatch(site, "workspace", launches, sha256(source.encode()).hexdigest(), capture)
    candidate.edited_symbol = symbol
    candidate.rebuilt_chain = tuple(rebuilt)
    candidate.validate(probe)
    return candidate

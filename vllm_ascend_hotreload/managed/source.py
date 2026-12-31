"""Freeze trusted Python method edits without importing the working tree.

The source checkout is explicitly enrolled by the service owner. It is not a
sandbox. Never enroll an untrusted repository. The running code must come from
a separate installation, so that lazy imports cannot consume pending edits.
"""

import ast
import copy
from dataclasses import dataclass, replace
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import types

from .planner import Rejected

_MAX_SOURCE = 4 * 1024 * 1024
_MAX_METHOD = 100 * 1024


def _hash(b):
    return hashlib.sha256(b).hexdigest()


def _tree_hash(node):
    return _hash(ast.dump(node, include_attributes=False).encode())


def _collect_functions(body, functions, owner=""):
    for node in body:
        if isinstance(node, ast.ClassDef):
            _collect_functions(node.body, functions, owner + node.name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = owner + node.name
            functions[key] = None if key in functions else copy.deepcopy(node)
            # Preserve the entire signature, decorators, annotations, imports,
            # class members and module-level code in the structural check.
            if functions[key] is not None:
                node.body = [ast.Pass()]


def _read_functions(text):
    try:
        tree = ast.parse(text, filename="<working-tree>")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Rejected("INVALID_SOURCE", f"cannot parse candidate at line {getattr(exc, 'lineno', '?')}") from exc
    functions = {}
    _collect_functions(tree.body, functions)
    return functions, _tree_hash(tree)


def dispatch_declarations(tree):
    """Return the saved implementation references, never fake or schema implementations."""
    if not any(isinstance(s, ast.ImportFrom) and not s.level and s.module == "vllm.utils.torch_utils"
               and any(k.name == "direct_register_custom_op" and not k.asname for k in s.names)
               for s in tree.body):
        return {}
    result = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id != "direct_register_custom_op" or call.args:
            continue
        kw = {item.arg: item.value for item in call.keywords}
        op = getattr(kw.get("op_name"), "value", None)
        if (None not in kw and "target_lib" not in kw and isinstance(kw.get("fake_impl"), ast.Name)
                and isinstance(kw.get("op_func"), ast.Name) and type(op) is str and op.isidentifier()
                and ("dispatch_key" not in kw or getattr(kw["dispatch_key"], "value", None) == "PrivateUse1")):
            result[kw["op_func"]] = "vllm::" + op
    return result


def plain_jit(node):
    """Allow the exact decorator forms on the registered Ascend launchers."""
    if not isinstance(node, ast.FunctionDef) or len(node.decorator_list) != 1:
        return False
    return _jit_decorator(node, node.decorator_list[0])


def _jit_decorator(node, decorator):
    if ast.unparse(decorator) == "triton.jit":
        return True
    if (not isinstance(decorator, ast.Call) or ast.unparse(decorator.func) != "triton.jit"
            or decorator.args):
        return False
    args = {arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    options = {"do_not_specialize", "do_not_specialize_on_alignment"}
    return (len({kw.arg for kw in decorator.keywords}) == len(decorator.keywords)
            and all(kw.arg in options and isinstance(kw.value, (ast.Tuple, ast.List))
                    and all(isinstance(item, ast.Constant) and type(item.value) is str and item.value in args
                            for item in kw.value.elts) for kw in decorator.keywords))


def joint_jit(node, env=None):
    """Reconstruct the complete tuning chain, with a fresh specialization cache."""
    from .jit_config import wrappers_supported
    if not isinstance(node, ast.FunctionDef) or not node.decorator_list:
        return False
    *wrappers, jit = node.decorator_list
    return _jit_decorator(node, jit) and wrappers_supported(wrappers, env)


def conditional_jit(node):
    """An unchanged feature gate is never re-executed. Live ownership proves the branch."""
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Name) and not node.orelse
            and all(joint_jit(fn) for fn in node.body))


def _uses_class(node):
    return any(isinstance(part, ast.Name) and part.id in ("super", "__class__") for part in ast.walk(node))


_RUNNER = "vllm_ascend.worker.v2.model_runner"
_HOOKS = "vllm_ascend.observability.runtime_guard.hooks"
_GUARDED = (_RUNNER, "NPUModelRunner.sample_tokens")
_STEP = (_RUNNER, "NPUModelRunner.execute_model")


def _local_callbacks(node):
    """Short-lived nested helpers are recreated on every invocation.

    Match direct local calls and key functions for the built-in reductions
    used by vLLM. A callback returned or saved in an object may outlive the
    transaction and still requires a separate ownership check.
    """
    items = list(ast.walk(node))
    calls = {part.func for part in items if isinstance(part, ast.Call)}
    grids = {f.slice for f in calls if isinstance(f, ast.Subscript)}
    local = {kw.value for part in items if isinstance(part, ast.Call) and isinstance(part.func, ast.Name)
             and part.func.id in ("max", "min", "sorted") for kw in part.keywords
             if kw.arg == "key" and isinstance(kw.value, ast.Lambda)}
    local.update(value for value in grids if isinstance(value, ast.Lambda))
    for part in items:
        if isinstance(part, ast.FunctionDef) and part is not node and not part.decorator_list:
            name, fn, allowed = part.name, part, calls | grids
        elif (isinstance(part, ast.Assign) and len(part.targets) == 1
              and isinstance(part.targets[0], ast.Name) and isinstance(part.value, ast.Lambda)):
            name, fn, allowed = part.targets[0].id, part.value, grids
        else:
            continue
        refs = [x for x in items if isinstance(x, ast.Name) and x.id == name and isinstance(x.ctx, ast.Load)]
        if refs and all(x in allowed for x in refs):
            local.add(fn)
    return local


_LOCAL_IMPORT_ROOTS = {"vllm", "vllm_ascend", "torch", "triton"}


def _validate_method(node, module, qualname, *, runtime_entry=False):
    if not isinstance(node, ast.FunctionDef):
        raise Rejected("UNSUPPORTED_METHOD", "expected a synchronous method")
    decorators = [ast.unparse(d) for d in node.decorator_list]
    standalone = "." not in qualname
    static = not standalone and decorators == ["staticmethod"]
    class_bound = not standalone and decorators == ["classmethod"]
    guarded = ((decorators in (["torch.inference_mode()"], ["torch.no_grad()"], ["input_guard"])
                and (module, qualname) not in (_STEP, _GUARDED))
               or (decorators == ["runtime_guard_sample_tokens"] and (module, qualname) == _GUARDED)
               or (decorators == ["torch.inference_mode()", "runtime_guard_step"]
                   and (module, qualname) == _STEP))
    if (decorators and not (static or class_bound or guarded)) or ((static or standalone) and _uses_class(node)):
        raise Rejected("UNSUPPORTED_METHOD", "unsupported synchronous method decorator")
    positional = node.args.posonlyargs + node.args.args
    receiver = "cls" if class_bound else "self"
    # Python looks up obj(...) on the type. The complete revision path swaps
    # the existing function's code, leaving the class slot and aliases intact.
    call = node.name == "__call__" and not standalone and not decorators
    if ((not (static or standalone) and (not positional or positional[0].arg != receiver))
            or node.name.startswith("__") and not call):
        raise Rejected("REQUIRES_RESTART", "initialization, special methods and non-instance targets need an adapter")
    forbidden = (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.FunctionDef,
                 ast.Yield, ast.YieldFrom, ast.Lambda, ast.Await, ast.Import, ast.ImportFrom)
    callbacks = None
    for part in ast.walk(node):
        if part is node:
            continue
        if isinstance(part, (ast.FunctionDef, ast.Lambda)):
            if callbacks is None:
                callbacks = _local_callbacks(node)
            if part in callbacks:
                continue
        if isinstance(part, ast.ImportFrom) and not part.level and part.module and (
                part.module.split(".")[0] in _LOCAL_IMPORT_ROOTS
                and all(alias.name != "*" for alias in part.names)):
            continue
        if isinstance(part, ast.Import) and all(
                alias.name.split(".")[0] in _LOCAL_IMPORT_ROOTS
                or (runtime_entry and alias.name == "torch_npu") for alias in part.names):
            continue
        if isinstance(part, forbidden):
            raise Rejected("UNSUPPORTED_METHOD", "nested code, imports, generators or static class access need review")
    return static or standalone, guarded


@dataclass(frozen=True)
class Edit:
    path: str
    module: str
    qualname: str
    before: str
    after: str
    source: str
    kind: str = "python"
    jit_baseline: tuple = ()
    excluded_files: int | None = None

    def identity(self):
        value = {"module": self.module, "qualname": self.qualname, "before": self.before, "kind": self.kind}
        if self.jit_baseline:
            value["jit_baseline"] = dict(self.jit_baseline)
        return value

    def summary(self):
        data = {**self.identity(), "path": self.path, "after": self.after}
        if self.excluded_files is not None:
            data.update(scope="selected_file", excluded_files=self.excluded_files)
        return data

    def payload(self, site=None):
        if self.kind == "triton":
            return (
                "from vllm_ascend_hotreload.managed.triton_edit import build_edit\n"
                "def build():\n"
                f"    return build_edit({site!r}, {self.identity()!r}, {self.source!r})\n"
            ).encode()
        # Only this generated module is signed. The Worker compiles the method
        # body once at prepare, with the already-loaded method's globals.
        return (
            "from vllm_ascend_hotreload.managed.source import method_factory\n"
            f"__rsi_method__ = method_factory({self.identity()!r}, {self.source!r})\n"
            "def replace(original, *args, **kwargs):\n"
            "    raise RuntimeError('method must be prepared against a live receiver')\n"
        ).encode()


def analyze(path, before, after):
    edits = analyze_all(path, before, after)
    if len(edits) > 1:
        raise Rejected("MULTIPLE_EDITS", "use --file to plan all changed methods in a file")
    return edits[0] if edits else None


def analyze_all(path, before, after, *, complete=False, restore=frozenset()):
    """Validate the whole file before choosing any eligible method bodies."""
    suffix = Path(path).suffix
    if suffix in (".so", ".cpp", ".h", ".cc", ".cu", ".asc", ".hpp", ".c"):
        raise Rejected("NATIVE_PACKAGE_REQUIRED", "L3 requires an approved ABI-compatible package")
    if suffix != ".py" or not all(part.isidentifier() for part in path[:-3].split("/")):
        raise Rejected("UNMAPPED_SOURCE", "a Python package-relative path is required")
    old, previous = _read_functions(before)
    new, current = _read_functions(after)
    if previous != current or set(old) != set(new):
        raise Rejected("STRUCTURAL_CHANGE", "imports, class layout, signatures or module initialization changed")
    if any(old[k] is None for k in old):
        # A file with overloads can contain repeated names. Never ignore an edit
        # just because it was hidden by a later definition.
        if _tree_hash(ast.parse(before)) != _tree_hash(ast.parse(after)):
            raise Rejected("AMBIGUOUS_SOURCE", "multiple definitions of the same symbol")
        return []
    changed = [k for k in old if (path, k) in restore or _tree_hash(old[k]) != _tree_hash(new[k])]
    # Only the selected-site batch has an eight-entry wire format.
    # A complete revision signs its entire receiver set in one package.
    if not complete and len(changed) > 8:
        raise Rejected("MULTIPLE_EDITS", "select at most eight changed definitions per revision")
    module = path[:-3].replace("/", ".").removeprefix("src.").removesuffix(".__init__")
    edits = [_definition_edit(path, module, old, new, key, complete=complete) for key in changed]
    if sum(e.kind == "triton" for e in edits) > 1:
        # Two JIT edits can invalidate the same caller. Their dependency graphs
        # must be coalesced before either one can safely own the launch cache.
        raise Rejected("TRITON_RECIPE_REQUIRED", "only one edited JIT definition per module is supported")
    return edits


def _definition_edit(path, module, old, new, key, *, complete=False):
    node = new[key]
    decorators = [ast.unparse(d) for d in node.decorator_list]
    kind = "python"
    if any("triton" in d for d in decorators):
        if "." in key or not plain_jit(node):
            raise Rejected("TRITON_RECIPE_REQUIRED", "autotuned or nested kernels require a separate adapter")
        kind = "triton"
    else:
        if not complete and node.name == "__call__":
            raise Rejected("REQUIRES_RESTART", "callable instances need a complete receiver inventory")
        if "." not in key and not complete:
            raise Rejected("UNMAPPED_SOURCE", "use --restart-equivalent to discover module functions")
        _validate_method(node, module, key, runtime_entry=True)
        if not complete:
            from .restart import _state_writes
            if _state_writes(old[key]) != _state_writes(node):
                raise Rejected("PERSISTENT_WRITE", "cannot reverse persistent writes in " + key)
        if _uses_class(node) != _uses_class(old[key]):
            raise Rejected("UNSUPPORTED_METHOD", "cannot add or remove the class closure of a live method")
    source = ast.unparse(node)
    if len(source.encode()) > _MAX_METHOD or _tree_hash(ast.parse(source).body[0]) != _tree_hash(node):
        raise Rejected("UNSUPPORTED_METHOD", "method too large or failed AST round trip")
    baseline = ()
    if kind == "triton":
        baseline = tuple((k, _tree_hash(v)) for k, v in old.items() if "." not in k and plain_jit(v))
        if len(json.dumps(dict(baseline))) > 12000:
            raise Rejected("TRITON_RECIPE_REQUIRED", "JIT inventory exceeds the local transport limit")
    return Edit(path, module, key, _tree_hash(old[key]), _tree_hash(node), source, kind, baseline)


def _context_code(decorator, live):
    """Some PyTorch builds relabel context frames with CodeType.replace()."""
    for template in decorator.__code__.co_consts:
        if template is live:
            return True
        if (type(template) is not types.CodeType or template.co_freevars != live.co_freevars
                or template.co_filename != live.co_filename or template.co_firstlineno != live.co_firstlineno):
            continue
        # Only the two display names may change. The bytecode, defaults
        # captured by the closure, and context owner are still verified.
        labels = {"co_name": live.co_name}
        if hasattr(live, "co_qualname"):
            labels["co_qualname"] = live.co_qualname
        if template.replace(**labels) == live:
            return True
    return False


def _inference_body(wrapper, runner, mode_name="inference_mode"):
    """Recognize the declared PyTorch mode and verify the captured owner."""
    torch = sys.modules.get("torch")
    context = sys.modules.get("torch.utils._contextlib")
    decorator = getattr(context, "context_decorator", None)
    mode = getattr(torch, mode_name, None)
    if (not isinstance(mode, type) or getattr(runner, "torch", None) is not torch
            or not inspect.isfunction(decorator) or wrapper.__globals__ is not vars(context)
            or not _context_code(decorator, wrapper.__code__)
            or wrapper.__code__.co_freevars != ("ctx_factory", "func")):
        raise ValueError("unrecognized inference context")
    factory, inner = (cell.cell_contents for cell in wrapper.__closure__)
    if (not inspect.ismethod(factory) or type(factory.__self__) is not mode
            or factory.__func__ is not mode.clone
            or mode_name == "inference_mode" and getattr(factory.__self__, "mode", None) is not True
            or not inspect.isfunction(inner) or wrapper.__wrapped__ is not inner):
        raise ValueError("inference context owner changed")
    return inner


def _guard_body(wrapper):
    """Check the installed guard and each closure link without running decorators."""
    hooks = sys.modules.get(_HOOKS)
    runner = sys.modules.get(_RUNNER)
    identity = wrapper.__module__, wrapper.__qualname__
    if identity == _STEP:
        wrapper = _inference_body(wrapper, runner)
        name, captured = "runtime_guard_step", "execute_model_fn"
    elif identity == _GUARDED:
        name, captured = "runtime_guard_sample_tokens", "sample_tokens_fn"
    else:
        owner = sys.modules.get(identity[0])
        body = wrapper.__wrapped__
        if (owner is None or not inspect.isfunction(body) or body.__globals__ is not vars(owner)
                or (body.__module__, body.__qualname__) != identity):
            raise ValueError("inference wrapper owner changed")
        decorators = [ast.unparse(d) for d in _installed_node(body).decorator_list]
        if decorators in (["torch.inference_mode()"], ["torch.no_grad()"]):
            mode = "no_grad" if decorators == ["torch.no_grad()"] else "inference_mode"
            return _inference_body(wrapper, owner, mode)
        if decorators != ["input_guard"]:
            raise ValueError("unrecognized launcher wrapper")
        guard = vars(owner).get("input_guard")
        hooks = sys.modules.get(guard.__module__) if inspect.isfunction(guard) else None
        if hooks is None or not guard.__module__.startswith(("vllm.", "vllm_ascend.")):
            raise ValueError("unrecognized input guard owner")
        runner, name, captured = owner, "input_guard", "fn"
    guard = getattr(hooks, name, None)
    body = getattr(wrapper, "__wrapped__", None)
    if ((wrapper.__module__, wrapper.__qualname__) != identity
            or not inspect.isfunction(guard) or not inspect.isfunction(body)
            or (body.__module__, body.__qualname__) != identity
            or runner is None or body.__globals__ is not vars(runner)
            or body.__globals__.get(name) is not guard
            or guard.__globals__ is not vars(hooks) or wrapper.__globals__ is not vars(hooks)
            or not any(code is wrapper.__code__ for code in guard.__code__.co_consts)
            or wrapper.__code__.co_freevars != (captured,)
            or wrapper.__closure__[0].cell_contents is not body):
        raise ValueError("unrecognized runtime guard")
    return body


def _copy_guards(outer, original, updated):
    """Build the verified chain with private cells. Other callers retain the old chain."""
    wrappers = []
    while outer is not original:
        if len(wrappers) >= 2:
            raise ValueError("unexpected extra guard")
        wrappers.append(outer)
        outer = outer.__wrapped__
    for wrapper in reversed(wrappers):
        cells = tuple(types.CellType(updated if cell.cell_contents is wrapper.__wrapped__
                                     else cell.cell_contents) for cell in wrapper.__closure__)
        protected = types.FunctionType(wrapper.__code__, wrapper.__globals__, wrapper.__name__,
                                       wrapper.__defaults__, cells)
        protected.__kwdefaults__ = wrapper.__kwdefaults__
        updated = functools.update_wrapper(protected, updated)
    return updated


def _definition(original):
    func = original.__func__ if inspect.ismethod(original) else original
    if not inspect.isfunction(func):
        raise ValueError("expected a Python method")
    if hasattr(func, "__wrapped__"):
        func = _guard_body(func)
    if (func.__code__.co_freevars not in ((), ("__class__",)) or hasattr(func, "__wrapped__")
            or inspect.isgeneratorfunction(func)
            or inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func)):
        raise ValueError("wrapped, asynchronous or closure-backed target")
    return func


def _installed_node(func):
    # Dedenting the text can change the value of a multi-line literal,
    # including the docstring of Ascend's V2 NPUModelRunner.sample.
    source = inspect.getsource(func)
    if source.startswith((" ", "\t")):
        body = ast.parse("if True:\n" + source).body[0].body
    else:
        body = ast.parse(source).body
    node, = body
    return node


def matches(original, identity, checkout=None, *, file_hashes=None, compiled_files=None):
    if (getattr(original, "__module__", None) != identity["module"]
            or getattr(original, "__qualname__", None) != identity["qualname"]):
        return False
    try:
        func = _definition(original)
        filename = inspect.getsourcefile(func)
        if not filename or (checkout and Path(filename).resolve().is_relative_to(checkout)):
            return False
        if identity.get("parent"):
            # The predecessor's immutable text is pinned in linecache only while
            # its code is retained. The participant checks ownership as well.
            if not filename.startswith("<ascend-hr-"):
                return False
        elif "file_hash" in identity:
            # A single discovery or prepare pass can inspect many definitions
            # from one installed file. Never retain this memo between passes.
            actual = file_hashes.get(filename) if file_hashes is not None else None
            if actual is None:
                data = Path(filename).read_bytes()
                actual = _hash(data)
                if actual == identity["file_hash"] and compiled_files is not None and identity.get("jit_slots"):
                    # Attest each loaded launcher against the very bytes we
                    # hashed once, even in a multi-entry inventory response.
                    compiled_files[filename] = compile(data, filename, "exec", dont_inherit=True)
                if file_hashes is not None:
                    file_hashes[filename] = actual
            if actual != identity["file_hash"]:
                return False
        node = _installed_node(func)
        static, guarded = _validate_method(node, identity["module"], identity["qualname"], runtime_entry=True)
        wrapped = func is not getattr(original, "__func__", original)
        class_bound = any(isinstance(d, ast.Name) and d.id == "classmethod" for d in node.decorator_list)
        # A startup patch can put an ordinary module function in the
        # live forward descriptor. Preserve the module's lexical scope
        # while requiring the exact binding and original receiver.
        provider = (static and "." not in identity["qualname"] and inspect.ismethod(original)
                    and not wrapped and func.__globals__.get(identity["qualname"]) is func
                    and inspect.getattr_static(type(original.__self__), "forward", None) is func)
        # An ordinary descriptor can be checked without manufacturing an instance.
        cls_name, _, name = identity["qualname"].partition(".")
        cls = func.__globals__.get(cls_name)
        descriptor = (identity.get("class_body") is True and not static and not class_bound
                      and not wrapped and inspect.isfunction(original) and issubclass(type(cls), type)
                      and vars(cls).get(name) is func)
        if (static != ((inspect.isfunction(original) and not descriptor) or provider) or guarded != wrapped or
                class_bound != isinstance(getattr(original, "__self__", None), type)):
            return False
        return _tree_hash(node) == identity["before"]
    except (ValueError, OSError, TypeError, SyntaxError, Rejected, IndexError):
        return False


def _compile_body(node, identity, filename):
    # Compile in the original class's lexical scope. This preserves Python's
    # name mangling and zero-argument super(). Never execute a new class body.
    parts = identity["qualname"].split(".")
    if parts[-1] != node.name or not all(p.isidentifier() for p in parts):
        raise ValueError("unknown definition scope")
    wrapper = ast.Module(body=[node], type_ignores=[])
    if len(parts) > 1:
        wrapper = ast.parse("class " + parts[-2] + ": pass")
        wrapper.body[0].body = [node]
    scope = compile(wrapper, filename, "exec", dont_inherit=True)
    if len(parts) > 1:
        scope, = (k for k in scope.co_consts if isinstance(k, types.CodeType) and k.co_name == parts[-2])
    code, = (k for k in scope.co_consts if isinstance(k, types.CodeType) and k.co_name == node.name)
    return code


def method_factory(identity, source):
    """Compile without executing updated defaults, annotations or any module code."""
    tree = ast.parse(source)
    if len(tree.body) != 1:
        raise ValueError("expected exactly one method")
    node = tree.body[0]
    _, guarded = _validate_method(node, identity["module"], identity["qualname"], runtime_entry=True)
    # A local torch_npu import in an existing launch method must not
    # initialize a new backend as a side effect of the first canary.
    needs_backend = any(isinstance(part, ast.Import) and any(a.name == "torch_npu" for a in part.names)
                        for part in ast.walk(node))
    code = _compile_body(node, identity, "<ascend-hr-" + _hash(source.encode()) + ">")
    signature = copy.copy(node)
    signature.body = [ast.Pass()]
    signature_hash = _tree_hash(signature)

    def prepare(original, *, file_hashes=None):
        if needs_backend and not isinstance(sys.modules.get("torch_npu"), types.ModuleType):
            raise ValueError("torch_npu is not loaded on this receiver")
        if not matches(original, identity, file_hashes=file_hashes):
            raise ValueError("method owner or starting code changed")
        outer = getattr(original, "__func__", original)
        f = _definition(original)
        old = _installed_node(f)
        old.body = [ast.Pass()]
        if _tree_hash(old) != signature_hash or code.co_freevars != f.__code__.co_freevars:
            raise ValueError("method signature changed")
        updated = types.FunctionType(code, f.__globals__, f.__name__, f.__defaults__, f.__closure__)
        updated.__kwdefaults__ = f.__kwdefaults__
        updated.__qualname__ = f.__qualname__
        if guarded:
            updated = _copy_guards(outer, f, updated)
        receiver = getattr(original, "__self__", None)
        bound = types.MethodType(updated, receiver) if receiver is not None else updated

        def replace(previous, *args, **kwargs):
            if (getattr(previous, "__self__", None) is not receiver
                    or getattr(previous, "__func__", previous) is not outer):
                raise RuntimeError("receiver changed after prepare")
            return bound(*args, **kwargs)

        return replace
    prepare.identity = identity
    prepare.code = code
    prepare.source = source
    return prepare


def find_targets(sites, identity, checkout, *, file_hashes=None):
    """Only registered, non-shared runtime sites participate. Do not import missing code."""
    if identity.get("kind", "python") != "python":
        return []
    # Repeated decoder blocks typically share the same underlying function.
    # Cache the file and AST comparison only for this inventory, never across revisions.
    result, checked = [], {}
    for key, target in sites.items():
        method = target.method
        if "file_hash" in identity and inspect.ismethod(method) and inspect.isfunction(method.__func__):
            if method.__func__ not in checked:
                checked[method.__func__] = matches(method, identity, checkout, file_hashes=file_hashes)
            matched = checked[method.__func__]
        else:
            matched = matches(method, identity, checkout, file_hashes=file_hashes)
        if matched:
            result.append(key)
    return sorted(result)


def lookup_targets(sites, identity, checkout):
    """Explain an unreachable base-class method without retargeting the edit."""
    matches = find_targets(sites, identity, checkout)
    result = {"matches": matches}
    if matches or identity.get("kind", "python") != "python":
        return result
    owner, _, name = identity["qualname"].rpartition(".")
    hints = []
    for site in sorted(sites):
        target = sites[site]
        if target.name != name or not any(
                cls.__module__ == identity["module"] and cls.__qualname__ == owner
                for cls in type(target.owner).__mro__):
            continue
        info = target.describe()
        active = (info.get("module"), info.get("qualname"))
        requested = (identity["module"], identity["qualname"])
        reason = "OVERRIDDEN_METHOD" if all(active) and active != requested else "BASELINE_NOT_VERIFIED"
        hints.append({"site": site, "reason": reason, **info})
        if len(hints) == 4:
            break
    if hints:
        result["diagnostics"] = hints
    return result


def worker_targets(rows):
    """Report alternate definitions only when the same ones were seen on every Worker."""
    inventory = {}
    if any("process" in row for row in rows):
        if not all("process" in row for row in rows):
            return {"code": "OWNER_MISMATCH"}
        inventory["processes"] = [{**row["process"], "rank": row["rank"]} for row in rows]
    if not rows or any(row["matches"] != rows[0]["matches"] for row in rows):
        return {"code": "OWNER_MISMATCH", **inventory}
    result = {"code": "OK", "matches": rows[0]["matches"], **inventory}
    for field, expected in (("jit_aliases", dict), ("jit_tables", list)):
        if any(field in row for row in rows):
            value = rows[0].get(field)
            if type(value) is not expected or any(row.get(field) != value for row in rows):
                return {"code": "OWNER_MISMATCH", **inventory}
            result[field] = value
    hints = rows[0].get("diagnostics")
    if hints and all(row.get("diagnostics") == hints for row in rows):
        result["diagnostics"] = hints
    elif inventory and not result["matches"]:
        result["diagnostics"] = [{"rank": row["rank"], **issue} for row in rows
                                 for issue in row.get("diagnostics", ())][:8]
    return result


def joined_targets(api, workers):
    processes = api.get("processes", []) + workers.get("processes", [])
    if workers["code"] != "OK":
        return {**workers, **({"processes": processes} if processes else {})}
    result = {"code": "OK", "matches": api["matches"] + workers["matches"]}
    for field in ("jit_aliases", "jit_tables"):
        if field in workers:
            result[field] = workers[field]
    if processes:
        result["processes"] = processes
    hints = api.get("diagnostics", []) + workers.get("diagnostics", [])
    if hints and not result["matches"]:
        result["diagnostics"] = hints[:4]
    return result


def frontend_targets(client, body):
    from ..live import host
    identity = body["identity"]
    if "file_hash" not in identity:
        return lookup_targets(host.discover(client), identity, body["checkout"])
    from ..live.discovery import process
    roots = [("api", client)] + [("api." + name, attr) for name in ("input_processor", "output_processor")
                                 if (attr := getattr(client, name, None)) is not None]
    return {"matches": [], "processes": [process("api", identity, roots)]}


async def engine_targets(controller, body):
    from ..live.transaction import ranks, sched
    result = worker_targets(await ranks(controller, "source_targets", body))
    if "file_hash" in body["identity"]:
        cores = await sched(controller, "source_inventory", identity=body["identity"])
        result["processes"] = cores["processes"] + result.get("processes", [])
    return result


class Workspace:
    """Parent-only local development authority. The child receives only a public key."""

    def __init__(self, checkout, session, env):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from ..live import approved
        self.root = Path(checkout).resolve(strict=True)
        if self.root != Path(self._git("rev-parse", "--show-toplevel").decode().strip()).resolve():
            raise ValueError("workspace must be a Git repository root")
        self.base = self._git("rev-parse", "--verify", "HEAD").decode().strip()
        if any(env.get(k) for k in ("RSI_LIVE_PROFILE", "RSI_LIVE_PUBKEY_HEX", "RSI_LIVE_STORE")):
            raise ValueError("cannot combine local development trust with a separate approval configuration")
        self.store = approved._private(session / "approved", create=True)
        self.native_root = None
        self.profile = "dev-" + session.name
        self._signer = Ed25519PrivateKey.generate()
        env["RSI_LIVE_STORE"] = str(self.store)
        env["RSI_LIVE_PROFILE"] = self.profile
        env["RSI_LIVE_PUBKEY_HEX"] = self._signer.public_key().public_bytes_raw().hex()

    def _git(self, *args, stdin=None):
        cmd = ["git", "--no-optional-locks", "-C", str(self.root), "-c", "core.fsmonitor=false", *args]
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        try:
            return subprocess.run(cmd, check=True, timeout=15, env=env, input=stdin,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise Rejected("GIT_ERROR", "cannot read enrolled Git baseline") from exc

    def scan(self, requested, selected=None):
        return self._scan_one(*self._inventory(requested), selected)

    def scan_many(self, requested, files):
        if (type(files) is not list or not 1 <= len(files) <= 8
                or any(type(x) is not str for x in files) or len(set(files)) != len(files)):
            raise Rejected("INVALID_FILE", "select one to eight distinct tracked Python files")
        changed, unknown = self._inventory(requested)
        edits = []
        for filename in files:
            snapshot = self._snapshot(changed, unknown, filename)
            batch = analyze_all(*snapshot)
            if not batch and len(files) > 1:
                raise Rejected("NO_SOURCE_CHANGE", f"no executable change in selected file {filename}")
            edits.extend(batch)
            if len(edits) > 8:
                raise Rejected("MULTIPLE_EDITS", "select at most eight changed definitions per revision")
        # All source bytes are frozen before any target resolution or signing.
        excluded = len(changed) + len(unknown) - len(files)
        if len(edits) == 1:
            edits[0] = replace(edits[0], excluded_files=excluded)
        return edits, excluded

    def _inventory(self, requested):
        if not isinstance(requested, str) or Path(requested).resolve() != self.root:
            raise Rejected("WORKSPACE_MISMATCH", "not the enrolled worktree")
        if self._git("rev-parse", "--verify", "HEAD").decode().strip() != self.base:
            raise Rejected("STALE_WORKSPACE", "Git HEAD changed after launch")
        changed = self._git("diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                            "--name-only", "-z", self.base, "--")
        unknown = self._git("ls-files", "--others", "--exclude-standard", "-z")
        return ([x for x in changed.split(b"\0") if x], [x for x in unknown.split(b"\0") if x])

    def _scan_one(self, changed, unknown, selected):
        snapshot = self._snapshot(changed, unknown, selected)
        if snapshot is None:
            return None
        edit = analyze(*snapshot)
        if edit and selected is not None:
            return replace(edit, excluded_files=len(changed) + len(unknown) - 1)
        return edit

    def _snapshot(self, changed, unknown, selected):
        paths = changed + unknown
        if selected is not None:
            # Select from a byte-exact Git listing. A CLI argument must never
            # become a Git revision, option, glob, or pathspec.
            if (not isinstance(selected, str) or len(selected) > 1024 or not selected.endswith(".py")
                    or not all(part.isidentifier() for part in selected[:-3].split("/"))):
                raise Rejected("INVALID_FILE", "use the exact repository-relative Python file with / separators")
            chosen = os.fsencode(selected)
            if chosen not in changed:
                raise Rejected("FILE_NOT_CHANGED", "select a tracked file changed against the enrolled commit")
            if chosen in unknown:
                raise Rejected("STRUCTURAL_CHANGE", "selected path is now untracked")
            path = selected
        elif not paths:
            return None
        elif len(paths) > 1:
            raise Rejected("MULTIPLE_EDITS", "select tracked Python files with --file or isolate one edit")
        elif unknown:
            raise Rejected("STRUCTURAL_CHANGE", "new files need separate review")
        else:
            path = os.fsdecode(paths[0])
        full = self.root / path
        if not full.is_file() or full.resolve() != full or not full.is_relative_to(self.root):
            raise Rejected("STRUCTURAL_CHANGE", "new, removed or linked files need separate review")
        before = self._git("show", self.base + ":" + path)
        with full.open("rb") as f:
            after = f.read(_MAX_SOURCE + 1)
        if max(len(before), len(after)) > _MAX_SOURCE:
            raise Rejected("UNSUPPORTED_METHOD", "source file too large")
        return path, before, after

    def publish(self, edit, site, *, on_create=None):
        from ..live import approved
        return approved._publish_payload(self.store, self._signer, self.profile, edit.kind, site,
                                         edit.payload(site), edit.kind + "-v1", on_create=on_create)

    def enroll_native(self, directory):
        """Only the launch command can enroll an operator-controlled local build directory."""
        from ..live import approved
        path = Path(directory).expanduser().absolute()
        if path.is_relative_to(self.root) or path.is_relative_to(self.store):
            raise ValueError("keep native builds outside the source and approval directories")
        self.native_root = approved._private(path, create=True)

    def publish_native(self, source):
        from ..live import approved, hc_native
        if self.native_root is None:
            raise Rejected("NATIVE_NOT_ENROLLED", "start with hr serve --native-dir DIR for local builds")
        site, abi, digest = source["site"], source["abi"], source["sha256"]
        if (site != hc_native.SITE or type(abi) is not str or abi not in hc_native.KINDS
                or type(digest) is not str or not approved._HEX.fullmatch(digest)):
            raise Rejected("INVALID_NATIVE_ARTIFACT", "expected the HC build site, ABI and SHA256")
        try:
            root = approved._private(self.native_root)
            payload = approved._read(root / (digest + ".so"), approved._LIMIT["native"], secret=True)
            if _hash(payload) != digest:
                raise Rejected("ARTIFACT_MISMATCH", "native build changed after the manifest was issued")
            return approved._publish_payload(self.store, self._signer, self.profile, "native", site, payload, abi)
        except (OSError, ValueError) as exc:
            raise Rejected("INVALID_NATIVE_ARTIFACT", "need one private, digest-named HC shared object") from exc

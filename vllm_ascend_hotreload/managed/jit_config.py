"""Check the bounded config expressions used by Ascend Triton decorators.

Planning inspects AST only. Preparation verifies named inputs against the
already loaded module before any comprehension or decorator is executed.
"""
import ast

_LIMIT = 256


def named_default(node, env=None):
    """Allow scalar constants and fixed tuple fields, with no user indexing."""
    index = None
    if isinstance(node, ast.Subscript):
        if not (isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
                and 0 <= node.slice.value < _LIMIT):
            return False
        node, index = node.value, node.slice.value
    if not isinstance(node, ast.Name) or not node.id.isupper():
        return False
    if env is None:
        return True
    if node.id not in env:
        return False
    value = env[node.id]
    if index is not None:
        if type(value) is not tuple or index >= len(value):
            return False
        value = value[index]
    return type(value) in (int, float, bool, str, type(None))


def _sequence(node, env):
    if isinstance(node, ast.Name):
        if env is None:
            return None
        values = env.get(node.id)
    else:
        values = ast.literal_eval(node)
    if type(values) not in (list, tuple) or not 0 < len(values) <= _LIMIT:
        raise ValueError("unbounded Triton configuration sequence")
    return values


def _config(node, names):
    def scalar(value):
        return ((isinstance(value, ast.Name) and value.id in names)
                or (isinstance(value, ast.Constant) and type(value.value) in (int, bool, float, str)))
    if (not isinstance(node, ast.Call) or ast.unparse(node.func) != "triton.Config"
            or len(node.args) != 1 or not isinstance(node.args[0], ast.Dict)):
        return False
    params = node.args[0]
    return (all(isinstance(k, ast.Constant) and type(k.value) is str for k in params.keys)
            and all(scalar(v) for v in params.values)
            and all(kw.arg and scalar(kw.value) for kw in node.keywords))


def _autotune(wrapper, env):
    fields = {kw.arg: kw.value for kw in wrapper.keywords}
    if wrapper.args or len(wrapper.keywords) != 2 or fields.keys() != {"configs", "key"}:
        return False
    keys = ast.literal_eval(fields["key"])
    if type(keys) not in (tuple, list) or not all(type(k) is str for k in keys):
        return False
    configs = fields["configs"]
    if isinstance(configs, ast.Name):
        values = _sequence(configs, env)
        return values is None or all(type(v) is env["triton"].Config for v in values)
    if isinstance(configs, (ast.List, ast.Tuple)):
        return 0 < len(configs.elts) <= _LIMIT and all(_config(x, ()) for x in configs.elts)
    if not isinstance(configs, ast.ListComp):
        return False
    names, count = set(), 1
    for item in configs.generators:
        if item.ifs or item.is_async:
            return False
        unpack = isinstance(item.target, (ast.List, ast.Tuple))
        targets = item.target.elts if unpack else [item.target]
        for target in targets:
            if not isinstance(target, ast.Name) or target.id in names:
                return False
            names.add(target.id)
        values = _sequence(item.iter, env)
        if values is not None:
            count *= len(values)
            if count > _LIMIT:
                return False
            for row in values:
                row = row if unpack else (row,)
                if (type(row) not in (tuple, list) or len(row) != len(targets)
                        or not all(type(v) is int for v in row)):
                    return False
    return _config(configs.elt, names)


def _heuristics(wrapper):
    if len(wrapper.args) != 1 or wrapper.keywords or not isinstance(wrapper.args[0], ast.Dict):
        return False
    mapping = wrapper.args[0]
    if not all(isinstance(k, ast.Constant) and type(k.value) is str for k in mapping.keys):
        return False
    for fn in mapping.values:
        if (not isinstance(fn, ast.Lambda) or fn.args.defaults or fn.args.kwonlyargs
                or any(isinstance(n, ast.Call) and ast.unparse(n.func) not in
                       {"max", "min", "triton.next_power_of_2", "triton.cdiv"} for n in ast.walk(fn))):
            return False
    return True


def wrappers_supported(wrappers, env=None):
    if len(wrappers) > 4:
        return False
    try:
        for i, wrapper in enumerate(wrappers):
            if not isinstance(wrapper, ast.Call):
                return False
            name = ast.unparse(wrapper.func)
            if name == "triton.autotune" and i == len(wrappers) - 1:
                if not _autotune(wrapper, env):
                    return False
            elif name != "triton.heuristics" or not _heuristics(wrapper):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False

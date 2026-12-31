"""Identify startup declarations that reappear in a complete successor snapshot."""
import ast

from .source import _tree_hash


def omitted(previous, bundle):
    """Only module-level declarations under a retained, installed owner qualify."""
    present = {row["symbol"] for row in bundle["changes"]}
    result = {}
    for row in previous["changes"]:
        symbol, kind, op = row["symbol"], row["kind"], row["operation"]
        name, _, key = symbol.rpartition(".")
        if (symbol in present or "previous_kind" in row or not bundle["modules"].get(name, {}).get("base")
                or name in previous.get("retired_modules", {}) or name in bundle.get("retired_modules", {})):
            continue
        if (kind in ("python", "triton") and op in ("delete", "modify", "rebuild")
                or kind == "constant" and op == "modify" or kind == "import" and op == "delete"):
            result.setdefault(name, {})[key] = kind
    return result


def summary(groups):
    return {name + "." + key: row["kind"] for name, group in groups.items() for key, row in group.items()}


def plan(previous, bundle, snapshot):
    """Require an unchanged declaration in both startup and successor text.

    An absent diff alone does not prove that a declaration should return.
    The Worker independently checks the signed predecessor and its undo log.
    """
    from .changes import _kind, _pair
    files = {row.path: row for row in snapshot.files}
    result = {}
    for name, group in omitted(previous, bundle).items():
        module = bundle["modules"][name]
        file = files.get(module["path"])
        if not file or file.operation != "modify" or file.manifest()["base"] != module["base"]:
            continue
        a, c = _pair(file)
        for key, kind in group.items():
            if kind == "constant":
                before = a.constants.get(key)
                if before is None or repr(before) != repr(c.constants.get(key)):
                    continue
            elif kind == "import":
                before = a.imports.get(key)
                if not before or before != c.imports.get(key):
                    continue
            else:
                fn = a.defs.get(key)
                if (not isinstance(fn, ast.FunctionDef) or _kind(fn) != kind
                        or kind == "python" and fn.decorator_list or key not in c.defs):
                    continue
                before = _tree_hash(fn)
                if before != _tree_hash(c.defs[key]):
                    continue
            result.setdefault(name, {})[key] = {"kind": kind, "before": before}
    return result

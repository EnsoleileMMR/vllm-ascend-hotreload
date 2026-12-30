"""Inventory the differences between two admitted definitions before rewriting.

An edit belongs to its smallest independently observed site. In x == 0 -> x < 1
the operator and constant belong to one comparison. A sibling, enclosing
decision or function entry cannot account for a missing comparison.
"""
import ast
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
from functools import cache

from ..managed.source import _tree_hash

MAX_SLOTS = 96
MAX_PATH = 320
_COMPOUND = (ast.With, ast.Try, ast.Match) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
_CONTROL = (ast.If, ast.While, ast.For)


class Limit(Exception):
    pass


def _align(old, new, key):
    """Do not reuse one old element for several new ones."""
    if max(len(old), len(new)) > 512:
        raise Limit
    a, b = list(map(key, old)), list(map(key, new))
    ca, cb = Counter(a), Counter(b)
    common = ca.keys() & cb.keys()
    if ([k for k in a if k in common] != [k for k in b if k in common]
            or any(ca[k] != cb[k] for k in common)):
        return None
    return SequenceMatcher(None, a, b, autojunk=False).get_opcodes()


def _below(path, parent):
    return path == parent or path.startswith((parent + ".", parent + "["))


def _contains(tree, part, key):
    """An intact expression can move under a new receiver, argument or operator."""
    needle = key(part)
    return any(n is not tree and type(n) is type(part) and key(n) == needle for n in ast.walk(tree))


def _guarded(statements, key, wanted):
    """Find intact statements under new guards, without crossing into a new scope."""
    for stmt in statements:
        if isinstance(stmt, _CONTROL):
            for child in (*stmt.body, *stmt.orelse):
                if key(child) in wanted:
                    yield child
                elif isinstance(child, _CONTROL):
                    yield from _guarded((child,), key, wanted)


def suites(node):
    """Statement lists that may be edited independently under a stable header."""
    for field in ("body", "orelse", "finalbody"):
        if hasattr(node, field):
            yield node, field, "." + field
    for field in ("handlers", "cases"):
        for i, part in enumerate(getattr(node, field, ())):
            yield part, "body", f".{field}[{i}].body"


def _header(node):
    shell = deepcopy(node)
    for owner, field, _ in suites(shell):
        setattr(owner, field, [])
    return _tree_hash(shell)


class Regions:
    """Compare AST fields independently of which events the rewriter supports."""

    def __init__(self, old, new, *, boolean_moves=False):
        # The cache is private to this immutable comparison. Do not retain ASTs across trials.
        self._node_key = cache(_tree_hash)
        self.edits = {}
        self.omitted = []
        self.size = 0
        self.statements = {}
        self.retained = set()
        self.compound = set()
        self.changed = set()
        self.boolean_moves, self.moves = boolean_moves, {}
        docs = [ast.get_docstring(n, clean=False) for n in (old, new)]
        if docs[0] != docs[1]:
            self.skip("docstring", "DOCSTRING")
        a, b = (int(d is not None) for d in docs)
        self.sequence(old.body[a:], new.body[b:], "body", statements=True, a=a, b=b)
        if not self.edits and not self.omitted and self.key(old) != self.key(new):
            self.skip("body", "UNMAPPED_CHANGE")

    def key(self, value):
        return self._node_key(value) if isinstance(value, ast.AST) else (type(value), repr(value))

    def skip(self, path, reason):
        if len(path) > MAX_PATH or len(self.omitted) >= MAX_SLOTS:
            raise Limit
        item = dict(path=path, reason=reason)
        if item not in self.omitted:
            self.omitted.append(item)

    def add(self, site, path):
        if len(path) > MAX_PATH or self.size >= 2 * MAX_SLOTS:
            raise Limit
        self.edits.setdefault(site, []).append(path)
        self.size += 1

    def sequence(self, old, new, path, *, statements=False, site=None, a=0, b=0):
        alignment = _align(old, new, self.key)
        if alignment is None:
            self.skip(path, "AMBIGUOUS_MOVE_OR_REPEAT")
            return
        for tag, i, j, k, end in alignment:
            if tag == "equal":
                continue
            paired = tag == "replace" and j - i == end - k
            if statements and tag == "replace" and not paired:
                # A single new control structure can enclose several old
                # statements. An unwrapped old block has no new event.
                if self.wrapped(new[k:end], old[i:j], path, removing=True):
                    continue
                if self.wrapped(old[i:j], new[k:end], path):
                    i = j
            if i < j and not paired:
                self.skip(f"{path}[{a+i}:{a+j}]", "OLD_ONLY" if tag == "delete" else "UNPAIRED_OLD_REGION")
            for ix in range(k, end):
                if statements and new[ix] in self.retained:
                    continue
                previous = old[i + ix - k] if paired else None
                key = f"{path}[{b+ix}]"
                count = self.size + len(self.omitted)
                if statements:
                    self.statements[new[ix]] = key
                    self.statement(previous, new[ix], key)
                else:
                    self.walk(previous, new[ix], key, site or key)
                if count == self.size + len(self.omitted):
                    self.skip(key, "UNMAPPED_CHANGE")

    def wrapped(self, parts, guards, path, *, removing=False):
        """Pair an entire retained block only if it is present under the guard."""
        if not any(isinstance(stmt, _CONTROL) for stmt in guards):
            return False
        keys = set(map(self.key, parts))
        kept = list(_guarded(guards, self.key, keys))
        if set(map(self.key, kept)) != keys:
            return False
        if _align(parts, kept, self.key) is None:
            self.skip(path, "AMBIGUOUS_MOVE_OR_REPEAT")
        if removing:
            self.skip(path, "OLD_ONLY")
        else:
            self.retained.update(kept)
        return True

    def statement(self, old, stmt, path):
        if old is not None:
            if self.wrapped([stmt], [old], path, removing=True):
                return
            if self.wrapped([old], [stmt], path):
                old = None
        same = type(old) is type(stmt)
        if isinstance(stmt, _CONTROL):
            control = isinstance(old, _CONTROL)
            if control and not same:
                self.add(path + ".test" if isinstance(stmt, ast.If) else path, path)
            fields = ("iter", "target") if isinstance(stmt, ast.For) else ("test",)
            for field in fields:
                key = path + "." + field
                self.walk(getattr(old, field, None) if control else None, getattr(stmt, field), key, key)
            for field in ("body", "orelse"):
                previous = getattr(old, field) if control else []
                self.sequence(previous, getattr(stmt, field), path + "." + field, statements=True)
        elif isinstance(stmt, _COMPOUND):
            if not same or _header(old) != _header(stmt):
                self.skip(path, "UNSUPPORTED_REGION")
                return
            self.compound.add(stmt)
            for (src, _, _), (dst, field, suffix) in zip(suites(old), suites(stmt)):
                self.sequence(getattr(src, field), getattr(dst, field), path + suffix, statements=True)
        elif isinstance(stmt, (ast.AnnAssign, ast.Assign, ast.AugAssign, ast.Return)):
            if not same:
                self.add(path, path)
            for field, value in ast.iter_fields(stmt):
                prior = getattr(old, field) if same else None
                if field == "annotation":
                    if self.key(value) != self.key(prior):
                        self.skip(path + ".annotation", "NO_EXECUTABLE_VALUE")
                elif same or field == "value":
                    self.field(prior, value, path + "." + field, path)
        else:
            self.walk(old, stmt, path, path)

    def field(self, old, value, path, site):
        if isinstance(value, list):
            self.sequence(old, value, path, site=site)
        else:
            self.walk(old, value, path, site)

    def walk(self, old, new, path, site):
        if self.key(old) == self.key(new):
            return
        if len(path) > MAX_PATH:
            raise Limit
        self.changed.add(path)
        expressions = isinstance(new, ast.expr) and isinstance(old, ast.expr)
        if expressions and _contains(old, new, self.key):
            self.skip(path, "OLD_ONLY")
            return
        if isinstance(new, ast.BoolOp):
            wrapped = old is not None and any(self.key(v) == self.key(old) for v in new.values)
            if wrapped or not isinstance(old, ast.BoolOp) or type(old.op) is not type(new.op):
                self.add(site, path + ".op")
            terms = old.values if isinstance(old, ast.BoolOp) else []
            if (self.boolean_moves and not wrapped and isinstance(old, ast.BoolOp)
                    and type(old.op) is type(new.op) and len(terms) == len(new.values) <= MAX_SLOTS):
                before, after = list(map(self.key, terms)), list(map(self.key, new.values))
                if len(set(before)) == len(before) and set(before) == set(after):
                    # One scope, one operator, unique endpoints. This attributes
                    # evaluation order only, never equivalent side effects.
                    for i, value in enumerate(after):
                        j = before.index(value)
                        if i != j:
                            operand = f"{path}.values[{i}]"
                            self.moves[operand] = j
                            self.add(operand, operand)
                    return
            if wrapped:
                terms = [old]
            self.sequence(terms, new.values, path + ".values")
            return
        if isinstance(new, ast.IfExp):
            # Wrapping an existing expression in a conditional does not modify
            # the retained arm. If both arms match there is no unique pairing.
            kept = [f for f in ("body", "orelse") if self.key(getattr(new, f)) == self.key(old)]
            same = isinstance(old, ast.IfExp) and not kept
            if len(kept) > 1:
                self.skip(path, "AMBIGUOUS_MOVE_OR_REPEAT")
            for field in ("test", "body", "orelse"):
                if field in kept:
                    continue
                key = path + "." + field
                self.walk(getattr(old, field) if same else None, getattr(new, field), key, key)
            return
        if isinstance(new, ast.UnaryOp) and isinstance(new.op, ast.Not):
            same = (isinstance(old, ast.UnaryOp) and isinstance(old.op, ast.Not)
                    and self.key(old) != self.key(new.operand))
            if not same:
                self.add(site, path + ".op")
            self.walk(old.operand if same else old, new.operand, path + ".operand", path + ".operand")
            return
        if isinstance(old, ast.BoolOp):
            self.skip(path, "UNPAIRED_OLD_REGION")
        if expressions:
            # Align intact subexpressions before comparing the fields of a new
            # wrapper with those of its operand (e.g. f(x) -> f(x).copy()).
            if _contains(new, old, self.key):
                self.add(site, path)
                return
        if type(old) is not type(new) or not isinstance(new, ast.AST):
            self.add(site, path)
            return
        for field, value in ast.iter_fields(new):
            self.field(getattr(old, field), value, path + "." + field, site)

    def reconcile(self, points):
        """A context marker or an unrelated edit cannot fill a missing site."""
        observed = {p["path"]: p for p in points if p["role"] == "change"}
        for site, paths in self.edits.items():
            if site in observed:
                observed[site]["edits"] = paths
                continue
            missing = next((o for o in self.omitted if _below(site, o["path"])), None)
            if missing is None:
                self.skip(site, "UNMAPPED_CHANGE")
                missing = self.omitted[-1]
            missing.setdefault("edits", []).extend(paths)

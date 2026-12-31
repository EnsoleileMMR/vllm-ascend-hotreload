"""Stage a successor's verified startup bindings without undoing its parent."""
import sys
from types import FunctionType, MethodType

from ..managed.restore_bindings import omitted, summary
from .bindings import _MISSING, read
from .joint import _check_function, _jit_body, _module, _same_constant


def validate(prior, recipe):
    groups = recipe.get("restored_bindings", {})
    expected = omitted(prior.recipe, recipe) if prior else {}
    if groups.keys() != expected.keys():
        raise ValueError("incomplete startup binding recovery")
    for name, keys in expected.items():
        old = prior.recipe["modules"][name]
        if groups[name].keys() != keys.keys():
            raise ValueError("incomplete startup binding recovery: " + name)
        for key, kind in keys.items():
            row = groups[name][key]
            if kind == "constant":
                before = old.get("constants", {}).get(key, (None,))[0]
                valid = before is not None and _same_constant(row["before"], before)
            elif kind == "import":
                before, after = old["imports"].get(key, (None, None))
                valid = before and not after and before == row["before"]
            else:
                item = old["definitions"].get(key, {})
                valid = (item.get("kind") == kind and item.get("before") and item["before"] == row["before"]
                         and "previous_kind" not in item and "previous_import" not in item
                         and not item.get("executor_method"))
            if row["kind"] != kind or not valid:
                raise ValueError("unverified startup binding: " + name + "." + key)
    return groups


def _earliest(prior, owner, field):
    """Walk only the journal entries for this slot, proving every transition."""
    slot = id(owner), field
    value, found = read(owner, field), False
    while prior:
        row = prior.slots.entries.get(slot)
        if row:
            if slot not in prior.slots.written or row[0] is not owner or row[1] != field or row[3] is not value:
                raise ValueError("broken startup binding history: " + field)
            value, found = row[2], True
        prior = prior.prior
    return value, found


def _python_body(joint, fn):
    # Helpers keep their identity. Check the recorded code against the
    # installed source on a private function, never by mutating a live one.
    body, changed = fn, False
    if type(fn) is not FunctionType or fn.__closure__:
        raise ValueError("unsupported startup helper")
    for attr in ("__code__", "__defaults__", "__kwdefaults__", "__annotations__", "__doc__"):
        value, found = _earliest(joint.prior, fn, attr)
        if found:
            joint.slots.add(fn, attr, value)
            if attr == "__code__":
                body = FunctionType(value, fn.__globals__, fn.__name__)
                body.__qualname__ = fn.__qualname__
                changed = True
    return body, changed


def _pin(joint, owner, field, *, inverse=False):
    # Slots independently protect all attributes actually written.
    slot, value = (id(owner), field), read(owner, field)
    if slot not in joint.slots.entries:
        # A declaration may also be a live dependency. Only pins owned
        # exclusively by an inverse write may expire with its undo log.
        if inverse and slot not in joint.startup_guards:
            joint.undo_guards.add(slot)
        elif not inverse:
            joint.undo_guards.discard(slot)
        joint.startup_guards[slot] = owner, field, value
    return value


def _remember_body(joint, fn, *, inverse=False):
    if type(fn) in (MethodType, staticmethod, classmethod):
        fn = fn.__func__
    if type(fn) is FunctionType:
        for attr in ("__code__", "__defaults__", "__kwdefaults__"):
            _pin(joint, fn, attr, inverse=inverse)


def remember(joint, value, kind, *, inverse=False):
    """Protect hidden targets from their first withdrawal through later reuse."""
    fn = value
    if kind == "triton":
        for _ in range(5):
            # Read stored values only. A bound method is freshly allocated on
            # each lookup, and an inherited launcher can be shadowed later.
            _remember_body(joint, _pin(joint, fn, "run", inverse=inverse), inverse=inverse)
            for owner in type.__getattribute__(type(fn), "__mro__"):
                run = _pin(joint, owner, "run", inverse=inverse)
                if run is not _MISSING:
                    _remember_body(joint, run, inverse=inverse)
                    break
            fn = _pin(joint, fn, "fn", inverse=inverse)
            if type(fn) is FunctionType:
                break
        else:
            raise ValueError("startup JIT wrapper changed")
    _remember_body(joint, fn, inverse=inverse)


def stage(joint, scopes, link):
    groups = joint.recipe["restored_bindings"]
    compiled_files = {}
    for name, group in groups.items():
        module = joint.live[name]
        _pin(joint, sys.modules, name)
        for key, row in group.items():
            symbol, kind = name + "." + key, row["kind"]
            old = read(module, key)
            original, recorded = _earliest(joint.prior, module, key)
            if original is _MISSING:
                raise ValueError("missing startup binding: " + symbol)
            if kind == "constant":
                if not _same_constant(original, row["before"]):
                    raise ValueError("startup constant changed: " + symbol)
            elif kind == "import":
                provider, field = row["before"]
                source = _module(provider)
                _pin(joint, sys.modules, provider)
                if old is not _MISSING or original is not (source if field is None else _pin(joint, source, field)):
                    raise ValueError("startup import changed: " + symbol)
            else:
                if kind == "python":
                    baseline, changed = _python_body(joint, original)
                    recorded |= changed
                    fn = baseline
                else:
                    baseline, fn = original, _jit_body(original)
                if fn.__globals__ is not vars(module) or fn.__qualname__ != key:
                    raise ValueError("startup function owner changed: " + symbol)
                _check_function(baseline, {**row, "operation": "modify"}, symbol, compiled_files)
                remember(joint, original, kind)
                if old is not _MISSING and old is not original:
                    link(old, original, symbol)
                    joint._retain(old, kind, symbol)
            if not recorded:
                raise ValueError("no startup binding history: " + symbol)
            joint.slots.add(module, key, original)
            scopes[name][key] = original
    return summary(groups)

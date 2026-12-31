"""Discover actual call owners. No model class, depth, tensor width or layer prefix is assumed."""

from collections import Counter
from dataclasses import dataclass
from functools import wraps
import hashlib
import inspect
import os
import re


@dataclass(frozen=True)
class Target:
    owner: object
    name: str
    in_model: bool
    # Only used for definition edits behind an overriding super() dispatcher.
    delegates: tuple = ()
    dispatch: str = ""
    # Extra registered names and saved bound methods share the same receiver.
    # They are guard evidence, never separate patch or probe targets.
    model_aliases: tuple = ()
    cached_methods: tuple = ()
    # A module-function edit can rely on these unchanged model receivers.
    caller_guards: tuple = ()

    def base_method(self):
        chain = iter(self.delegates)
        expected = next(chain, None)
        for cls in type(self.owner).__mro__:
            if self.name not in vars(cls):
                continue
            raw = vars(cls)[self.name]
            if expected is None:
                if not inspect.isfunction(raw):
                    break
                return raw
            if cls is not expected[0] or raw is not expected[1] or raw.__code__ is not expected[2]:
                break
            expected = next(chain, None)
        raise ValueError("super dispatch changed")

    @property
    def method(self):
        if self.delegates:
            return self.base_method().__get__(self.owner)
        return getattr(self.owner, self.name)

    def describe(self):
        info = {"type": type(self.owner).__qualname__, "method": self.name,
                "in_model": self.in_model}
        method = self.method
        func = method.__func__ if inspect.ismethod(method) else method
        if inspect.isfunction(func):
            module, name = func.__module__, func.__qualname__
            if (type(module) is str and type(name) is str and len(module) + len(name) <= 512
                    and all(x.isidentifier() for x in (module + "." + name).split("."))):
                info.update(module=module, qualname=name)
                # Never return an installation path. Only suggest a repository
                # path when it also matches the running function's source file.
                path = module.replace(".", "/") + ".py"
                if hasattr(func, "__wrapped__"):
                    from ..managed.source import _definition
                    try:
                        func = _definition(method)
                    except (ValueError, TypeError, AttributeError):
                        return info
                if (module.startswith(("vllm.", "vllm_ascend."))
                        and func.__code__.co_filename.replace("\\", "/").endswith("/" + path)):
                    info["source_path"] = path
        return info


def discover(runner):
    """A shared module is not a unique call site. Do not silently change all its aliases."""
    sites = {}
    methods = ("sample", "sample_tokens")
    if os.getenv("ASCEND_HOTRELOAD_SESSION"):
        # These host methods drive a step outside graph capture. Keep lifecycle,
        # buffer allocation and graph construction out of the editable set.
        methods += ("prepare_inputs", "_prepare_inputs_impl", "execute_model")
    for name in methods:
        if callable(getattr(runner, name, None)):
            sites["runner." + name] = Target(runner, name, False)
    model = runner.get_model()
    paths = list(model.named_modules(remove_duplicate=False))
    counts = Counter(id(module) for _, module in paths)
    for path, module in paths:
        if counts[id(module)] > 1:
            continue
        if path and not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", path):
            continue
        if callable(getattr(module, "forward", None)):
            site = "model." + (path + "." if path else "") + "forward"
            sites[site] = Target(module, "forward", True)
    return sites


class Binding:
    """Keep the exact old instance attribute or fall back to its original class descriptor."""

    def __init__(self, target, site, variant, transform=None, digest=None, *, replace=None):
        self.target = target
        self.site = site
        self.variant = variant
        self.old = target.method
        self.had_attr = target.name in vars(target.owner)
        self.old_attr = vars(target.owner).get(target.name)
        import torch
        capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        self.calls = self.errors = self.capture_calls = 0
        self.capture_supported = callable(capture)
        self.installed = False
        self.digest = digest or hashlib.sha256(
            (site + ":" + variant + ":" + inspect.getsource(Binding)).encode()
        ).hexdigest()

        @wraps(self.old)
        def replacement(*args, **kwargs):
            # A callback retained during a trial must not keep executing
            # retired code after an undo (including temporary logits probes).
            if not self.installed:
                return self.old(*args, **kwargs)
            self.calls += 1
            if self.capture_supported and self.target.in_model and capture():
                self.capture_calls += 1
            if replace is not None:
                return replace(self.old, *args, **kwargs)
            out = self.old(*args, **kwargs)
            if transform is None:
                return out
            try:
                return transform(out)
            except (TypeError, ValueError):
                # Unsupported builtin output. Keep the rank in lockstep through
                # the canary so that the coordinator can reject and restore it.
                self.errors += 1
                return out

        self.fn = self.instrumented = replacement
        self.sealed = False
        # Keep instrumentation out of the published call path. A replacement
        # may still need to delegate to the previous method, e.g. for clone.
        old = self.old
        if replace:
            @wraps(old)
            def published(*args, **kwargs):
                return replace(old, *args, **kwargs)
        elif transform:
            @wraps(old)
            def published(*args, **kwargs):
                return transform(old(*args, **kwargs))
        else:
            published = old
        self.published = published

    def observe(self, enable):
        if not self.installed or self.target.method is not self.fn:
            raise RuntimeError("cannot change observation of a displaced binding")
        fn = self.instrumented if enable else self.published
        setattr(self.target.owner, self.target.name, fn)
        self.fn, self.sealed = fn, not enable
        if self.target.method is not self.fn:
            raise RuntimeError("unable to release method observer")

    def seal(self):
        self.observe(False)

    def install(self):
        t = self.target
        current = t.method
        # A fresh bound-method object is returned by __get__ on every class lookup.
        if self.installed or not (current is self.old or (
            inspect.ismethod(current) and inspect.ismethod(self.old)
            and current.__self__ is self.old.__self__ and current.__func__ is self.old.__func__
        )):
            raise RuntimeError("call target drifted before install")
        setattr(t.owner, t.name, self.fn)
        self.installed = True
        if t.method is not self.fn:
            raise RuntimeError("instance method is not writable")

    def restore(self):
        if not self.installed:
            return
        t = self.target
        if t.method is not self.fn:
            raise RuntimeError("another writer changed our binding")
        if self.had_attr:
            setattr(t.owner, t.name, self.old_attr)
        else:
            delattr(t.owner, t.name)
        self.installed = False

    def stats(self):
        return {"calls": self.calls, "installed": self.installed, "errors": self.errors, "sealed": self.sealed,
                "capture_calls": self.capture_calls if self.capture_supported else None,
                "current": self.installed and self.target.method is self.fn}


def python_binding(target, site, variant, *, testing=False):
    if variant == "observe":
        return Binding(target, site, variant)
    if not target.in_model:
        raise ValueError("only observation is permitted on runner output")
    if variant not in ("clone", "zero_test") or (variant == "zero_test" and not testing):
        raise ValueError("unknown or disabled Python variant")

    def materialize(out):
        import torch
        if torch.is_tensor(out):
            return torch.zeros_like(out) if variant == "zero_test" else out.clone()
        if type(out) is tuple:
            return tuple(materialize(t) for t in out)
        if out is None:
            return None
        raise TypeError("clone expects a tensor or tuple of tensors")

    return Binding(target, site, variant, materialize)

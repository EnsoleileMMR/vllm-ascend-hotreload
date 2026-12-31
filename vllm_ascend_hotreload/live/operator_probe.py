"""Bounded direct checks for functional operators skipped by eager graph warmup.

Only capture shape metadata. Run the uninstrumented launcher with private
inputs after the framework has finished all graph construction and barriers.
No model calls, saved activations, random state changes, or permanent hooks.
"""
from collections import Counter, defaultdict
import inspect
import sys
from types import FunctionType, ModuleType
from typing import NamedTuple


class _Input(NamedTuple):
    rows: int
    width: int
    pitch: int
    dtype: object
    device: object


def _signature(torch, args):
    signature = []
    for x in args:
        if x is None or type(x) in (int, bool):
            signature.append(x)
        elif (type(x) is torch.Tensor and x.ndim == 2 and x.is_floating_point()
              and x.device.type == "npu" and x.stride(1) == 1 and x.stride(0) >= x.shape[1]
              and x.shape[0] > 0 and x.shape[1] > 0):
            signature.append(_Input(*x.shape, x.stride(0), x.dtype, x.device))
        else:
            return
    tensors = [s for s in signature if type(s) is _Input]
    if (tensors and len({(s.rows, s.device) for s in tensors}) == 1
            and len({id(x) for x in args if type(x) is torch.Tensor}) == len(tensors)):
        return tuple(signature)


def _inputs(torch, signature, rows=None):
    tensors = [s for s in signature if type(s) is _Input]
    n = rows or tensors[0].rows
    if n * sum(s.pitch * s.dtype.itemsize for s in tensors) > 96 * 1024**2:
        raise ValueError("operator reference input budget exceeded")
    generator = torch.Generator(device=tensors[0].device).manual_seed(471)
    return tuple(torch.empty_strided((n, s.width), (s.pitch, 1), dtype=s.dtype,
                                     device=s.device).normal_(generator=generator)
                 if type(s) is _Input else s for s in signature)


def _boundaries(fn):
    # Use the *active* backend profile. Unsupported fields never relax a
    # launch requirement. Do not infer kernel selection from the threshold.
    module = sys.modules.get("vllm_ascend.device.hardware_profile")
    get = getattr(module, "get_current_hardware_profile", None)
    names = fn.__code__.co_names
    if (get is None or "get_current_hardware_profile" not in names or
            fn.__globals__.get("get_current_hardware_profile") is not get):
        return ()
    profile = get()
    rows = set()
    for key in names:
        if key.endswith("_min_rows"):
            n = getattr(profile, key, None)
            if type(n) is int and 1 < n <= 4096:
                rows.update((n - 1, n))
    return sorted(rows) if len(rows) <= 4 else ()


class OperatorProbe:
    @classmethod
    def create(cls, candidate, trace, member):
        if not getattr(candidate, "changes", None):
            return
        target = member.target
        schema = getattr(target, "dispatch", "")
        if not schema or "!" in schema or not schema.endswith(" -> Tensor") or type(target.owner) is not ModuleType:
            return
        fn = target.method
        if type(fn) is not FunctionType or fn not in candidate.changes or fn.__closure__:
            return
        old, code = candidate.changes[fn]
        if (code.co_kwonlyargcount or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
                or not 1 <= code.co_argcount <= 8):
            return
        return cls(member, trace, old, FunctionType(code, fn.__globals__))

    def __init__(self, member, trace, old, fn):
        self.member, self.trace, self.old, self.fn = member, trace, old, fn
        self.samples = defaultdict(Counter)
        self.count = 0
        self.names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        self.valid = True

    def observe(self, frame):
        if not self.valid:
            return
        current = self.trace.current
        if not current or not current[0]:
            self.valid = False
            return
        self.count += 1
        args = tuple(frame.get(name) for name in self.names)
        signature = _signature(sys.modules["torch"], args)
        if not signature or self.count > 4096:
            self.valid = False
            return
        self.samples[current[1]][signature] += 1

    def check(self, joint):
        if not self.valid or self.samples.keys() != self.trace.labels:
            return
        import torch
        with torch.inference_mode():
            observed = set()
            for label, samples in self.samples.items():
                row = self.trace.operator.setdefault(label, {})
                before = set(row)
                with self.trace.direct(row, label=label):
                    for signature, count in samples.items():
                        args = _inputs(torch, signature)
                        for _ in range(count):
                            self.fn(*args)
                        del args
                observed.update(row.keys() - before)
            torch.npu.synchronize()
            if self.trace.error:
                return
            hits = set().union(*(p.keys() for p in self.trace.capture.values()))
            missing = self.trace.symbols - hits
            from .paths import boundary_kernels
            entry = self.member.target
            eligible = boundary_kernels(joint.recipe, entry.owner.__name__ + "." + entry.method.__qualname__)
            if missing.intersection(eligible) and observed.intersection(hits, eligible):
                self._outside_graph(torch, joint)

    def _outside_graph(self, torch, joint):
        rows = _boundaries(self.fn)
        if not rows:
            return
        # Extrapolate only a homogeneous row dimension. All other dimensions,
        # strides, scalar arguments and devices must agree across descriptors.
        templates = {tuple(s._replace(rows=1) if type(s) is _Input else s for s in signature)
                     for batch in self.samples.values() for signature in batch}
        if len(templates) != 1:
            return
        signature = templates.pop()
        env = dict(self.fn.__globals__)
        for owner, name, previous, _ in joint.slots.entries.values():
            if owner is self.member.target.owner:
                env[name] = previous
        original = FunctionType(self.old, env)
        for n in rows:
            args = _inputs(torch, signature, n)
            before, after = {}, {}
            with self.trace.direct(before, previous=True):
                expected = original(*args)
            with self.trace.direct(after):
                actual = self.fn(*args)
            torch.npu.synchronize()
            if (not before or before.keys() != after.keys() or expected.dtype != actual.dtype
                    or not torch.equal(expected, actual)):
                raise ValueError(f"operator boundary check failed at {n} rows")
            record = self.trace.boundaries.setdefault(str(n), {"before": {}, "after": {}, "equal": True})
            if record["after"].keys() & after.keys():
                raise ValueError("ambiguous operator boundary")
            record["before"].update(before)
            record["after"].update(after)
            del expected, actual, args

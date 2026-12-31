"""Worker-local scratch is owned by the same reversible slots as its code."""
import dis
import os
import sys
from dataclasses import dataclass
from math import prod
from types import FunctionType
from weakref import ref

from .bindings import _MISSING, references
from .discovery import _mapping, stored_fields
from .resource_budget import MIB, _free_hbm


def _tensor(torch, value, *, parameter=False):
    types = (torch.Tensor, torch.nn.Parameter) if parameter else (torch.Tensor,)
    if type(value) not in types or not parameter and not value.is_contiguous():
        raise ValueError("scratch needs a dense contiguous Tensor")
    return value


def _lookup(torch, owner, name):
    if name in owner:
        return owner[name]
    # A weight is only a metadata source. Do not fetch it through a
    # descriptor, execute a module, or materialize a copy of its data.
    for slot in ("_parameters", "_buffers"):
        registry = owner.get(slot)
        if type(registry) is dict and name in registry:
            return _tensor(torch, registry[name], parameter=True)
    raise ValueError("missing scratch input " + name)


def _dimension_field(torch, owner, kind, name):
    # Read the live definition, not the edited file on disk. Qwen4 and
    # several derived layers expose widths as self.groups * self.width.
    # Do not execute a descriptor, even once during candidate preparation.
    descriptor = next((vars(c)[name] for c in kind.__mro__ if name in vars(c)), None)
    if descriptor is None:
        return _lookup(torch, owner, name)
    if type(descriptor) is property and type(descriptor.fget) is FunctionType:
        code = descriptor.fget.__code__
        ops = [i for i in dis.get_instructions(code) if i.opname not in ("RESUME", "NOP")]
        if (len(ops) == 6 and code.co_argcount == 1 and not code.co_kwonlyargcount
                and all(ops[i].opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and ops[i].arg == 0 for i in (0, 2))
                and ops[1].opname == ops[3].opname == "LOAD_ATTR" and ops[-1].opname == "RETURN_VALUE"
                and (ops[4].opname == "BINARY_MULTIPLY" or ops[4].opname == "BINARY_OP" and ops[4].argrepr == "*")):
            fields = (ops[1].argval, ops[3].argval)
            if (all(type(owner.get(k)) is int and owner[k] > 0 for k in fields)
                    and not any(k in vars(c) for c in kind.__mro__ for k in fields)):
                return owner[fields[0]] * owner[fields[1]]
    raise ValueError("unverified scratch dimension property " + name)


def _layout(torch, owner, spec, kind):
    def template(name):
        return _tensor(torch, _lookup(torch, owner, name), parameter=True)

    def dimension(item):
        if type(item) is tuple:
            if len(item) == 3:
                op, name, scalar = item
                value = _dimension_field(torch, owner, kind, name)
                if type(scalar) is str:
                    scalar = _dimension_field(torch, owner, kind, scalar)
                if type(value) is not int or value <= 0 or type(scalar) is not int or scalar <= 0:
                    raise ValueError("invalid scratch dimension")
                return value + scalar if op == "+" else value * scalar
            name, index = item
            return template(name).shape[index]
        return item if type(item) is int else _dimension_field(torch, owner, kind, item)

    def metadata(key):
        if key not in spec:
            return getattr(like, key) if like is not None else torch.get_default_dtype()
        kind, arg = spec[key]
        if kind == "tensor":
            return getattr(template(arg), key)
        if kind == "field":
            return _lookup(torch, owner, arg)
        if kind == "torch" and key == "dtype" and not arg.startswith("_"):
            return vars(torch)[arg]
        if kind == "device" and key == "device":
            return arg
        raise ValueError("unknown scratch metadata")

    like = template(spec["like"]) if "like" in spec else None
    shape = tuple(like.shape) if like is not None else tuple(map(dimension, spec["shape"]))
    if len(shape) == 1 and type(shape[0]) in (torch.Size, tuple):
        shape = tuple(shape[0])
    dtype, device = metadata("dtype"), metadata("device")
    if (not 1 <= len(shape) <= 8 or any(type(n) is not int or n <= 0 for n in shape)
            or type(dtype) is not torch.dtype or type(device) not in (str, torch.device)):
        raise ValueError("invalid scratch Tensor metadata")
    device = torch.device(device)
    if device.type == "npu":
        current = torch.npu.current_device()
        if device.index not in (current, None):
            raise ValueError("scratch belongs to a different Worker device")
        device = torch.device("npu", current)
    elif device.type != "cpu" or device.index is not None:
        raise ValueError("unmanaged scratch device")
    return Layout(shape, dtype, device)


@dataclass(frozen=True)
class Layout:
    shape: tuple
    dtype: object
    device: object

    @property
    def size(self):
        return prod(self.shape) * self.dtype.itemsize

    def pointer(self, torch, value):
        tensor = _tensor(torch, value)
        if (tensor.device != self.device or tensor.dtype is not self.dtype or tuple(tensor.shape) != self.shape
                or tensor.requires_grad or tensor._base is not None or tensor.storage_offset()
                or tensor.untyped_storage().nbytes() != self.size or not tensor.data_ptr()):
            raise ValueError("workspace allocation or ownership differs from the declaration")
        return tensor.data_ptr()

    def allocate(self, torch, spec, owner):
        factory = getattr(torch, spec["factory"])
        arg = _lookup(torch, owner, spec["like"]) if "like" in spec else self.shape
        return factory(arg, dtype=self.dtype, device=self.device)


def _owner(symbol, row, path, sites, modules, torch):
    module, cls, field = symbol.rsplit(".", 2)
    targets = [sites.get(path + "." + name.rpartition(".")[2]) for name in row["callers"]]
    if (not targets or any(not t or t.owner is not targets[0].owner for t in targets)
            or vars(modules[module]).get("torch") is not torch):
        raise ValueError("workspace consumer or torch binding changed")
    obj = targets[0].owner
    kind, owner = type(obj), _mapping(obj)
    if (kind is not vars(modules[module]).get(cls) or not owner and owner is not _mapping(obj)
            or kind.__getattribute__ is not object.__getattribute__
            or kind.__setattr__ not in (object.__setattr__, torch.nn.Module.__setattr__)
            or getattr(kind, "__getattr__", None) not in (None, torch.nn.Module.__getattr__)
            or any(field in vars(base) for base in kind.__mro__)):
        raise ValueError("workspace requires plain instance storage")
    for name in ("_parameters", "_buffers", "_modules"):
        if name in owner and (type(owner[name]) is not dict or field in owner[name]):
            raise ValueError("registered state is not private scratch")
    return obj, owner, field


def _private_storage(torch, owner, field, tensor):
    """The bindings walker checks aliases. Also catch views on local registered storage."""
    address = tensor.untyped_storage().data_ptr()
    for mapping in (owner, owner.get("_buffers", {}), owner.get("_parameters", {})):
        for key, other in mapping.items():
            if mapping is owner and key == field:
                continue
            if (type(other) in (torch.Tensor, torch.nn.Parameter) and other.device == tensor.device
                    and other.untyped_storage().data_ptr() == address):
                raise ValueError("workspace shares storage with " + str(key))


def _reserve(torch, device, requested):
    if device == "cpu":
        if requested > 64 * MIB:
            raise ValueError("CPU scratch budget exceeded")
        return
    free = _free_hbm(torch.npu)
    reserve = int(os.getenv("RSI_LIVE_MIN_FREE_MIB", "256")) * MIB
    if reserve < 0 or free is None or free - requested < reserve:
        raise ValueError("insufficient measured HBM budget for workspace")


def _manager_storage(torch):
    """Read the loaded vLLM manager, never select a lane or call its factory."""
    module = sys.modules.get("vllm.v1.worker.workspace")
    manager = vars(module).get("_manager") if module else None
    if manager is None:
        return set()
    data = stored_fields(manager)
    todo = [data.get("_current_workspaces"), data.get("_persistent_resources")]
    seen, storage = set(), set()
    while todo:
        value = todo.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if type(value) is torch.Tensor:
            storage.add((value.device, value.untyped_storage().data_ptr()))
        elif type(value) in (tuple, list):
            todo.extend(value)
        elif type(value) is dict:
            todo.extend(value.values())
        elif "__dataclass_fields__" in vars(type(value)):
            todo.extend(stored_fields(value).values())
    return storage


class Workspaces:
    """No global tensor table. Only Slots keeps the old and new tensor alive."""

    def __init__(self, state, sites, modules, roots, slots):
        import torch
        self.rows, self.evidence = {}, []
        self.specs = {}
        self.device = False
        requests, pending, old, addresses = {}, [], {}, set()
        managed = _manager_storage(torch) if state else set()
        for symbol, row in sorted(state.items()):
            for path in row["owners"]:
                obj, owner, field = _owner(symbol, row, path, sites, modules, torch)
                slot = (id(owner), field)
                if slot in self.rows or (field in owner) != (row["before"] is not None):
                    raise ValueError("ambiguous or stale workspace " + symbol)
                before = _layout(torch, owner, row["before"], type(obj)) if row["before"] else None
                after = _layout(torch, owner, row["after"], type(obj)) if row["after"] else None
                address = None
                if before:
                    value = owner[field]
                    address = before.pointer(torch, value)
                    if (before.device, address) in managed:
                        raise ValueError("scratch belongs to vLLM WorkspaceManager, preserve its allocation")
                    _private_storage(torch, owner, field, value)
                    if (before.device, address) in addresses:
                        raise ValueError("shared workspace storage")
                    addresses.add((before.device, address))
                    old[id(value)] = value, _MISSING, symbol
                if after:
                    device = after.device.type
                    requests[device] = requests.get(device, 0) + after.size
                self.device |= any(x and x.device.type == "npu" for x in (before, after))
                self.rows[slot] = (obj, before, address, after, None)
                self.specs[slot] = row
                pending.append((slot, owner, row, path, symbol))
        # Reject external aliases rather than silently redirecting persistent
        # state. Reserve the total for all layers before allocating any tensor.
        references(old, roots, skip=set(self.rows))
        for device, size in requests.items():
            _reserve(torch, device, size)
        for slot, owner, row, path, symbol in pending:
            obj, before, address, after, _ = self.rows[slot]
            fresh, ptr = _MISSING, None
            if after:
                fresh = after.allocate(torch, row["after"], owner)
                ptr = after.pointer(torch, fresh)
                if (after.device, ptr) in managed:
                    raise ValueError("candidate aliases vLLM WorkspaceManager")
                _private_storage(torch, owner, slot[1], fresh)
                if (after.device, ptr) in addresses:
                    raise ValueError("candidate scratch aliases an existing allocation")
                addresses.add((after.device, ptr))
            slots.add(owner, slot[1], fresh)
            self.rows[slot] = obj, before, address, after, ptr
            self.evidence.append({"symbol": symbol, "owner": path, "operation": row["operation"],
                                  "previous_bytes": before.size if before else 0,
                                  "candidate_bytes": after.size if after else 0,
                                  "device": str((after or before).device), "dtype": str((after or before).dtype),
                                  "itemsize": (after or before).dtype.itemsize,
                                  "shape": list((after or before).shape)})
        if "npu" in requests:
            torch.npu.synchronize()
            _reserve(torch, "npu", 0)

    def valid(self, slots):
        import torch
        try:
            for slot, (obj, before, address, after, ptr) in self.rows.items():
                owner, _, old, fresh = slots.entries[slot]
                spec = self.specs[slot]
                if (_mapping(obj) is not owner or before and before.pointer(torch, old) != address
                        or after and after.pointer(torch, fresh) != ptr
                        or before and _layout(torch, owner, spec["before"], type(obj)) != before
                        or after and _layout(torch, owner, spec["after"], type(obj)) != after):
                    return False
        except (ValueError, KeyError, IndexError, AttributeError, TypeError, RuntimeError):
            return False
        return True

    def check_links(self, slots, roots, *, retiring=False):
        """Reject aliases on live owners at seal and before the first undo write."""
        import torch
        if retiring and self.device:
            torch.npu.synchronize()
        managed = _manager_storage(torch) if self.rows else set()
        for _, before, address, after, ptr in self.rows.values():
            if ((before and (before.device, address) in managed)
                    or (after and (after.device, ptr) in managed)):
                raise ValueError("workspace escaped into vLLM WorkspaceManager")
        escaped = {}
        for slot in self.rows.keys() & slots.written:
            owner, name, _, value = slots.entries[slot]
            if value is not _MISSING:
                _private_storage(torch, owner, name, value)
                escaped[id(value)] = value, _MISSING, name
        references(escaped, roots, skip=set(self.rows), rollback=retiring)

    def retire(self, slots, guards):
        """Drop our references only after graph rollback and the abort/reinstall window."""
        if self.rows.keys() & slots.written:
            raise RuntimeError("cannot retire an active workspace")
        refs = [(ref(slots.entries[k][3]), row[3].size) for k, row in self.rows.items() if row[3]]
        for slot in self.rows:
            guards.maps[0].pop(slot, None)
            del slots.entries[slot]
        left = [n for tensor, n in refs if tensor() is not None]
        return {"measurement": "tensor_weakrefs", "bindings": len(self.rows),
                "candidate_bytes": sum(n for _, n in refs),
                "retained_tensors": len(left), "retained_tensor_bytes": sum(left)}

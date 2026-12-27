"""Experimental, opt-in CANN VMM storage for a local succession of spawned ranks.

The parent owns the physical allocation throughout. A shareable handle travels
on a private pipe to one trusted child. No listener, file, environment variable
or import-time device initialization is involved. This is not a reload policy.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
import re
import threading


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Shard:
    checkpoint: str
    layout: str
    rank: int
    world: int
    device: int

    def __post_init__(self):
        if (not all(type(key) is str and re.fullmatch("[0-9a-f]{64}", key)
                    for key in (self.checkpoint, self.layout))
                or any(type(n) is not int for n in (self.rank, self.world, self.device))
                or not (0 <= self.rank < self.world and self.device >= 0)):
            raise ValueError("invalid model or rank identity")


def _round_up(size, unit):
    return (size + unit - 1) // unit * unit


def _plan(shard, tensors):
    """Assign stable offsets to named, independent, dense ND weights."""
    import torch

    if not isinstance(shard, Shard) or not tensors:
        raise ValueError("missing weight layout")
    offset, entries = 0, {}
    for name, t in sorted(tensors.items()):
        if (type(name) is not str or not name or not isinstance(t, torch.Tensor)
                or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or t.layout != torch.strided or not t.is_contiguous() or t.storage_offset() != 0
                or not t.numel() or not t.ndim or t.is_neg() or t.is_conj()):
            raise ValueError(f"unsupported weight layout for {name}")
        if t.device.type not in ("meta", "cpu"):
            raise ValueError("expected a CPU seed or an independent meta layout")
        nbytes = t.numel() * t.element_size()
        entries[name] = (offset, nbytes, list(t.shape), list(t.stride()), str(t.dtype))
        offset = _round_up(offset + nbytes, 512)
    return entries, offset, _digest((asdict(shard), entries))


def _content(entries, tensors):
    """Verify bytes independently of the file name and checkpoint identity."""
    import torch

    digest = sha256()
    for name in entries:
        t = tensors[name].detach().cpu()
        digest.update(memoryview(t.view(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _rt(name, *args):
    import acl

    result = getattr(acl.rt, name)(*args)
    code = result[-1] if isinstance(result, tuple) else result
    if code != 0:
        raise RuntimeError(f"acl.rt.{name} returned {code}")
    if isinstance(result, tuple):
        return result[0]


def _activate(device):
    import torch
    import torch_npu

    torch.npu.set_device(device)
    torch.npu.synchronize()
    physical = _rt("get_phy_dev_id_by_logic_dev_id", device)
    return _digest((physical, torch.__version__, torch_npu.__version__))


class _Mapping:
    """Never unmap a pointer while a tensor, alias or parameter still uses it."""

    def __init__(self, device, size, handle):
        self.device, self.size, self.handle = device, size, handle
        self.ptr = self.mapped = None
        self.refs = []
        try:
            self.ptr = _rt("reserve_mem_address", size, 0, 0, 0)
            _rt("map_mem", self.ptr, size, 0, handle, 0)
            self.mapped = True
        except BaseException:
            self.close()
            raise

    def views(self, entries, template):
        import torch
        import torch_npu
        from torch.multiprocessing.reductions import StorageWeakRef

        if not self.mapped:
            raise RuntimeError("mapping closed")
        device = torch.device("npu", self.device)
        result = {}
        try:
            for name, (offset, nbytes, shape, stride, _) in entries.items():
                ptr = self.ptr + offset
                meta = dict(nbytes=nbytes, data_ptr=ptr, size=torch.Size(shape), stride=tuple(stride),
                            dtype=template[name].dtype, device=device, storage_offset=0)
                storage = torch_npu._C._construct_storage_from_data_pointer(ptr, device, nbytes)
                self.refs.append(StorageWeakRef(storage))
                value = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(meta, storage)
                if (value.data_ptr() != ptr or value.device != device or value.dtype != meta["dtype"]
                        or value.shape != meta["size"] or value.stride() != meta["stride"]
                        or value.untyped_storage()._cdata != storage._cdata):
                    raise RuntimeError("unexpected NPU mapping")
                result[name] = value
        except BaseException:
            # The traceback owns this frame until close runs. Release partial
            # views here so only real external aliases keep the mapping alive.
            result.clear()
            storage = value = None
            raise
        return result

    def close(self):
        import torch

        if self.mapped:
            torch.npu.set_device(self.device)
            torch.npu.synchronize()
            if any(not ref.expired() for ref in self.refs):
                raise RuntimeError("a tensor still aliases resident storage")
            _rt("unmap_mem", self.ptr)
            self.mapped = False
        if self.ptr is not None:
            _rt("release_mem_address", self.ptr)
            self.ptr = None
        if self.handle is not None:
            _rt("free_physical", self.handle)
            self.handle = None


def _send(pipe, **values):
    pipe.send_bytes(json.dumps(values, separators=(",", ":")).encode())


def _receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("weight attachment handshake")
    value = json.loads(pipe.recv_bytes(1024))
    if not isinstance(value, dict):
        raise ValueError("invalid weight attachment handshake")
    return value


class Resident:
    """One parent, one local rank, one live borrower. Close explicitly after join."""

    def __init__(self, shard, tensors, *, max_bytes):
        entries, used, self.fingerprint = _plan(shard, tensors)
        if (any(t.device.type != "cpu" for t in tensors.values())
                or len({t.data_ptr() for t in tensors.values()}) != len(tensors)):
            raise ValueError("independent CPU weights required")
        if type(max_bytes) is not int or used > max_bytes:
            raise ValueError("resident weight budget")
        self._owner = (os.getpid(), threading.get_ident())
        self.shard = shard
        self.platform = _activate(shard.device)
        prop = {"handleType": 0, "allocationType": 0, "memAttr": 4,
                "location": {"type": 1, "id": shard.device}, "reserve": 0}
        unit = _rt("mem_get_allocation_granularity", prop, 0)
        self.size = _round_up(used, unit)
        if self.size > max_bytes:
            raise ValueError("physical granularity exceeds weight budget")
        self.content = _content(entries, tensors)
        self.entries = entries
        self.worker = None
        self.verified = False
        handle = _rt("malloc_physical", self.size, prop, 0)
        self.mapping = _Mapping(shard.device, self.size, handle)
        try:
            self._seed(entries, tensors)
            self._key = _rt("mem_export_to_shareable_handle", handle, 0, 0)
            self._check()
        except BaseException:
            self.close()
            raise

    def _seed(self, entries, tensors):
        import torch

        self.weights = self.mapping.views(entries, tensors)
        with torch.no_grad():
            for name in entries:
                self.weights[name].copy_(tensors[name])
        torch.npu.synchronize()

    def _owned(self):
        if (os.getpid(), threading.get_ident()) != self._owner:
            raise RuntimeError("only the owning supervisor thread may control a lease")

    def _check(self):
        self.verified = False
        _activate(self.shard.device)
        if self.content != _content(self.entries, self.weights):
            raise RuntimeError("resident weight content changed")
        self.verified = True

    def grant(self, process, pipe, *, timeout=120):
        self._owned()
        if self.worker is not None or not self.verified or not self.mapping.mapped:
            raise RuntimeError("resident allocation not available")
        req = _receive(pipe, timeout)
        pid = req.get("host_pid")
        if (not process.is_alive() or type(pid) is not int or pid <= 0 or req.get("pid") != process.pid
                or req.get("fingerprint") != self.fingerprint or req.get("platform") != self.platform):
            _send(pipe, accepted=False)
            raise ValueError("resident rank, process or layout mismatch")
        _activate(self.shard.device)
        self.worker = process
        self.verified = False
        _rt("mem_set_pid_to_shareable_handle", self._key, [pid])
        _send(pipe, accepted=True, key=self._key, size=self.size, fingerprint=self.fingerprint)

    def reclaim(self):
        self._owned()
        if self.worker is None or self.worker.exitcode is None:
            raise RuntimeError("worker must exit before reclaim")
        self.worker = None
        self._check()

    def close(self):
        self._owned()
        if self.worker is not None and self.worker.exitcode is None:
            raise RuntimeError("worker must exit before close")
        self.verified = False
        self.weights = {}
        self.mapping.close()
        self._key = None


def attach(shard, template, pipe, *, max_bytes, timeout=120):
    """Match a new rank's own layout before requesting a private import handle."""
    entries, used, fingerprint = _plan(shard, template)
    if type(max_bytes) is not int or used > max_bytes:
        raise ValueError("weight budget")
    if any(t.device.type != "meta" for t in template.values()):
        raise ValueError("expected a meta model")
    platform = _activate(shard.device)
    _send(pipe, pid=os.getpid(), host_pid=_rt("device_get_bare_tgid"), fingerprint=fingerprint, platform=platform)
    response = _receive(pipe, timeout)
    size = response.get("size")
    if (response.get("accepted") is not True or response.get("fingerprint") != fingerprint
            or type(size) is not int or not used <= size <= max_bytes):
        raise ValueError("resident attachment refused")
    handle = _rt("mem_import_from_shareable_handle", response["key"], shard.device)
    mapping = _Mapping(shard.device, size, handle)
    try:
        return mapping, mapping.views(entries, template)
    except BaseException:
        mapping.close()
        raise

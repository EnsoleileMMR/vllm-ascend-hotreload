"""Quiescent full-byte audit of named parameters. KV data is mutable by design."""

import hashlib


def _chunks(tensor, max_bytes):
    """Bound temporary buffers even for column-major views."""
    import torch
    if not tensor.numel():
        return
    if tensor.is_contiguous():
        raw = tensor.reshape(-1).view(torch.uint8)
        for part in raw.split(max_bytes):
            yield part.cpu()
    elif tensor.numel() * tensor.element_size() <= max_bytes:
        yield tensor.contiguous().reshape(-1).view(torch.uint8).cpu()
    else:
        axis = next(i for i, n in enumerate(tensor.shape) if n > 1)
        for part in tensor.split((tensor.size(axis) + 1)//2, dim=axis):
            yield from _chunks(part, max_bytes)


def _storage_bytes(storage, buffer):
    """Use bounded D2H copies without interpreting a private NZ storage as ND.

    This runs only under an explicit, quiescent operator audit. The Worker
    synchronizes the device before entry. Neither tensor nor storage is written.
    """
    import acl
    device_to_host = 2  # ACL_MEMCPY_DEVICE_TO_HOST in acl/acl_rt.h
    start = storage.data_ptr()
    size = storage.nbytes()
    if size < 1 or not start or not len(buffer):
        raise ValueError("unavailable NPU parameter storage")
    for offset in range(0, size, len(buffer)):
        n = min(size-offset, len(buffer))
        status = acl.rt.memcpy(buffer.data_ptr(), len(buffer), start + offset, n, device_to_host)
        if status != 0:
            raise RuntimeError(f"incomplete NPU parameter read, ACL status {status}")
        yield buffer[:n]


def weights(model, max_bytes=16*1024**2):
    if max_bytes < 16:
        raise ValueError("chunk size too small")
    digest = hashlib.sha256()
    total = count = 0
    storages = {}
    buffer = None
    for name, p in model.named_parameters():
        fields = (name, tuple(p.shape), str(p.dtype))
        if p.device.type == "npu" and p.numel():
            import torch
            if p.device.index != torch.npu.current_device():
                raise ValueError("parameter is not local to this NPU Worker")
            if buffer is None:
                buffer = torch.empty(max_bytes, dtype=torch.uint8, device="cpu")
            # Preserve aliases and offsets, but never store addresses in a receipt.
            storage = p.untyped_storage()
            key = (p.device.index, storage.data_ptr(), storage.nbytes())
            fresh = key not in storages
            fields += ("storage", storages.setdefault(key, len(storages)), storage.nbytes(),
                       p.storage_offset(), tuple(p.stride()))
            parts = _storage_bytes(storage, buffer) if fresh else ()
        else:
            parts = _chunks(p.detach(), max_bytes)
        header = repr(fields).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        for part in parts:
            digest.update(memoryview(part.numpy()))
            total += part.numel()
        count += 1
    if not total:
        raise ValueError("empty model")
    return dict(parameters=count, bytes=total, sha256=digest.hexdigest())

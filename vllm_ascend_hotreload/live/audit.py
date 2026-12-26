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


def weights(model, max_bytes=16*1024**2):
    if max_bytes < 16:
        raise ValueError("chunk size too small")
    digest = hashlib.sha256()
    total = count = 0
    for name, p in model.named_parameters():
        header = repr((name, tuple(p.shape), str(p.dtype))).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        for part in _chunks(p.detach(), max_bytes):
            digest.update(memoryview(part.numpy()))
            total += part.numel()
        count += 1
    if not total:
        raise ValueError("empty model")
    return dict(parameters=count, bytes=total, sha256=digest.hexdigest())

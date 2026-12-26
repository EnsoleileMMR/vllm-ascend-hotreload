"""Host-side layout checks for the launchers in this package.

Metadata only: no kernel, tensor copy or device sync may run in this path.
Rows are widened to int64 in these kernels, tile axes remain int32.
"""
from math import prod


def axis(size, tile=1):
    if size <= 0 or ((size + tile - 1) // tile) * tile > 2**31 - 1:
        raise ValueError("Triton grid or padded tile exceeds the signed int32 range")


def _window(tensor, count):
    item = tensor.element_size()
    offset = tensor.storage_offset()
    end = (offset + count) * item
    if offset < 0 or count < 0 or end > 2**63 - 1 or end > tensor.untyped_storage().nbytes():
        raise ValueError("Triton offset outside the backing storage")
    start = tensor.data_ptr()
    return tensor.device, start, start + count * item


def matrix(tensor, rows, cols, stride):
    """Return a conservative interval including any row padding."""
    if (
        rows < 0 or cols <= 0 or tensor.shape != (rows, cols)
        or tensor.stride(1) != 1 or tensor.stride(0) != stride
        or stride < cols or stride > 2**63 - 1
    ):
        raise ValueError("incompatible Triton matrix shape or stride")
    return _window(tensor, (rows - 1) * stride + cols if rows else 0)


def flat(tensor, *dims):
    count = prod(dims)
    if count <= 0 or tensor.numel() != count or not tensor.is_contiguous():
        raise ValueError("Triton flat argument is not contiguous or has the wrong size")
    return _window(tensor, count)


def separate(outputs, inputs):
    """Inputs may alias one another, outputs must not alias anything."""
    for index, (device, start, end) in enumerate(outputs):
        for other, left, right in (*inputs, *outputs[:index]):
            if other != device:
                raise ValueError("Triton launch spans multiple devices")
            if left < right and start < right and left < end:
                raise ValueError("Triton output aliases a live buffer")

"""Trial-local storage for CPU integer vectors and NumPy flags on an isolated eager worker."""
from dataclasses import dataclass
import hashlib

LIMIT = 4 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj):
    return object.__getattribute__(obj, "__dict__")


@dataclass
class Slot:
    """Keep every owner alive. A different intermediate owner is also drift."""

    name: str
    owners: tuple
    value: object

    @classmethod
    def bind(cls, root, path):
        owners = []
        item = root
        for key in path.split("."):
            owners.append(item)
            item = fields(item)[key]
        return cls(path, tuple(owners), item)

    def check(self):
        other = Slot.bind(self.owners[0], self.name)
        require(other.value is self.value and all(x is y for x, y in zip(self.owners, other.owners)),
                "trial binding changed: " + self.name)

    def replace(self, value):
        self.check()
        fields(self.owners[-1])[self.name.rsplit(".", 1)[-1]] = value
        self.value = value
        self.check()


def metadata(tensor):
    return (tensor.device, tensor.dtype, tensor.shape, tensor.stride(), tensor.storage_offset(),
            tensor.untyped_storage().nbytes(), tensor.data_ptr(),
            None if tensor.is_inference() else tensor._version)


def _array(a):
    import numpy as np

    require(type(a) is np.ndarray and a.ndim == 1 and a.dtype in (np.dtype(np.int32), np.dtype(np.int64), np.dtype(bool))
            and a.flags.writeable and a.flags.c_contiguous and a.flags.aligned and 0 < a.nbytes <= LIMIT,
            "trial state requires a writable contiguous CPU integer or boolean vector")
    return a.ctypes.data, a.nbytes, a.dtype, a.strides


def _hash(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


class Buffer:
    """One byte range, optionally exposed through paired tensor and NumPy slots."""

    def __init__(self, array, tensor, *, private=False):
        import torch

        self.private = private

        self.array, self.tensor = array, tensor
        self.name = (array or tensor).name
        self.original = self.shadow = None
        if tensor:
            t = tensor.value
            require(type(t) is torch.Tensor and t.device.type == "cpu" and t.dtype in (torch.int32, torch.int64)
                    and t.layout == torch.strided and t.ndim == 1 and t.is_contiguous()
                    and not t.requires_grad and t._base is None and not t.is_shared()
                    and not t.storage_offset() and t.untyped_storage().nbytes() == t.numel() * t.element_size(),
                    "trial state requires a complete private integer tensor")
            self.original, self.meta = t, metadata(t)
        self.data = array.value if array else self.original.numpy()
        self.identity = _array(self.data)
        if not tensor:
            require(self.data.flags.owndata and self.data.base is None, "unknown array owner")
        else:
            require(_array(self.original.numpy()) == self.identity, "CPU views disagree")
            if not self.original.is_inference():
                # The counter cannot be decremented safely. Use a fresh TensorImpl
                # over the same bytes. The original counter must never advance.
                with torch.inference_mode():
                    view = torch.from_numpy(self.data)
                require(view.is_inference() and metadata(view)[:-1] == self.meta[:-1]
                        and view.is_pinned() == self.original.is_pinned(), "incompatible CPU inference view")
                self.shadow = view

    def check(self):
        if self.array:
            self.array.check()
        require(_array(self.data) == self.identity, "trial array range changed")
        if self.tensor:
            self.tensor.check()
            require(metadata(self.original) == self.meta and _array(self.tensor.value.numpy()) == self.identity,
                    "trial tensor metadata or version changed")

    def capture(self):
        self.check()
        self.saved = self.data.copy()
        self.digest = _hash(self.saved)
        return {"field": self.name, "bytes": self.saved.nbytes, "dtype": str(self.data.dtype),
                "version": self.meta[-1] if self.tensor else None, "saved": self.digest,
                "also_captured_at_prepare": self.private}

    def begin(self):
        if self.shadow is not None:
            self.tensor.replace(self.shadow)

    def restore(self, finish):
        import numpy as np

        self.check()
        # Compare bytes: e.g. two different nonzero bytes are both True in NumPy.
        current, prior = self.data.view(np.uint8), self.saved.view(np.uint8)
        changed = not np.array_equal(prior, current)
        if changed:
            np.copyto(current, prior, casting="no")
        if finish and self.shadow is not None:
            self.tensor.replace(self.original)
        self.check()
        require(not finish or not self.tensor or self.tensor.value is self.original, "original owner not restored")
        post = _hash(self.data)
        require(post == self.digest, "trial state restore failed")
        return {"field": self.name, "changed": changed, "post": post,
                "version": metadata(self.original)[-1] if self.tensor else None}

"""Capture only the bounded CPU scratch arrays named by a signed input change."""
from dataclasses import dataclass


def _field(obj, path):
    for name in path.split("."):
        obj = vars(obj)[name]
    return obj


@dataclass
class Mirror:
    owner: object
    spec: dict
    tensor: object
    array: object
    saved: object
    ptr: int

    def valid(self):
        try:
            return (_field(self.owner, self.spec["tensor"]) is self.tensor
                    and self.tensor.data_ptr() == self.ptr and self.tensor.is_contiguous()
                    and self.array.ctypes.data == self.ptr and self.array.flags.writeable
                    and self.array.flags.c_contiguous and self.array.shape == self.saved.shape
                    and self.array.dtype == self.saved.dtype and self.array.shape == tuple(self.tensor.shape)
                    and (not self.spec["array"] or _field(self.owner, self.spec["array"]) is self.array))
        except (AttributeError, KeyError, TypeError, RuntimeError):
            return False

    def restore(self):
        import numpy as np
        if not self.valid():
            raise RuntimeError("CPU mirror ownership changed")
        np.copyto(self.array, self.saved, casting="no")
        if not np.array_equal(self.saved, self.array):
            raise RuntimeError("CPU mirror restoration failed")


def inspect(recipe, sites):
    """Do not resolve properties or create a CPU copy of a device tensor."""
    rows, seen, total = [], set(), 0
    for method in recipe.get("private_methods", {}).values():
        for site in method["receivers"]:
            path = site.rpartition(".")[0]
            callers = [sites.get(path + "." + key.rpartition(".")[2]) for key in method["callers"]]
            if not callers or any(not target or target.in_model or target.owner is not callers[0].owner
                                  for target in callers):
                raise ValueError("missing private caller or changed graph scope")
            owner = callers[0].owner
            for spec in method["views"]:
                import numpy as np
                import torch
                try:
                    tensor = _field(owner, spec["tensor"])
                    if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu" or tensor.ndim != 1
                            or tensor.dtype not in (torch.int32, torch.int64)
                            or not tensor.is_contiguous() or not tensor.numel()):
                        raise ValueError("need a contiguous integer CPU buffer")
                    data = tensor.numpy()
                    array = _field(owner, spec["array"]) if spec["array"] else data
                except (KeyError, AttributeError, TypeError, RuntimeError) as exc:
                    raise ValueError("missing CPU mirror") from exc
                if (type(array) is not np.ndarray or array.dtype != data.dtype or data.shape != array.shape
                        or not array.flags.c_contiguous or not array.flags.writeable
                        or array.ctypes.data != tensor.data_ptr()):
                    raise ValueError("NumPy mirror does not alias the CPU tensor")
                total += data.nbytes
                base = tensor.data_ptr()
                if total > 4 * 1024**2 or any(a < base + data.nbytes and base < b for a, b in seen):
                    raise ValueError("overlapping or oversized CPU mirrors")
                seen.add((base, base + data.nbytes))
                rows.append((path, owner, spec, tensor, array))
    return rows


def capture(recipe, sites):
    backup, evidence = [], []
    for path, owner, spec, tensor, array in inspect(recipe, sites):
        backup.append(Mirror(owner, spec, tensor, array, array.copy(), tensor.data_ptr()))
        evidence.append({"owner": path, **spec, "nbytes": array.nbytes, "dtype": str(array.dtype)})
    return backup, evidence

"""Build a private cold-reference import for the same reviewed device program.

The reference process owns its code for its entire lifetime. Importing its
generated module in an API Server must not create a device context.
"""
import json
from pathlib import Path
from threading import Lock

from . import bundle, extensions, programs


def descriptor(row):
    return {k: v for k, v in row.items() if k != "inputs"}


def stub(row):
    data = json.dumps(descriptor(row), sort_keys=True)
    return ("from vllm_ascend_hotreload.live.cold_program import ColdEntry\n"
            f"globals()[{row['entry']!r}] = ColdEntry(__file__, {data!r})\n").encode()


class ColdEntry:
    def __init__(self, path, data):
        self.path = Path(path).with_suffix(".hrp")
        self.row = json.loads(data)
        self.lock = Lock()
        self.binding = None
        self.registry = programs.Registry()

    def __call__(self, *args, **kwargs):
        if self.binding is None:
            with self.lock:
                if self.binding is None:
                    self._load()
        return self.binding(*args, **kwargs)

    def _load(self):
        row = self.row
        host, binary = bundle.unpack(self.path.read_bytes(), row)
        entry = extensions.load_image(row["module"], extensions.host_digest(row), host,
                                      pybind=row.get("binding") == "ascend-split",
                                      validate=lambda m: extensions.entry_point(m, row, row["entry"]))
        revision = programs.Revision(self.registry)
        try:
            self.binding = revision.bind(extensions.entry_point(entry, row, row["entry"]), row, binary)
        except BaseException:
            self.registry._discard(revision)
            raise


def check(module, row):
    entry = vars(module).get(row["entry"])
    if (type(entry) is not ColdEntry or entry.row != descriptor(row)
            or entry.path != Path(module.__file__).with_suffix(".hrp")):
        raise ValueError("cold device program binding changed")
    return entry

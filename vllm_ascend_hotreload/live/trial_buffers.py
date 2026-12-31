"""Independent, bounded checkpoint spanning both transitions of a managed trial."""
import os

from .trial_storage import Buffer, LIMIT, Slot, fields, metadata, require


class _Empty:
    """Even a zero-width in-place write can advance a tensor's version."""

    def __init__(self, slot):
        import torch

        t = slot.value
        require(type(t) is torch.Tensor and t.layout == torch.strided and t.dtype in (torch.int32, torch.int64)
                and not t.numel()
                and not t.untyped_storage().nbytes() and t._base is None and not t.requires_grad,
                "nonempty or shared device state")
        self.slot, self.name, self.original, self.meta = slot, slot.name, t, metadata(t)
        with torch.inference_mode():
            self.shadow = torch.empty_like(t)
        require(metadata(self.shadow)[:-1] == self.meta[:-1], "empty tensor layout changed")

    def check(self):
        self.slot.check()
        require(metadata(self.original) == self.meta and metadata(self.shadow)[:-1] == self.meta[:-1],
                "empty buffer metadata changed")

    def capture(self):
        return {"field": self.name, "bytes": 0, "version": self.meta[-1], "saved": None}

    def begin(self):
        self.slot.replace(self.shadow)

    def restore(self, finish):
        self.check()
        if finish:
            self.slot.replace(self.original)
        return {"field": self.name, "changed": False, "post": None, "version": self.meta[-1]}


def _profile(root):
    cfg = root.vllm_config
    p = cfg.parallel_config
    require(cfg.model_config.enforce_eager and not cfg.scheduler_config.async_scheduling
            and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) == (1, 1, 1)
            and not cfg.cache_config.enable_prefix_caching and cfg.speculative_config is None
            and not getattr(root, "speculator", None) and not getattr(root, "sync_spec_pp_cpu_counts", False)
            and getattr(root, "pcp_manager", None) is None and getattr(cfg, "kv_transfer_config", None) is None,
            "trial buffers require an isolated synchronous eager worker without producers")


def _resolve(root, path, kind):
    import torch

    slot = Slot.bind(root, path)
    if kind == "zero":
        return _Empty(slot)
    require(kind in ("array", "staged_zero"), "unknown trial effect")
    if type(slot.value) is torch.Tensor:
        return Buffer(None, slot)
    if path.endswith("_np"):
        twin = path[:-3] + "_cpu"
        if twin.rsplit(".", 1)[-1] in fields(slot.owners[-1]):
            return Buffer(slot, Slot.bind(root, twin))
    if path.endswith(".np"):
        # Only the ordinary CPU source is reverted. Never copy over the
        # independently leased pinned UVA pool or its device-visible views.
        obj = slot.owners[-1]
        require(kind == "staged_zero" and type(obj).__module__ == "vllm.v1.worker.gpu.buffer_utils"
                and type(obj).__name__ == "UvaBackedTensor" and type(fields(obj)["pool"]).__name__ == "UvaBufferPool"
                and not fields(obj)["cpu"].is_pinned(), "unrecognized staging protocol")
        return Buffer(slot, Slot.bind(root, path[:-2] + "cpu"))
    return Buffer(slot, None)


def _targets(root, sites, recipe, effects):
    from .mirrors import inspect
    require(not any(kind == "process_rng" for _, kind, _ in effects), "changed process-wide random draw")
    covered = set()
    for path, owner, spec, _, _ in inspect(recipe, sites):
        require(path == "runner" and owner is root, "private CPU mirror belongs to another runner")
        tensor = Slot.bind(root, spec["tensor"])
        name = spec["array"]
        if not name and tensor.name.endswith("_cpu"):
            # A private method can derive its own .numpy() view. Account for
            # the reverse alias retained by the receiver too, when present.
            other = tensor.name[:-4] + "_np"
            if other.split(".")[-1] in fields(tensor.owners[-1]):
                name = other
        # The same signed slot can also be reached by a changed local input
        # in the caller. Keep the private row and its double budget charge.
        covered.add(("array", tensor.name))
        if name:
            covered.add(("array", name))
        yield Buffer(Slot.bind(root, name) if name else None, tensor, private=True)

    for receiver, kind, field in effects:
        site = sites[receiver]
        path = receiver.rpartition(".")[0]
        require(not site.in_model and (path == "runner" or path.startswith("runner.")),
                "trial state outside runner ownership")
        prefix = path.partition(".")[2]
        owner = Slot.bind(root, prefix).value if prefix else root
        require(owner is site.owner, "changed state owner")
        name = prefix + "." + field if prefix else field
        if (kind, name) not in covered:
            covered.add((kind, name))
            yield _resolve(root, name, kind)


def _visible(items):
    """Follow only ordinary built-in containers. Never run a custom iterator."""
    stack, seen, budget = [iter(items)], set(), 16384
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        budget -= 1
        require(budget >= 0, "trial alias scan exceeded its budget")
        if type(item) in (dict, list, tuple, set, frozenset, memoryview):
            if id(item) in seen:
                continue
            seen.add(id(item))
            if type(item) is dict:
                stack.append(iter(item.values()))
                stack.append(iter(item.keys()))
            elif type(item) is memoryview:
                stack.append(iter((item.obj,)))
            else:
                stack.append(iter(item))
        else:
            yield item


def _aliases(rows, buffers):
    """Reject extra aliases in the trusted owner chain. This is not a heap scan."""
    import numpy as np
    import torch

    known, owners, empty = set(), {}, set()
    for row in rows:
        if isinstance(row, _Empty):
            empty.update((id(row.original), id(row.shadow)))
        for slot in ((row.slot,) if isinstance(row, _Empty) else (row.tensor, row.array)):
            if not slot:
                continue
            known.add((id(slot.owners[-1]), slot.name.split(".")[-1]))
            owners.update((id(o), o) for o in slot.owners)
    extra = (item for identity, owner in owners.items() for name, item in fields(owner).items()
             if (identity, name) not in known)
    for item in _visible(extra):
        require(id(item) not in empty, "unexpected empty tensor alias")
        if type(item) is np.ndarray:
            require(not any(np.may_share_memory(item, r.data) for r in buffers), "unexpected array alias")
        elif (type(item) is torch.Tensor and item.device.type == "cpu" and item.layout == torch.strided
              and item.numel()):
            storage = item.untyped_storage()
            p, n = storage.data_ptr(), storage.nbytes()
            require(not any(r.identity[0] < p + n and p < r.identity[0] + r.data.nbytes for r in buffers),
                    "unexpected tensor alias")


class Checkpoint:
    def __init__(self, participant, data):
        self.root = participant.runner
        self.token, self.seq = data["token"], 0
        _profile(self.root)
        require(not participant.tx and participant.epoch == data["epoch"], "stale trial")
        if "resident" in data:
            from .resident_fields import Resident
            self.rows = Resident.get(participant, data["resident"]).rows(self.root)
        else:
            targets = {}
            plan = participant._classify(data["spec"], trial=targets)
            require(not plan.recapture and tuple(plan.levels) == ("L0",), "unsupported trial resources")
            self.rows = list(_targets(self.root, **targets))
        require(self.rows and len({r.name for r in self.rows}) == len(self.rows),
                "missing or duplicate trial fields")
        self.buffers = [r for r in self.rows if isinstance(r, Buffer)]
        # The existing joint update takes its own shorter-lived snapshot at
        # prepare. Charge both copies before allocating the outer checkpoint.
        total = sum(r.data.nbytes * (2 if r.private else 1) for r in self.buffers)
        require(total <= LIMIT, "oversized trial state")
        regions = sorted((r.identity[0], r.identity[0] + r.data.nbytes) for r in self.buffers)
        require(all(left[1] <= right[0] for left, right in zip(regions, regions[1:])), "overlapping trial state")
        self.check(participant)
        self.saved = [row.capture() for row in self.rows]

    def check(self, participant):
        require(participant.runner is self.root, "trial runner changed")
        _profile(self.root)
        for row in self.rows:
            row.check()
        _aliases(self.rows, self.buffers)


def handle(participant, data):
    """Called after device synchronization in Participant._run, under the admission fence."""
    reply = {key: data[key] for key in ("token", "seq", "stage")}
    reply["pid"] = os.getpid()
    state = participant.trial_buffers
    if data["stage"] == "capture":
        require(state is None and data["seq"] == 0, "previous trial checkpoint unresolved")
        try:
            state = Checkpoint(participant, data)
        except (AttributeError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            # No live binding has changed yet. Activation errors below instead
            # propagate as uncertain state and must never reopen admission.
            return dict(reply, refused=str(exc)[:200])
        participant.trial_buffers = state
        for row in state.rows:
            row.begin()
        state.check(participant)
        return dict(reply, fields=state.saved)
    require(state is not None and state.token == data["token"] and type(data["seq"]) is int
            and data["seq"] == state.seq + 1 and type(data.get("finish")) is bool,
            "stale or missing trial checkpoint")
    state.seq += 1
    state.check(participant)
    finish = data["finish"]
    rows = [row.restore(finish) for row in state.rows]
    state.check(participant)
    if finish:
        if data["stage"] == "candidate_final":
            from .resident_fields import Resident
            reply["resident"] = Resident.attach(participant, state.rows)
        participant.trial_buffers = None
    return dict(reply, fields=rows, released=finish)

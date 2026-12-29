"""A published definition can re-open a *new* scratch checkpoint at an idle fence.

Retain field names and weak binding identities only. Never reuse checkpoint
bytes across admission windows. An owner drift cannot authorize a new target.
"""
from dataclasses import dataclass
from uuid import uuid4
from weakref import ref

from .trial_storage import Buffer, Slot, _array, metadata, require


@dataclass(frozen=True, eq=False)
class Binding:
    name: str
    owners: tuple
    value: ref

    @classmethod
    def seal(cls, slot):
        return cls(slot.name, tuple(map(id, slot.owners)), ref(slot.value)) if slot else None

    def bind(self, root):
        slot = Slot.bind(root, self.name)
        require(slot.value is self.value() and tuple(map(id, slot.owners)) == self.owners,
                "published scratch binding changed")
        return slot


def _layout(row):
    if isinstance(row, Buffer):
        return ("buffer", row.identity, metadata(row.original)[:-1] if row.tensor else None)
    return ("zero", metadata(row.original)[:-1])


@dataclass(frozen=True, eq=False)
class Field:
    array: Binding | None
    tensor: Binding | None
    private: bool
    layout: tuple

    @classmethod
    def seal(cls, row):
        if isinstance(row, Buffer):
            return cls(Binding.seal(row.array), Binding.seal(row.tensor), row.private, _layout(row))
        return cls(None, Binding.seal(row.slot), False, _layout(row))

    def open(self, root):
        from .trial_buffers import _Empty
        a = self.array.bind(root) if self.array else None
        t = self.tensor.bind(root) if self.tensor else None
        row = _Empty(t) if self.layout[0] == "zero" else Buffer(a, t, private=self.private)
        require(_layout(row) == self.layout, "published scratch layout changed")
        return row

    def check(self, root):
        """No writes, new views or checkpoint allocation in preflight."""
        if self.array:
            require(_array(self.array.bind(root).value) == self.layout[1], "scratch array changed")
        if self.tensor:
            require(metadata(self.tensor.bind(root).value)[:-1] == self.layout[-1], "scratch tensor changed")


@dataclass(frozen=True, eq=False)
class Resident:
    token: str
    variant: str
    fields: tuple

    @classmethod
    def attach(cls, participant, rows):
        patch = participant.active
        require(patch is not None and not participant.tx and not getattr(patch, "_scratch", None),
                "no new scratch owner")
        guard = cls(uuid4().hex, patch.digest, tuple(Field.seal(r) for r in rows))
        patch._scratch = guard
        return guard.token

    @classmethod
    def get(cls, participant, token):
        patch = participant.active
        guard = getattr(patch, "_scratch", None)
        require(isinstance(guard, cls) and token == guard.token and patch.digest == guard.variant,
                "unconfirmed scratch owner")
        return guard

    def rows(self, root):
        return [field.open(root) for field in self.fields]

    def inspect(self, participant):
        from .trial_buffers import _profile
        try:
            self.get(participant, self.token)
            _profile(participant.runner)
            for field in self.fields:
                field.check(participant.runner)
            return self.token
        except (AttributeError, ValueError, KeyError, RuntimeError, TypeError):
            return "DRIFTED"

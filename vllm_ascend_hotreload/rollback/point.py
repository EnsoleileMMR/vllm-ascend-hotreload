"""Identity, availability and rotation of one executable V3 recovery point.

A staged point is only a proposal. The transaction adapter publishes it after
durable acknowledgement. An abort or failed reverse leaves the old point intact.
"""
from uuid import uuid4

from ..contracts.messages import require
from ..contracts.wire import digest


class IntegrityError(RuntimeError):
    """Cannot prove what is installed. The transaction owner must fail closed."""


def validate(point, *, publication, version, revision, lineage, spec, receipt):
    if (point is None) != (publication is None):
        raise IntegrityError("missing or unexpected recovery point")
    if point is None:
        return
    parent = lineage[-2] if len(lineage) > 1 else "base"
    if not (isinstance(point, dict) and point.get("point_id")
            and point.get("publication_id") == publication and point.get("version") == version
            and point.get("revision") == revision and point.get("spec") == spec
            and point.get("parent_id") == parent and isinstance(receipt, (tuple, list)) and len(receipt) == 3
            and receipt[1] == 200 and isinstance(receipt[2], dict) and receipt[2].get("request_id") == publication
            and receipt[2].get("code") == "COMMITTED" and receipt[2].get("point_digest") == digest(point)):
        raise IntegrityError("recovery identity changed")


def describe(point, *, version, revision, gate_open, pending, isolated, consumed, detail=False):
    data = {key: point.get(key) if point else None for key in ("point_id", "parent_id", "publication_id")}
    if detail and point:
        data.update(spec=point["spec"], recapture=point["recapture"], participants=point["participants"])
    return dict(**data, depth=int(point is not None), available=bool(point and gate_open and not isolated
                and not pending), history_policy="single", consumed=bool(consumed),
                published=version, revision=revision, gate_open=gate_open, isolated=bool(isolated))


def stage(*, publication, version, revision, spec, recapture, parent, plan_id, participants, runtime,
          reference_parent=None):
    point = dict(publication_id=publication, point_id=uuid4().hex, version=version, spec=spec,
                 revision=revision, recapture=recapture, parent_id=parent, plan_id=plan_id,
                 participants=participants, runtime=runtime)
    if reference_parent:
        point["reference_parent"] = reference_parent
    return point


def consumed_link(point, *, protected, recapture):
    """Only value fingerprints survive consumption. They cannot undo a second time."""
    if protected or not point.get("reference_parent"):
        return None
    return dict(subject=point["reference_parent"], before=digest(point["participants"]),
                publication_id=point["publication_id"], recapture=recapture)


def inverse(point, checked, request):
    """Recheck identity before spending a capture ticket. Use only the saved inverse."""
    require(checked["available"] and point and checked["point_id"] == point["point_id"]
            and checked["publication_id"] == point["publication_id"]
            and checked["parent_id"] == point["parent_id"], "recovery point changed", "STALE_PARENT")
    return dict(request, spec=point["spec"], plan_id=point["plan_id"], runtime=point["runtime"])

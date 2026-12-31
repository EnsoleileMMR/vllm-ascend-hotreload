"""One signed edit scoped to an explicit set of distinct model receivers."""

from hashlib import sha256
import re

# A whole-source revision can touch several methods on every layer. This
# budget is distinct from the legacy model_group/HTTP command below. The
# signed Python package has its own final, exact byte check.
MAX_DEFINITION_RECEIVERS = 1024
MAX_DEFINITION_BYTES = 96 * 1024


def receiver_budget(paths):
    """Size of the newline-delimited ASCII labels covered by the site digest."""
    return (len(paths) <= MAX_DEFINITION_RECEIVERS
            and sum(map(len, paths)) + len(paths) - 1 <= MAX_DEFINITION_BYTES)


def family_site(targets):
    """Bind the approval to exact paths. A subset needs its own authorization."""
    if (type(targets) is not list or not 2 <= len(targets) <= 128
            or not all(type(s) is str and len(s) <= 512
                       and re.fullmatch(r"model\.(?:[A-Za-z0-9_]+\.)*forward", s) for s in targets)
            or targets != sorted(set(targets))):
        raise ValueError("expected 2–128 unique sorted model forward sites")
    body = "\n".join(targets).encode("ascii")
    if len(body) > 8 * 1024:
        raise ValueError("target paths exceed 8 KiB")
    return "model_group." + sha256(body).hexdigest()


def definition_path(path):
    """Only a label, never a sequence of attributes to evaluate on a Worker."""
    if (type(path) is not str or not 1 <= len(path) <= 512 or not path.isascii()
            or not re.fullmatch(r"(?:model|runner|worker|engine\.scheduler)\.(?:[A-Za-z0-9_]+\.)*[A-Za-z_]\w*", path)):
        return False
    fields = path.split(".")
    return (all(not part.startswith("__") for part in fields[:-1])
            and (fields[-1] == "__call__" or not fields[-1].startswith("__")))


def local_targets(targets, engine):
    return tuple(key for key in targets if key.startswith("engine.scheduler.") == engine)


def source_owner(spec):
    targets = spec.get("targets", ())
    if not local_targets(targets, True):
        return "worker"
    return "mixed" if local_targets(targets, False) else "engine"


def evidence_groups(plan):
    """Expected process counts and receiver counts for each role in a receipt."""
    owner = (plan.get("source") or {}).get("owner", "worker")
    targets = plan["spec"].get("targets") or [plan["spec"].get("site")]
    total = len(plan["modify"])
    if owner != "mixed":
        return {"engines" if owner == "engine" else "workers": (total, len(targets))}
    cores = sum(key.split(":")[0] == "engine" for key in plan["modify"])
    return {"engines": (cores, len(local_targets(targets, True))),
            "workers": (total - cores, len(local_targets(targets, False)))}


def matches_owner(plan, row, core, *, restored=False):
    """Check process identity independently of the digest shared by both roles."""
    source = plan.get("source") or {}
    if source.get("owner") != "mixed":
        return True
    role = "engine" if core else "worker"
    if (row.get("role") != role or type(row.get("epoch")) is not int or row["epoch"] <= 0
            or type(row.get("pid")) is not int or row["pid"] <= 0):
        return False
    for method in source["definitions"]:
        pids = [p["pid"] for p in method["processes"]
                if p["role"] == role and p["dp" if core else "rank"] == row["rank"]]
        if pids != [row["pid"]]:
            return False
    paths = (sorted(key for keys in source.get("parent_receivers", []) for key in keys)
             if restored else plan["spec"]["targets"])
    return row.get("receivers") == list(local_targets(paths, core))


def definition_site(targets, snapshot, pin=None):
    """Bind one or more complete Worker definitions to the entire source snapshot."""
    if (type(snapshot) is not str or not re.fullmatch("[0-9a-f]{64}", snapshot)
            or type(targets) is not list or not 1 <= len(targets) <= MAX_DEFINITION_RECEIVERS
            or not all(definition_path(s) for s in targets)
            or targets != sorted(set(targets))):
        raise ValueError("expected distinct live sites for a frozen revision")
    if not receiver_budget(targets):
        raise ValueError("complete receiver paths exceed the signed inventory budget")
    body = "\n".join(targets).encode("ascii")
    if pin is not None and (type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin)):
        raise ValueError("invalid cold target pin")
    site = "definitions." + snapshot + "." + sha256(body).hexdigest()
    return site + "." + pin if pin else site


def validate_family(spec):
    if (set(spec) != {"kind", "site", "variant", "targets"} or spec["kind"] != "python"
            or type(spec["variant"]) is not str or not re.fullmatch("[0-9a-f]{64}", spec["variant"])
            or type(spec["site"]) is not str):
        raise ValueError("expected a signed Python change scoped to the complete receiver set")
    site = spec["site"]
    if site.startswith("definitions."):
        parts = site.split(".")
        expected = definition_site(spec["targets"], parts[1], parts[3] if len(parts) == 4 else None)
        if len(parts) != 3 and source_owner(spec) != "worker":
            raise ValueError("cold Worker receipts cannot authorize scheduler changes")
    else:
        expected = family_site(spec["targets"])
    if site != expected:
        raise ValueError("inconsistent receiver set")


class FamilyBinding:
    """A single participant stage installs every receiver before any capture starts."""

    def __init__(self, plan, members):
        self.site = plan.site
        self.digest = self.variant = plan.variant
        self.members = tuple(members)
        if (tuple(m.site for m in self.members) != plan.targets
                or len({id(m.target.owner) for m in self.members}) != len(self.members)
                or not all(m.digest == self.digest for m in self.members)):
            raise ValueError("inconsistent model receiver set")

    @property
    def installed(self):
        return all(m.installed for m in self.members)

    @property
    def calls(self):
        return sum(m.calls for m in self.members)

    @property
    def capture_vector(self):
        return tuple(m.capture_calls for m in self.members)

    @property
    def capture_calls(self):
        return sum(self.capture_vector)

    def install(self):
        if self.installed:
            raise RuntimeError("model group already installed")
        # Worker.abort calls restore after an interrupted install. Restoring a
        # failed undo may also require reinstalling only some of the members.
        for member in self.members:
            if not member.installed:
                member.install()
            elif not member.stats()["current"]:
                raise RuntimeError("model group member drifted")

    def restore(self):
        for member in reversed(self.members):
            member.restore()

    @property
    def sealed(self):
        return all(m.sealed for m in self.members)

    def observe(self, enable):
        for member in self.members:
            member.observe(enable)

    def seal(self):
        self.observe(False)

    def stats(self):
        rows = [member.stats() for member in self.members]
        return {
            "calls": self.calls, "installed": self.installed, "errors": sum(r["errors"] for r in rows),
            "sealed": self.sealed,
            "capture_calls": self.capture_calls if all(r["capture_calls"] is not None for r in rows) else None,
            "current": all(r["current"] for r in rows),
            "member_calls": [r["calls"] for r in rows],
            "member_captures": [r["capture_calls"] for r in rows],
        }

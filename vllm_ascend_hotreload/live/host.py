"""L0 operations owned by AsyncLLM in the single API process."""

import time

from . import packages
from .plan import classify
from .sites import Target, python_binding


SITES = (
    "api.input_processor.process_inputs",
    "api.input_processor.assign_request_id",
    "api.output_processor.add_request",
    "api.output_processor.process_outputs",
)


def discover(client):
    sites = {}
    for site in SITES:
        _, scope, method = site.split(".")
        owner = getattr(client, scope, None)
        if callable(getattr(owner, method, None)):
            sites[site] = Target(owner, method, False)
    return sites


def status(c):
    from .transaction import Uncertain
    patch = c.host
    if patch is None:
        return None
    stats = patch.stats()
    actual = discover(c.client).get(patch.site)
    if not stats["current"] or actual is None or actual.owner is not patch.target.owner:
        raise Uncertain("API processor or binding drift")
    return dict(site=patch.site, variant=patch.variant, digest=patch.digest, stats=stats)


def plan(c, spec):
    from .transaction import Refused
    site, variant = spec["site"], spec["variant"]
    if spec["kind"] != "python" or site not in discover(c.client):
        raise Refused("unavailable API call site")
    if variant != "observe":
        try:
            packages.approved.resolve("python", site, variant)
        except ValueError as exc:
            raise Refused("API candidate is not approved") from exc
    return classify("python", site, variant, in_model=False, graphs=False).to_dict()


async def change(c, spec, undo, out):
    from .transaction import Refused, Uncertain, ranks, verify, _healthy, _same, _require, _graph_scope, _golden
    workers = await ranks(c, "status")
    _healthy(c, workers)
    _graph_scope(c, workers)
    shapes = workers[0]["graph"]["shapes"]
    _require(not shapes or max(shapes) <= min(16, c.scheduler_state["max_num_active_reqs"]),
             "cannot verify the configured capture shapes")
    site, variant = spec["site"], spec["variant"]
    if undo:
        current = status(c)
        if current is None or (current["site"], current["variant"]) != (site, variant):
            raise Uncertain("wrong host rollback target")
        patch = c.host
    else:
        if status(c) is not None:
            raise Uncertain("another API binding is active")
        target = discover(c.client)[site]
        try:
            patch = (python_binding(target, site, variant) if variant == "observe" else
                     packages.build("python", site, variant, target))
        except ValueError as exc:
            raise Refused("unable to prepare approved API code") from exc
    out["plan"] = classify("python", site, variant, in_model=False, graphs=False).to_dict()
    rid = out["request_id"]
    t = time.perf_counter()
    try:
        out["before"] = base = await verify(c, shapes)
    except Refused as exc:
        raise Uncertain("API baseline probe failed") from exc
    expected = _golden(c, base, undo, out)
    out["timings"]["baseline"] = time.perf_counter()-t
    c.journal.record("prepared", rid, digest=patch.digest, owner="api")
    calls = patch.calls
    patch.restore() if undo else patch.install()
    c.host = None if undo else patch
    try:
        t = time.perf_counter()
        out["after"] = trial = await verify(c, shapes)
        out["timings"]["verify"] = time.perf_counter()-t
        _require(_same(expected, trial), "API candidate changes reference answers")
        _require(undo or patch.calls > calls, "API candidate not reached")
    except Refused as exc:
        c.journal.record("abort", rid, owner="api")
        patch.install() if undo else patch.restore()
        c.host = patch if undo else None
        try:
            out["restored"] = await verify(c, shapes)
            if not _same(expected, out["restored"]):
                raise Uncertain("API restoration drift")
        except Refused as failure:
            raise Uncertain("API restoration failed") from failure
        raise exc
    out["host"] = status(c)
    out["workers"] = after = await ranks(c, "status")
    _healthy(c, after)
    if any(a["graph"]["rebuilds"] != b["graph"]["rebuilds"] for a, b in zip(workers, after)):
        raise Uncertain("unexpected graph rebuild for API change")
    c.journal.record("commit", rid, owner="api", digest="base" if undo else patch.digest,
                     output=trial["output"], logits=trial["logits"])

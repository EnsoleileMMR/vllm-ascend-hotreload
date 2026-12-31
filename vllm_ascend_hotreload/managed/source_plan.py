"""Bind immutable source edits to verified receivers before signing a batch."""

import asyncio
from dataclasses import dataclass
from itertools import groupby

from .planner import Rejected


@dataclass(frozen=True)
class _ForwardGroup:
    """One signed receiver map for multiple forward definitions in one capture."""

    body: bytes
    kind = "python"

    def payload(self, site):
        return self.body


def _model_groups(selected):
    from ..live.family import family_site

    def model(item):
        edit, site, targets = item
        return edit.kind == "python" and (targets is not None or site.startswith("model."))

    # Preserve the user's order relative to non-model steps. Only full receiver
    # sets selected via --all-matches are eligible for this transformation.
    for in_model, items in groupby(selected, key=model):
        run = list(items)
        if not in_model or len(run) == 1:
            yield from run
            continue
        targets = sorted(key for _, site, paths in run for key in (paths or [site]))
        try:
            group = family_site(targets)
        except ValueError as exc:
            raise Rejected("INVALID_SCOPE", str(exc)) from exc
        mapping = [
            f"    ({tuple(paths or [site])!r}, method_factory({edit.identity()!r}, {edit.source!r})),"
            for edit, site, paths in run
        ]
        payload = "\n".join([
            "from vllm_ascend_hotreload.managed.source import method_factory",
            "__rsi_methods__ = (", *mapping, ")",
            "def replace(original, *args, **kwargs):",
            "    raise RuntimeError('forward group requires a verified receiver map')", "",
        ]).encode()
        if len(payload) > 256 * 1024:
            raise Rejected("INVALID_SCOPE", "combined forward package exceeds 256 KiB")
        yield _ForwardGroup(payload), group, targets


async def resolve(workspace, msg, revision, lookup):
    if workspace is None:
        raise Rejected("WORKSPACE_NOT_ENROLLED", "start with --workspace CHECKOUT to trust code edits")
    if "files" in msg or "file" in msg:
        paths = msg["files"] if "files" in msg else [msg["file"]]
        edits, excluded = await asyncio.to_thread(workspace.scan_many, msg["worktree"], paths)
        if not edits:
            return {"code": "NOOP", "revision": revision, "selected_file": paths[0]}
        if len(edits) > 1 and "site" in msg:
            raise Rejected("INVALID_SCOPE", "--site cannot select a subset of changed definitions")
    else:
        edit = await asyncio.to_thread(workspace.scan, msg["worktree"])
        if edit is None:
            return {"code": "NOOP", "revision": revision}
        edits, excluded = [edit], 0

    return await bind_edits(workspace, msg, edits, excluded, lookup)


async def bind_edits(workspace, msg, edits, excluded, lookup, *, whole_triton=False):
    """Bind exactly the bytes already checked by the caller, without rescanning the checkout."""
    selected, seen, owners = [], set(), []
    model_scope = False
    for edit in edits:
        result = await lookup({"identity": edit.identity(), "checkout": str(workspace.root)})
        if result["code"] != "OK":
            return {**result, "source": edit.summary()}
        matches = result["matches"]
        if whole_triton:
            # A catalog entry is a shortcut only when it uniquely represents
            # the complete change. Choose the joint linker *before* granting
            # a direct replacement for a multi-branch launcher.
            from ..triton_variants import catalog
            family = catalog().get(matches[0]) if len(matches) == 1 else None
            if len(matches) != 1 or (family and family.module == edit.module and len(family.kernels) > 1):
                return None
        if not matches:
            failure = {"code": "NO_LIVE_TARGET", "source": edit.summary(),
                       "reason": "no eligible live method matched the baseline in a separate installation"}
            if result.get("diagnostics"):
                failure["diagnostics"] = result["diagnostics"]
            return failure
        targets = None
        if msg.get("all_matches") and edit.kind == "python" and all(s.startswith("model.") for s in matches):
            from ..live.family import family_site
            model_scope = True
            if len(matches) == 1:
                site = matches[0]
            else:
                targets = sorted(matches)
                try:
                    site = family_site(targets)
                except ValueError as exc:
                    raise Rejected("INVALID_SCOPE", str(exc)) from exc
        elif "site" in msg:
            site = msg["site"]
            if site not in matches:
                raise Rejected("OWNER_MISMATCH", "selected site does not match the source edit")
        elif len(matches) != 1:
            return {"code": "AMBIGUOUS_OWNER", "matches": matches[:100], "count": len(matches),
                    "source": edit.summary()}
        else:
            site = matches[0]
        paths = targets or [site]
        if seen.intersection(paths):
            raise Rejected("OVERLAPPING_TARGETS", "multiple definitions resolve to the same live receiver")
        seen.update(paths)
        selected.append((edit, site, targets))
        owners.append({**edit.summary(), "base_commit": workspace.base, "matched_sites": len(matches)})
    if msg.get("all_matches") and not model_scope:
        raise Rejected("INVALID_SCOPE", "only model forward receivers support --all-matches")
    if model_scope:
        selected = list(_model_groups(selected))

    # Do not issue any grant until the entire selection and owner set is known.
    changes = []
    for edit, site, targets in selected:
        change = {"kind": edit.kind, "site": site, "variant": workspace.publish(edit, site)}
        if targets is not None:
            change["targets"] = targets
        changes.append(change)
    if len(owners) == 1:
        return {"code": "OK", "spec": changes[0], "source": owners[0]}
    source = {"scope": "selected_files", "files": owners,
              "paths": list(dict.fromkeys(edit.path for edit in edits)), "definitions": len(edits),
              "base_commit": workspace.base, "excluded_files": excluded}
    spec = changes[0] if len(changes) == 1 else {"kind": "batch", "changes": changes}
    return {"code": "OK", "spec": spec, "source": source}

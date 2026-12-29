"""Check concrete Worker, graph, argument and parent evidence, independent of HTTP status."""

from collections import Counter

from ..a5_recovery import restored
from .policy import CFG, check, hash_json
from vllm_ascend_hotreload.verifier import application


def program_key(n):
    return CFG["key_base"] + n


def candidate_text(n):
    # Every update executes the same map construction and lookup, with a unique
    # real key. The selected value is the unchanged tensor (no tensor operation).
    number = program_key(n)
    return f"        selected = {{{number}: output}}\n        return selected[{number}]"


def _observation(events, phase, expected, *, failed=False):
    name = "recover_close" if failed else "collect"
    observed = [i for i in events if i.get("action") == name and i["phase"] == phase]
    check(len(observed) == 1, "wrong number of evidence collections")
    spans = observed[0]["local_spans"]
    check(len(spans) == CFG["tp"], "incomplete local observations")
    samples = []
    for span in spans:
        actual = span.get("argument_shapes")
        check(actual and len(actual) <= 48, "missing temporary entry evidence")
        keys = span["return_keys"]
        if expected:
            check(
                len(keys) == len(actual) and set(keys) == {program_key(expected)},
                "expected dictionary did not select the returned object",
            )
        else:
            check(not keys, "candidate lookup still executed on V0")
        for a in actual:
            keys = [k for k in a["integer_constants"] if CFG["key_base"] < k < CFG["key_base"] + 10000]
            check(keys == ([program_key(expected)] if expected else []), "a different key executed")
            check(
                a["function"].endswith("forward")
                and a["arguments"]
                and any(isinstance(v, dict) and "shape" in v for v in a["arguments"].values()),
                "missing actual model inputs",
            )
        samples.append(len(actual))
    return samples


def _observed_workers(workers, graph, versions, generation, *, recovery=False):
    check([w["rank"] for w in workers] == [0, 1], "unaccounted rank")
    for w in workers:
        check(w["ok"] and not w["probe_active"] and w["lineage"] == versions, "stale lineage or unclosed observer")
        check(w["stage"] == "clean", "participant not clean")
        if not versions:
            check(w["active"] is None, "initial model not restored")
        else:
            s = w["active"]["stats"]
            check(
                w["active"]["digest"] == versions[-1]
                and s["installed"]
                and s["current"]
                and s["sealed"]
                and not s["errors"]
                and not s["probes"]
                and s["calls"] > 0,
                "missing execution or dirty binding",
            )
        g = w["graph"]
        check(
            g["rebuilds"] == generation and g["ready"] and g["shapes"] == (CFG["shapes"] if graph else []),
            "wrong graph generation",
        )
        if graph:
            keys = {str(n) for n in CFG["shapes"]}
            check(
                set(g["descriptors"]) == set(g["replays"]) == keys
                and g["replays"] == g["terminal_replays"]
                and min(g["replays"].values()) > 0,
                "not all rebuilt graphs were replayed",
            )
            if not recovery:
                check(set(w["recordings"]) == keys and min(w["recordings"].values()) > 0, "graph capture gaps")


def transition(reply, action, n, mode, rid, session, revision, chain, generation, published=None):
    e = reply["evidence"]
    testing = action == "try"
    undo = action == "rollback"
    expected = {"try": "TRIAL_RESTORED", "publish": "COMMITTED", "rollback": "ROLLED_BACK"}[action]
    check(
        not reply.get("replayed")
        and reply["code"] == expected
        and reply["request_id"] == rid == e["request_id"]
        and (reply.get("session") == session or undo and "session" not in reply)
        and reply["base_revision"] == revision
        and reply["revision"] == revision + int(not testing)
        and "benchmark" not in e
        and 0 < e["admission_closed_ns"] <= reply["controller_ns"],
        "action identity",
    )
    graph = mode == "graph"
    if undo:
        check(
            published
            and e["target_request_id"] == published["request_id"]
            and reply["restored_revision"] == published["base_revision"]
            and application.reverses(e, published["evidence"]),
            "not undoing the current child",
        )
        plan = published["plan"]
        check(chain[-1] == plan["spec"]["variant"] and len(chain) == min(2, n), "wrong published layer")
        current = chain[:-1]
    else:
        plan = reply["plan"]
        source = plan["source"]
        check(
            source["strategy"] == "swap_definition"
            and source.get("parent_lineage", []) == chain
            and plan["spec"]["targets"] == [CFG["target"]]
            and plan["runtime"]["recapture"] is graph,
            "not the intended Python update",
        )
        (file,) = source["files"]
        check(file["base"] != file["target"] and plan["spec"]["variant"] not in chain, "NOOP or stale edit")
        current = chain + [plan["spec"]["variant"]]
    check(application.confirm(e, trial=testing, contract=plan["verification"]), "LIGHT receipt failed audit")
    events = e["tx_profile"]["events"]
    sides = [e, e["restoration"]] if testing else [e]
    for index, side in enumerate(sides):
        v = side["verification"]
        check(
            v["mode"] == "LIGHT"
            and v["status"] == "PASS"
            and v["clean"]
            and side["before"] == side["after"] == e["before"]
            and "logits" not in side["after"],
            "sample or verification mismatch",
        )
        if graph:
            generation += 1
        _observed_workers(side["workers"], graph, chain if index else current, generation)
        step = "restore" if undo or index else "candidate"
        marker = (n - 1 if undo else revision) if step == "restore" else n
        _observation(events, step, marker)
    if testing:
        check(
            reply["baseline_restored"]
            and e["baseline_restored"]
            and e["restoration"]["before_source"] == "verified_trial",
            "trial did not restore parent",
        )
        current = chain
    if undo:
        check(e["before_source"] == "pinned_parent", "rollback lost the original oracle")
    if not testing and not undo and chain:
        from vllm_ascend_hotreload.live.definition_history import check_retirement

        check_retirement(e, current, ["worker"])
    return current[-2:], generation, hash_json(e["after"]["ids"])


def fault_proof(reply, mode, rid, session, revision, versions, generation):
    e = restored(reply)
    check(
        not reply.get("replayed")
        and reply["request_id"] == rid
        and e["request_id"] == rid
        and reply.get("session", session) == session
        and reply["revision"] == reply["base_revision"] == revision
        and e["outcome"] == "ACCURACY_FAILED"
        and e["after"] != e["before"] == e["restored"]
        and e["verification"]["clean"],
        "wrong negative test",
    )
    graph = mode == "graph"
    generation += 2 * int(graph)
    _observed_workers(e["recovered_participants"]["worker"], graph, versions, generation, recovery=True)
    _observation(e["tx_profile"]["events"], "candidate", revision, failed=True)
    return generation


def counters(events):
    count = Counter()
    for event in events:
        if event.get("kind") == "wave":
            count["waves"] += 1
        if event.get("action") == "rebuild":
            for spans in event.get("local_spans", []):
                count["full_gc"] += int(spans.get("full_gc", False))
        for spans in event.get("local_spans", []):
            for item in spans.get("compiler_events", []):
                count["disk_hits" if item["hit"] else "compiles"] += 1
    return dict(count)

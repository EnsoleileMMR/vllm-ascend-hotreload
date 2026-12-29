"""Admission and deterministic end-to-end checks across a closed mutation gate."""

import asyncio
import time

from .. import a5_matrix as lab
from ..verify_traffic import query
from .policy import CFG, check, save
from .sensors import admission
from vllm_ascend_hotreload.managed.cli import request


def evaluate(data, operation, session, revision):
    first = admission(data["start"], session, revision)
    last = admission(data["end"], session, revision + int(operation == "rollback"))
    for point in ("receiving", "closed", "waiting"):
        row = data[point]
        check(
            row["instance"] == first["instance"] == last["instance"] and row["pid"] == first["pid"] == last["pid"],
            "different API instances",
        )
    check(
        data["receiving"]["requests"] > 0
        and data["closed"]["requests"] >= 1
        and not data["closed"]["admission"]["open"]
        and not data["waiting"]["admission"]["open"]
        and data["waiting"]["admission"]["waiting"] > 0,
        "missing in-flight or queued request",
    )
    check(last["admission"]["held"] == first["admission"]["held"] + 1, "arrival was not held exactly once")
    check(data["inflight"]["choice"] == data["long_reference"]["choice"], "in-flight parent output differed")
    check(
        data["queued"]["choice"] == data["short_reference"]["choice"] == data["short_again"]["choice"],
        "queued inference changed tokens or log probabilities",
    )
    response = data["reply"]
    check(
        response["code"] == ("REJECTED" if operation == "apply" else "ROLLED_BACK")
        and response["evidence"]["instance"] == first["instance"],
        "unexpected traffic outcome",
    )
    if operation == "apply":
        check(
            first["rollback_target"] == last["rollback_target"] and first["publications"] == last["publications"],
            "failed mutation consumed rollback rights",
        )
    else:
        check(first["rollback_target"] and not last["rollback_target"], "rollback right was not consumed")
    return dict(
        inflight=len(data["inflight"]["choice"]["token_ids"]),
        queued=len(data["queued"]["choice"]["token_ids"]),
        status="PASS",
    )


async def execute(folder, mode, operation, rid, session, revision):
    count = CFG["http"][mode]
    short = CFG["http"]["queued"]
    data = {"start": await request(lab.EDITOR, "status")}
    current = admission(data["start"], session, revision)
    check(current["requests"] == 0, "other requests running")
    data["long_reference"] = await asyncio.to_thread(query, count)
    data["short_reference"] = await asyncio.to_thread(query, short)

    async def until(condition):
        end = time.monotonic() + 60
        while time.monotonic() < end:
            response = await request(lab.EDITOR, "status")
            check(response["session"] == session, "service restarted")
            row = response["frontends"][0]
            if condition(row):
                return row
            await asyncio.sleep(0.035)
        raise ValueError("expected admission transition did not occur")

    tasks = {}
    options = dict(session=session, expected_revision=revision, on_busy="drain", request_id=rid)
    if operation == "apply":
        options.update(worktree=str(lab.WORKSPACE), auto_resolve=True)
    check(operation in ("apply", "rollback"), "invalid admission test")
    try:
        tasks["inflight"] = asyncio.create_task(asyncio.to_thread(query, count))
        data["receiving"] = await until(lambda r: r["requests"] > 0)
        tasks["reply"] = asyncio.create_task(request(lab.EDITOR, operation, **options))
        data["closed"] = await until(lambda r: not r["admission"]["open"])
        tasks["queued"] = asyncio.create_task(asyncio.to_thread(query, short))
        data["waiting"] = await until(lambda r: r["admission"]["waiting"] > 0)
        data.update(dict(zip(tasks, await asyncio.gather(*tasks.values()))))
        data["end"] = await request(lab.EDITOR, "status")
        data["short_again"] = await asyncio.to_thread(query, short)
        data["outcome"] = evaluate(data, operation, session, revision)
        check(data["outcome"]["inflight"] == count and data["outcome"]["queued"] == short, "wrong inference lengths")
    finally:
        for name, result in zip(tasks, await asyncio.gather(*tasks.values(), return_exceptions=True)):
            data[name] = str(result) if isinstance(result, BaseException) else result
        save(folder / "traffic.json", data)
    return data["reply"]

"""Fault fixture for one explicitly enrolled, disposable TEST server.

Copied under an isolated test-only PYTHONPATH by a5_recovery. There are no
test triggers in the live package. This fixture never modifies the installation.
Only the test server reads the fault selector, exclusively during control RPCs.
"""
import json
import os
from pathlib import Path


def enroll():
    here = Path(__file__).resolve().parent
    if (os.environ.get("HR_A5_DISPOSABLE_FAULT_DIR") != str(here) or
            not here.is_relative_to(Path("/verify/runs")) or here.name != "test-hooks"):
        return
    from vllm_ascend_hotreload.live import worker as impl
    original = impl.Participant.run

    def record(data, point, **values):
        with (here / "observed.jsonl").open("a") as stream:
            stream.write(json.dumps({"tx": data["tx"], "point": point, "pid": os.getpid(),
                                     "rank": 1, **values}, allow_nan=False) + "\n")

    def altered(self, action, data):
        result = original(self, action, data)
        if action == "status" and self.stage != "built":
            return result
        if self.worker.rank != 1 or action not in (
                "prepare", "install", "rebuild", "status", "collect", "recover_close", "commit"):
            return result
        control = here / "selection"
        active = control.read_text().strip() if control.is_file() else "none"
        if active == "first-miss" and action == "status" and not self.collected and self.pending:
            # Model one missed first-call observation. Drop it on the Worker
            # too, so only a real additional execution can provide evidence.
            member, = self.pending.members
            if member.site != "runner.sample_tokens" or member.calls != 1:
                raise ValueError("unexpected first-call fixture")
            record({"tx":self.tx}, active, actual=member.calls)
            member.calls = 0
            result["active"]["stats"].update(calls=0, member_calls=[0])
        if active == "tile" and action == "prepare" and not data["undo"]:
            # Both values are supported by the reviewed recipe and use the
            # same ABI. Change the actual invocation, leaving expected=4096.
            if data["spec"]["site"] != "sample.token_ranks":
                raise RuntimeError("unsafe tile fixture")
            function = self.pending._launchers["_ranks_kernel"].target.invoke
            cells = dict(zip(function.__code__.co_freevars, function.__closure__))
            if cells["tile"].cell_contents != 4096 or function.expected != {"TILE":4096}:
                raise RuntimeError("unrecognized rank specialization")
            cells["tile"].cell_contents = 2048
            record(data, "tile", tile=2048, expected=4096)
        if active == "tile" and action == "collect":
            stats = result["active"]["stats"]
            record(data, "launch", observations=stats["observations"],
                   misses=stats["parameter_misses"])
        if active == "install" and action == "install":
            # Other ranks may have already written the candidate.
            record(data, "install", undo=data["undo"])
            raise ValueError("test failure after rank-local installation")
        if active == "rebuild" and action == "rebuild":
            # Inject only after every recording and its collective fence.
            record(data, "rebuild", generation=result["graph"]["rebuilds"])
            raise ValueError("test failure after rank-local recapture")
        if active == "stale" and action == "collect":
            record(data, "stale", actual=result["graph"]["rebuilds"])
            result["graph"]["rebuilds"] -= 1
        if active in ("missing", "uncertain") and action == "collect":
            row = result["active"]["stats"]
            record(data, "missing", actual=row["calls"])
            result["active"]["stats"] = {**row, "calls":0,
                                           "member_calls":[0 for _ in row["member_calls"]]}
        if active == "fusion" and action == "collect":
            # Corrupt only the RPC copy. The real graph has already run.
            members = result["member_recordings"]
            key = sorted(members)[-1]
            layer = sorted(members[key])[0]
            record(data, "fusion", actual=members[key][layer], descriptor=key, layer=layer)
            result["member_recordings"] = {**members, key:{**members[key], layer:0}}
        if active == "graph" and action == "collect":
            counts = result["graph"]["terminal_replays"]
            key = sorted(counts)[0]
            record(data, "graph", actual=counts[key], descriptor=key)
            counts[key] = 0
        if active == "uncertain" and action == "recover_close":
            proof = result["parent_proof"]
            key = proof["required"][0]
            record(data, "uncertain", actual=proof["calls"][key])
            proof["calls"][key] = 0
        if active == "commit" and action == "commit":
            record(data, "commit", epoch=result["epoch"])
            raise RuntimeError("test failure after rank-local commit")
        return result

    impl.Participant.run = altered


if __name__ == "sitecustomize":
    enroll()

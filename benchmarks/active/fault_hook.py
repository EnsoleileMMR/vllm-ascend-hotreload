"""Management-only fault fixture, explicitly loaded in new disposable A5 processes."""
from dataclasses import replace
import json
import os
from pathlib import Path
import time


def enroll():
    root = Path(__file__).resolve().parent
    if (not root.is_relative_to(Path("/verify/runs")) or root.name != "active-fixture"
            or os.getenv("HR_TEST_CURRENT_LIGHT") != str(root)):
        return
    from vllm_ascend_hotreload.live import worker
    from vllm_ascend_hotreload.verifier import active, archive

    run = worker.Participant.run
    read = archive.Registry.read
    verify = active.verify

    def record(point, **values):
        data = dict(point=point, pid=os.getpid(), time_ns=time.time_ns(), **values)
        with (root / "witness.jsonl").open("a") as stream:
            print(json.dumps(data, separators=(",", ":")), file=stream)

    def selection():
        return (root / "case").read_text().strip()

    def select(self, c):
        if selection() == "lost":
            current, parent = self.pair
            assert current and parent and c.epoch == 1
            self.pair = None, parent
            try:
                record("lost", checksum=current.checksum)
                return read(self, c)
            finally:
                self.pair = current, parent
        return read(self, c)

    async def checking(c, *, detail):
        if selection() == "tampered":
            current, parent = c.light_archive.pair
            c.light_archive.pair = replace(current, data=current.data + b" "), parent
            try:
                record("tampered", checksum=current.checksum)
                return await verify(c, detail=detail)
            finally:
                c.light_archive.pair = current, parent
        return await verify(c, detail=detail)

    def control(self, action, data):
        # Keep a ledger of management calls. The CLI driver checks that
        # --last caused zero Worker RPCs, including after quarantine.
        rank = self.worker.rank
        record("rpc", action=action, rank=rank)
        result = run(self, action, data)
        if not action.startswith("active-") or rank != 1:
            return result
        mode = selection()
        if mode == "tile" and action == "active-open":
            assert self.active.site == "sample.token_ranks"
            invoke = self.active._launchers["_ranks_kernel"].target.invoke
            cell = dict(zip(invoke.__code__.co_freevars, invoke.__closure__))["tile"]
            assert invoke.expected == {"TILE": 4096} and cell.cell_contents == 4096
            # A valid smaller tile in the same ABI. The stored plan and
            # expected launch metadata retain the original 4096.
            cell.cell_contents = 2048
            self.test_cell = cell
            record("tile", rank=rank, wanted=4096, actual=2048, tx=data["tx"])
        if mode == "tile" and action == "active-close":
            self.test_cell.cell_contents = 4096
            del self.test_cell
            proof, = result["live_proofs"]
            record("launch", rank=rank, tx=data["tx"], hits=proof["observations"],
                   misses=proof["parameter_misses"])
        if mode == "entry" and action == "active-close":
            # Corrupt the control-plane copy, leaving the actual graph untouched.
            entries = result["graph"]["entries"]
            key = sorted(entries)[-1]
            record("stale", rank=rank, entries=dict(entries), name=key, tx=data["tx"],
                   replay=result["graph"]["terminal_replays"][key])
            result["graph"]["entries"] = {**entries, key: -1}
        return result

    archive.Registry.read = select
    active.verify = checking
    worker.Participant.run = control


if __name__ == "sitecustomize":
    enroll()

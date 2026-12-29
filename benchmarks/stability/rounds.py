"""Serialize AISBench jobs on an explicitly clean, unfenced service.

A fixed number of first passes is followed by deterministic extensions. There
is no best-run selection. All jobs, inputs and raw timestamps are retained.
"""

import os
import subprocess
import time

from .policy import AIS, POLICY, append, check, diff, hash_json, save, target_rounds, verdict, wait
from .sensors import compare_off


def surroundings():
    # Management samples bracket the job. No npu-smi calls during a timed round.
    output = subprocess.check_output(["npu-smi", "info"], timeout=30, text=True)
    check(output.count("Ascend950PR") == 2, "unexpected NPU inventory")
    return dict(time_ns=time.time_ns(), load=os.getloadavg(), smi=output)


class Campaign:
    def __init__(self, base, label):
        self.base = base
        self.queue = base / "queue"
        self.label = label
        self.index = 0
        self.ready = wait(self.queue / "ready.json", 360, self.queue / "error.json")
        check(self.ready["policy"] == POLICY and self.ready["aisbench"] == AIS["version"], "wrong AISBench client")

    def job(self, group, phase, scene, repeat):
        i = self.index
        save(self.queue / f"environment-{i:04d}-before.json", surroundings())
        before = group.off()
        message = dict(id=i, policy=POLICY, group=group.key, phase=phase, scene=scene, repeat=repeat)
        save(self.queue / f"off-{i:04d}-before.json", before)
        save(self.queue / f"start-{i:04d}.json", message)
        result = wait(self.queue / f"done-{i:04d}.json", 900, self.queue / "error.json")
        self.index += 1
        after = group.off()
        save(self.queue / f"off-{i:04d}-after.json", after)
        save(self.queue / f"environment-{i:04d}-after.json", surroundings())
        audit = compare_off(before, after, group.mode, group.revision)
        append(
            group.base / "rounds.jsonl",
            dict(**message, clean=audit, revision=group.revision, result=result, sha256=hash_json(result)),
        )
        print("ais", i, group.key, phase, scene, repeat, round(result.get("qps", 0), 4), time.time_ns(), flush=True)
        check(result.get("valid"), "request failures or invalid token counts")
        return result

    def complete(self):
        save(self.queue / f"start-{self.index:04d}.json", dict(stop=True))
        stop = wait(self.queue / "finished.json", 60, self.queue / "error.json")
        check(stop == dict(count=self.index), "client did not acknowledge final round")


class Suite:
    def __init__(self, campaign, group):
        self.campaign, self.group = campaign, group
        self.points = {}

    def _series(self, phase, scenes, *, pilot=False):
        group = self.group
        stage = self.points.setdefault(phase, {})
        reference = {} if phase == "0" else self.points["0"]
        goals = {key: 1 if pilot else AIS["rounds"] for key in scenes}
        for k in scenes:
            check(k not in stage, "repeated performance point")
            stage[k] = []
        while True:
            pending = [k for k in scenes if len(stage[k]) < goals[k]]
            if not pending:
                break
            for key in pending:
                series = stage[key]
                row = self.campaign.job(group, phase, key, len(series) + 1)
                series.append(row)
                if not pilot:
                    required = target_rounds(series, reference.get(key, ()), control=group.action == "control")
                    if phase == "fault":
                        required = max(required, target_rounds(series, self.points["100"][key]))
                    goals[key] = max(goals[key], required)

    def evaluate(self, phase, *, pilot=False):
        if phase == "fault":
            scenes = AIS["fault"][self.group.mode]
        else:
            scenes = AIS["warmup_order"]
        if pilot:
            scenes = ["A"]
        self._series(phase, scenes, pilot=pilot)
        stage = self.points[phase]
        if phase == "fault" and not pilot:
            # Escalate beyond the targeted fault check when any regression is
            # outside the configured band, or uncertainty straddles the limit.
            rows = [v for ref in ("0", "100") for k in scenes for v in diff(self.points[ref][k], stage[k]).values()]
            if any(v["over"] or v["near"] or abs(v["regression"] - v["limit"]) <= v["spread_band"] for v in rows):
                rest = [k for k in AIS["warmup_order"] if k not in stage]
                self._series(phase, rest)
        save(self.group.base / ("point-" + phase + ".json"), stage)
        if phase != "0":
            estimate = {k: verdict(self.points["0"][k], stage[k]) for k in stage}
            print("screen", self.group.key, phase, {k: v["status"] for k, v in estimate.items()}, flush=True)
        return stage

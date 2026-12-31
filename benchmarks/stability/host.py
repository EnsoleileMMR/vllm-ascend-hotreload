"""Record only non-secret Docker identity and device fields on the A5 host."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def identity(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
        raise ValueError("expected one container name")
    (obj,) = json.loads(subprocess.check_output(["docker", "inspect", "--type=container", name]))
    host, config = obj["HostConfig"], obj["Config"]
    if not obj["State"]["Running"]:
        raise ValueError("inactive experiment container")
    fields = ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_MOUNT_TYPE")
    return dict(
        image=obj["Image"],
        tag=config["Image"],
        hostname=config["Hostname"],
        container=obj["Id"],
        started=obj["State"]["StartedAt"],
        privileged=host["Privileged"],
        net=host["NetworkMode"],
        runtime=host["Runtime"],
        env={k: v for k, v in (s.split("=", 1) for s in config["Env"]) if k in fields},
        devices=[d["PathOnHost"] for d in host["Devices"] or [] if "davinci" in d["PathOnHost"]],
        mounts={
            m["Destination"]: m["RW"] for m in obj["Mounts"] if m["Destination"].startswith(("/verify", "/models/"))
        },
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--a5", required=True)
    parser.add_argument("--ais", required=True)
    parser.add_argument("--cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = {k: identity(getattr(args, k)) for k in ("a5", "ais", "cpu") if getattr(args, k)}
    out["time_ns"] = time.time_ns()
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(out, f, sort_keys=True)


if __name__ == "__main__":
    main()

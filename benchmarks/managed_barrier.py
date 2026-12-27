"""Exercise the graph fence in four local Gloo processes. No model or NPU needed."""

from datetime import timedelta
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch


def participant(rank, path, ready, allow, returned):
    import torch.distributed as dist
    from vllm_ascend_hotreload.live.graph import Graphs

    dist.init_process_group("gloo", world_size=4, rank=rank, init_method=Path(path).as_uri(),
                            timeout=timedelta(seconds=60))
    try:
        groups = [dist.new_group(ranks=members, backend="gloo") for members in ([0, 1], [2, 3])]
        tp = NS(world_size=2, cpu_group=groups[rank // 2])
        world = NS(world_size=4, cpu_group=dist.group.WORLD)
        config = NS(tensor_parallel_size=2, data_parallel_size=2)
        runner = NS(cudagraph_manager=None, vllm_config=NS(parallel_config=config))
        transport = NS(get_tp_group=lambda: tp, get_world_group=lambda: world)
        with patch.dict(sys.modules, {"vllm.distributed.parallel_state": transport}):
            graph = Graphs(runner)
            if graph.rendezvous() is not world:
                raise AssertionError("incomplete model group")
            ready[rank].set()
            if rank == 3 and not allow.wait(30):
                raise TimeoutError("missing release of delayed rank")
            graph.fence()
            returned[rank].set()
            graph.fence()
            graph.fence()
    finally:
        dist.destroy_process_group()


def run():
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    ctx = mp.get_context("spawn")
    ready, returned = [[ctx.Event() for _ in range(4)] for _ in range(2)]
    allow = ctx.Event()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "rendezvous")
        procs = [ctx.Process(target=participant, args=(i, path, ready, allow, returned)) for i in range(4)]
        try:
            for proc in procs:
                proc.start()
            if not all(event.wait(80) for event in ready):
                raise TimeoutError("incomplete Gloo startup")
            if returned[0].wait(.25) or any(event.is_set() for event in returned):
                raise RuntimeError("a TP subgroup crossed before the delayed DP rank")
            allow.set()
            for proc in procs:
                proc.join(90)
                if proc.exitcode != 0:
                    raise RuntimeError("fence participant failed")
            if not all(event.is_set() for event in returned):
                raise RuntimeError("not every worker returned from the barrier")
        finally:
            allow.set()
            for proc in procs:
                if proc.pid is not None and proc.is_alive():
                    proc.terminate()
                    proc.join(5)
    return {"code": "BARRIER_PASSED", "backend": "gloo", "dp": 2, "tp": 2, "processes": 4,
            "delayed_worker": 3, "early_returns": 0, "phases": 3}


if __name__ == "__main__":
    print(json.dumps(run()))

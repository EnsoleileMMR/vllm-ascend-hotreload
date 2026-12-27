"""Exercise cross-process weight ownership on two isolated Ascend devices.

Run as a module with --model and --out. The two projections are real BF16
shards. This microbenchmark does not launch a vLLM service or change its flags.
"""
import argparse
import gc
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
from time import monotonic

from vllm_ascend_hotreload.live.resident import Resident, Shard, attach

BUDGET = 16 * 1024 ** 2


def _hash(t):
    import torch

    return sha256(memoryview(t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy())).hexdigest()


def _group_key(world):
    return sha256(f"tp={world};column-down;row-up;ND;bf16".encode()).hexdigest()


def _input():
    import torch

    return (torch.arange(4 * 8192, dtype=torch.int32).reshape(4, 8192) % 97 - 48).bfloat16() / 32


def _weights(model, prefix):
    from safetensors import safe_open
    import torch

    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    result = {}
    for name, size in (("down", (256, 8192)), ("up", (8192, 256))):
        key = f"{prefix}.input_mix_weight_{name}.weight"
        path = (model / index[key]).resolve()
        if not path.is_relative_to(model.resolve()):
            raise ValueError("checkpoint shard outside model directory")
        with safe_open(path, framework="pt", device="cpu") as file:
            value = file.get_tensor(key)
            if value.dtype != torch.bfloat16 or tuple(value.shape) != size:
                raise ValueError("expected BF16 input mix weights")
            result[name + ".weight"] = value
    return result


def _split(weights, rank, world):
    return {k: v.chunk(world, dim=int(k.startswith("up.")))[rank].clone().contiguous()
            for k, v in weights.items()}


def _reference(weights, world):
    """Independent ordinary allocations, using the same mathematical TP split."""
    import torch
    import torch.nn.functional as f

    aggregate = None
    for rank in range(world):
        torch.npu.set_device(rank)
        part = _split(weights, rank, world)
        x = _input().npu()
        out = f.linear(f.linear(x, part["down.weight"].npu()), part["up.weight"].npu()).float().cpu()
        aggregate = out if aggregate is None else aggregate + out
    if not torch.isfinite(aggregate).all() or not torch.count_nonzero(aggregate):
        raise ValueError("degenerate reference")
    return _hash(aggregate)


def _model(world):
    import torch

    module = torch.nn.Module()
    options = dict(device="meta", dtype=torch.bfloat16, bias=False)
    module.down = torch.nn.Linear(8192, 256 // world, **options)
    module.up = torch.nn.Linear(256 // world, 8192, **options)
    return module.eval().requires_grad_(False)


def _inference(model, tensors, version):
    import torch
    import torch.distributed as dist

    model.load_state_dict(tensors, strict=True, assign=True)
    if any(t.data_ptr() != tensors[k].data_ptr() for k, t in model.named_parameters()):
        raise RuntimeError("parameter attachment copied weights")
    with torch.inference_mode():
        x = _input().npu()
        if version == "V2":
            y = torch.nn.functional.linear(torch.nn.functional.linear(x, model.down.weight), model.up.weight)
        else:
            y = model.up(model.down(x))
        out = y.float()
        dist.all_reduce(out)
        return _hash(out)


def _run_child(rank, world, checkpoint, version, port, pipe):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from datetime import timedelta

    torch.npu.set_device(rank)
    torch.npu.synchronize()
    model = _model(world)
    before = torch.npu.memory_allocated()
    start = monotonic()
    layout = Shard(checkpoint, _group_key(world), rank, world, rank)
    mapping, tensors = attach(layout, model.state_dict(), pipe, max_bytes=BUDGET)
    elapsed = monotonic() - start
    delta = torch.npu.memory_allocated() - before
    try:
        dist.init_process_group("hccl", rank=rank, world_size=world, timeout=timedelta(seconds=120),
                                init_method=f"tcp://127.0.0.1:{port}")
        try:
            output = _inference(model, tensors, version)
        finally:
            dist.destroy_process_group()
        alias = tensors["up.weight"].flatten()[:16]
        del model, tensors
        gc.collect()
        try:
            mapping.close()
        except RuntimeError as exc:
            if "still aliases" not in str(exc):
                raise
        else:
            raise RuntimeError("live alias went undetected")
        del alias
    finally:
        mapping.close()
    row = dict(rank=rank, pid=os.getpid(), map_seconds=elapsed, allocator_delta=delta,
               mapped_bytes=mapping.size, output=output, release_guard=True, released=True)
    pipe.send_bytes(json.dumps(row).encode())
    pipe.close()


def _generation(owners, checkpoint, version, reference):
    ctx = mp.get_context("spawn")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    workers = []
    start = monotonic()
    try:
        for rank, owner in enumerate(owners):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_run_child, args=(rank, len(owners), checkpoint, version, port, child))
            process.start()
            child.close()
            workers.append((process, parent, owner))
        for p, pipe, owner in workers:
            owner.grant(p, pipe)
        ready = monotonic() - start
        rows = []
        for rank, (p, pipe, _) in enumerate(workers):
            if not pipe.poll(180):
                raise TimeoutError("distributed inference")
            row = json.loads(pipe.recv_bytes(2048))
            if row["pid"] != p.pid or row["rank"] != rank or row["output"] != reference:
                raise RuntimeError("different distributed result or wrong worker")
            rows.append(row)
        measured = monotonic() - start
        for p, _, owner in workers:
            p.join(60)
            if p.exitcode != 0:
                raise RuntimeError("worker failed to retire")
            owner.reclaim()
        return dict(version=version, grant_seconds=ready, result_seconds=measured,
                    total_seconds=monotonic() - start, workers=rows, content_reverified=True)
    finally:
        for p, pipe, _ in workers:
            pipe.close()
            if p.is_alive():
                p.terminate()
            p.join(30)


def run(model, prefix, out, world=2):
    import torch
    import torch_npu  # noqa: F401

    if world not in (1, 2) or torch.npu.device_count() != world:
        raise ValueError("use a dedicated visible device set matching --tp")
    if out.exists():
        raise FileExistsError(out)
    weights = _weights(model, prefix)
    checkpoint = sha256((prefix + "".join(_hash(t) for t in weights.values())).encode()).hexdigest()
    reference = _reference(weights, world)
    report = dict(scope="two real projections, no service restart", checkpoint=checkpoint,
                  prefix=prefix, reference=reference, generations=[], tp=world)
    owners = []
    try:
        start = monotonic()
        for rank in range(world):
            shard = Shard(checkpoint, _group_key(world), rank, world, rank)
            owners.append(Resident(shard, _split(weights, rank, world), max_bytes=BUDGET))
        del weights
        report.update(seed_seconds=monotonic() - start, physical_bytes=sum(o.size for o in owners))
        for version in ("V1", "V2", "V1"):
            row = _generation(owners, checkpoint, version, reference)
            print(version, round(row["result_seconds"], 4), flush=True)
            report["generations"].append(row)
    finally:
        for owner in reversed(owners):
            owner.close()
    report["owner_released"] = True
    with out.open("x") as target:
        json.dump(report, target, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix", default="model.language_model.layers.0.attn_hyper_connection")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.prefix, args.out, args.tp)

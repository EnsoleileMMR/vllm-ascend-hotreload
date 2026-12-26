#!/bin/bash
set -eu
cd /lab
name=$1
mkdir "$name"
export ASCEND_RT_VISIBLE_DEVICES=$2
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="/lab:${PYTHONPATH:-}" LD_PRELOAD=/usr/lib/liburma_common.so.0:/usr/lib/liburma.so.0
export VLLM_CACHE_ROOT=/lab/$name/cache TRITON_CACHE_DIR=/lab/$name/triton ASCEND_CACHE_PATH=/lab/$name/cann
export VLLM_HOST_IP=127.0.0.1 HCCL_IF_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
python -u -m benchmarks.lab "$name" "$3" > "$name/server.log" 2>&1

#!/bin/bash
# Only for private instances. The caller provisions a private root and keys.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
root=$(realpath -e "${1:?private directory}")
export ASCEND_RT_VISIBLE_DEVICES=${2:?logical devices}
export VLLM_NO_USAGE_STATS=1
if [[ ${RSI_GRAPH_MODE:-} == PIECEWISE ]]; then export VLLM_USE_BREAKABLE_CUDAGRAPH=1; fi
# The target image already exports TASK_QUEUE_ENABLE=1. Do not inherit it
# implicitly for multi-rank graph replacement.
if [[ ${ASCEND_RT_VISIBLE_DEVICES} == *,* ]]; then
  export TASK_QUEUE_ENABLE=${RSI_TASK_QUEUE_ENABLE:-0}
  case "$TASK_QUEUE_ENABLE" in 0|1|2) ;; *) exit 2;; esac
  echo "RSI multi-rank TASK_QUEUE_ENABLE=$TASK_QUEUE_ENABLE" >&2
fi
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD:${PYTHONPATH:-}" LD_PRELOAD=/usr/lib/liburma_common.so.0:/usr/lib/liburma.so.0
export VLLM_CACHE_ROOT=$root/cache TRITON_CACHE_DIR=$root/triton ASCEND_CACHE_PATH=$root/cann
export VLLM_HOST_IP=127.0.0.1 RSI_STORE="$root/approved" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-30}
exec python -m vllm_ascend_hotreload.api.supervisor "$root" "${3:?pinned Ed25519 public key}"

#!/bin/bash
# Run from the unpacked source tree inside the approved, private image.
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?fresh run directory}
devices=${2:?logical device list}
tp=${3:?TP}
job=${4:-product}
case "$job" in product|sweep|coverage_test|warm_test|topology_test|dynamic|lab|wire_test|http_test|physical_test|cold_test|recovery_test|signed_test|dtype_test|dtype_http) ;; integrity) test "$tp" = 1;; *) exit 2;;esac
mkdir "$name"
export ASCEND_RT_VISIBLE_DEVICES=$devices
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD:${PYTHONPATH:-}" LD_PRELOAD=/usr/lib/liburma_common.so.0:/usr/lib/liburma.so.0
export VLLM_CACHE_ROOT=$PWD/$name/cache TRITON_CACHE_DIR=$PWD/$name/triton ASCEND_CACHE_PATH=$PWD/$name/cann
export VLLM_HOST_IP=127.0.0.1 RSI_STORE="$PWD/$name/approved"
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-30}
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
if [[ $job == lab ]];then
  # Isolated tests only. Write a command atomically; stop on timeout/error.
  (
   trap 'touch "$name/stop"' EXIT
   for phase in ready suite stress; do
     if [[ $phase != ready ]];then
       echo "$phase" >"$name/.cmd"; mv "$name/.cmd" "$name/go"
       flag="$phase.done"
     else flag=ready;fi
     for t in {1..900};do
       if [[ -f "$name/$flag" || -f "$name/$phase.error" ]];then break;fi
       sleep 1
     done
     test -e "$name/$flag"
   done
  ) &
  driver=$!
  python -u -m benchmarks.lab "$name" "$tp" >"$name/server.log" 2>&1
  wait "$driver"
else
  python -u -m "benchmarks.$job" "$name" "$tp" >"$name/server.log" 2>&1
fi

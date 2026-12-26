#!/usr/bin/env bash
# Opt-in, local vLLM endpoint. Pass the model and any model-specific flags to this wrapper.
set -euo pipefail
umask 077
if [ "$#" -eq 0 ]; then
    echo "usage: bash serve_live.sh MODEL [vllm serve options]" >&2
    exit 2
fi
model=$1
shift
if [ -z "${RSI_LIVE_JOURNAL_DIR:-}" ]; then
    RSI_LIVE_JOURNAL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ascend-rsi.XXXXXXXX")
fi
export RSI_LIVE_JOURNAL_DIR
if [ -z "${RSI_LIVE_TOKEN_FILE:-}" ]; then
    RSI_LIVE_TOKEN_FILE=$(mktemp "$RSI_LIVE_JOURNAL_DIR/token.XXXXXXXX")
    python -c 'import secrets; print(secrets.token_hex(32))' > "$RSI_LIVE_TOKEN_FILE"
fi
export RSI_LIVE_TOKEN_FILE
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling}"
case ",$VLLM_PLUGINS," in
    *,ascend_hotreload,*) ;;
    *) export VLLM_PLUGINS="$VLLM_PLUGINS,ascend_hotreload" ;;
esac
export RSI_LIVE_SCHEDULER=1
export TASK_QUEUE_ENABLE=0
export VLLM_USE_V2_MODEL_RUNNER=1
case "${RSI_GRAPH_MODE:-EAGER}" in
    EAGER) mode=(--enforce-eager) ;;
    FULL_DECODE_ONLY)
        mode=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}')
        ;;
    *) echo 'choose EAGER or FULL_DECODE_ONLY' >&2; exit 2 ;;
esac
printf 'Management token file %s\nDecision logs %s\n' "$RSI_LIVE_TOKEN_FILE" "$RSI_LIVE_JOURNAL_DIR" >&2
exec vllm serve "$model" --host 127.0.0.1 --api-server-count 1 \
    --worker-extension-cls vllm_ascend_hotreload.live.worker.LiveExtension \
    --no-enable-prefix-caching --no-async-scheduling --max-num-seqs 8 \
    "${mode[@]}" "$@"

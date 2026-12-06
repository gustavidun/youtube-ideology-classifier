#!/usr/bin/env bash
set -euo pipefail

export VLLM_USE_FLASHINFER_MOE_FP8=0

TEST_ID="danish_updated"
HUMAN_METADATA="data/human_labels/danish_updated.parquet"
NUM_WORKERS=192
TP_SIZE="${TP_SIZE:-2}"
REASONING=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --reasoning) REASONING=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

make install

stop_vllm() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping vLLM server (PID $VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  VLLM_PID=""
}
trap stop_vllm EXIT

serve_and_eval() {
  local served_name="$1"
  shift
  local log_file="vllm_${served_name}.log"

  .venv/bin/vllm serve danish-foundation-models/munin-2.0 \
    --served-model-name "$served_name" \
    --trust-remote-code \
    --quantization fp8_per_block \
    --tensor-parallel-size "$TP_SIZE" \
    --enable-expert-parallel \
    --max-model-len 131072 \
    --kv-cache-dtype fp8 \
    --mamba-ssm-cache-dtype float32 \
    --async-scheduling \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    "$@" \
    > "$log_file" 2>&1 &
  VLLM_PID=$!

  echo "Waiting for $served_name (PID $VLLM_PID, TP=$TP_SIZE, logs: $log_file)..."
  until curl -fsS http://localhost:8000/v1/models >/dev/null 2>&1; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM server exited unexpectedly. Last 150 lines of $log_file:" >&2
      tail -n 150 "$log_file" >&2 || true
      exit 1
    fi
    sleep 5
  done

  make eval-teacher \
    MODEL="$served_name" \
    TEST_ID="$TEST_ID" \
    HUMAN_METADATA="$HUMAN_METADATA" \
    LOCAL=true \
    NUM_WORKERS="$NUM_WORKERS"

  stop_vllm
  sleep 5
}

rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub"
serve_and_eval "munin-2.0" --default-chat-template-kwargs '{"enable_thinking": false}'
if [ "$REASONING" = true ]; then
  serve_and_eval "munin-2.0-reasoning" --reasoning-parser nemotron_v3
fi

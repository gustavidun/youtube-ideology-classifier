#!/usr/bin/env bash
set -euo pipefail

export VLLM_USE_RUST_FRONTEND=1

TEST_ID="danish_updated"
HUMAN_METADATA="data/human_labels/danish_updated.parquet"
NUM_WORKERS=192
REASONING_EFFORT=""
FP8=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --reasoning-low) REASONING_EFFORT="Low" ;;
    --reasoning-high) REASONING_EFFORT="High" ;;
    --fp8) FP8=true ;;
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
  local hf_model="$1"
  local served_name="$2"
  shift 2
  local log_file="vllm_${served_name##*/}.log"

  .venv/bin/vllm serve "$hf_model" \
    --served-model-name "$served_name" \
    --max-num-seqs 256 \
    --enable-prefix-caching \
    --enable-expert-parallel \
    --tensor-parallel-size 2 \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --language-model-only \
    "$@" \
    > "$log_file" 2>&1 &
  VLLM_PID=$!

  echo "Waiting for $served_name (PID $VLLM_PID, logs: $log_file)..."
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

run_model() {
  local model="$1"
  rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub"
  serve_and_eval "$model" "$model"
  if [ -n "$REASONING_EFFORT" ]; then
    serve_and_eval "$model" "${model}-Reasoning-${REASONING_EFFORT}" --reasoning-parser qwen3
  fi
}

if [ "$FP8" = true ]; then
  run_model "Qwen/Qwen3.8-Flash-Next-FP8"
else
  run_model "Inferact/Qwen3.8-Flash-Next-NVFP4"
fi

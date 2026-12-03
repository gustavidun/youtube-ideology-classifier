#!/usr/bin/env bash
set -euo pipefail

export VLLM_USE_RUST_FRONTEND=1

TEST_ID="danish"
HUMAN_METADATA="data/human_labels/danish.parquet"
NUM_WORKERS=192
VLLM_PID=""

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

run_model() {
  local model="$1"
  local log_file="vllm_${model##*/}.log"

  rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub"

  .venv/bin/vllm serve "$model" \
    --served-model-name "$model" "${model}-Reasoning" \
    --max-num-seqs 256 \
    --enable-prefix-caching \
    --enable-expert-parallel \
    --tensor-parallel-size 2 \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --reasoning-parser qwen3 \
    --language-model-only \
    > "$log_file" 2>&1 &
  VLLM_PID=$!

  echo "Waiting for $model (PID $VLLM_PID, logs: $log_file)..."
  until curl -fsS http://localhost:8000/v1/models >/dev/null 2>&1; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM server exited unexpectedly. Last 150 lines of $log_file:" >&2
      tail -n 150 "$log_file" >&2 || true
      exit 1
    fi
    sleep 5
  done

  make eval-teacher \
    MODEL="$model" \
    TEST_ID="$TEST_ID" \
    HUMAN_METADATA="$HUMAN_METADATA" \
    LOCAL=true \
    NUM_WORKERS="$NUM_WORKERS"

  make eval-teacher \
    MODEL="${model}-Reasoning" \
    TEST_ID="$TEST_ID" \
    HUMAN_METADATA="$HUMAN_METADATA" \
    LOCAL=true \
    NUM_WORKERS="$NUM_WORKERS"

  stop_vllm
  sleep 5
}

run_model "Inferact/Qwen3.8-Flash-Next-NVFP4"
run_model "Qwen/Qwen3.8-Flash-Next-FP8"

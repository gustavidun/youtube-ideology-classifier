#!/usr/bin/env bash
set -euo pipefail

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1

TEST_ID="danish"
HUMAN_METADATA="data/human_labels/danish.parquet"
NUM_WORKERS=128
TP_SIZE="${TP_SIZE:-2}"
REASONING=false
FP8=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --reasoning) REASONING=true ;;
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
    --tokenizer-mode deepseek_v41 \
    --tensor-parallel-size "$TP_SIZE" \
    --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
    --kv-cache-dtype fp8 \
    --max-num-seqs 128 \
    --engram-config '{"cpu_offload":true}' \
    --mm-encoder-tp-mode data \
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

run_model() {
  local model="$1"
  rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub"
  serve_and_eval "$model" "$model" --default-chat-template-kwargs '{"enable_thinking": false}'
  if [ "$REASONING" = true ]; then
    serve_and_eval "$model" "${model}-Reasoning" --reasoning-parser deepseek_v41
  fi
}

if [ "$FP8" = true ]; then
  run_model "deepseek-ai/DeepSeek-V4.1-Flash-1017"
else
  run_model "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4"
fi

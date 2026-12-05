#!/usr/bin/env bash
set -euo pipefail

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1

TEST_ID="danish"
HUMAN_METADATA="data/human_labels/danish.parquet"
NUM_WORKERS=128
TP_SIZE="${TP_SIZE:-2}"
FP8=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --fp8) FP8=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [ "$FP8" = true ]; then
  MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017"
else
  MODEL="nvidia/DeepSeek-V4.1-Flash-1017-NVFP4"
fi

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

rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub"

LOG_FILE="vllm_${MODEL##*/}.log"

.venv/bin/vllm serve "$MODEL" \
  --served-model-name "$MODEL" \
  --tokenizer-mode deepseek_v41 \
  --tensor-parallel-size "$TP_SIZE" \
  --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --kv-cache-dtype fp8 \
  --max-num-seqs 128 \
  --engram-config '{"cpu_offload":true}' \
  --reasoning-parser deepseek_v41 \
  --mm-encoder-tp-mode data \
  > "$LOG_FILE" 2>&1 &
VLLM_PID=$!

echo "Waiting for $MODEL (PID $VLLM_PID, TP=$TP_SIZE, logs: $LOG_FILE)..."
until curl -fsS http://localhost:8000/v1/models >/dev/null 2>&1; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM server exited unexpectedly. Last 150 lines of $LOG_FILE:" >&2
    tail -n 150 "$LOG_FILE" >&2 || true
    exit 1
  fi
  sleep 5
done
echo "vLLM server is ready."

make eval-teacher \
  MODEL="$MODEL" \
  TEST_ID="$TEST_ID" \
  HUMAN_METADATA="$HUMAN_METADATA" \
  LOCAL=true \
  NUM_WORKERS="$NUM_WORKERS"

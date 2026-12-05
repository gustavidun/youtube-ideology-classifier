#!/usr/bin/env bash
set -euo pipefail

export VLLM_USE_RUST_FRONTEND=1

TEST_ID="danish"
HUMAN_METADATA="data/human_labels/danish.parquet"
NUM_WORKERS=192
FP8=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --fp8) FP8=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [ "$FP8" = true ]; then
  MODEL="mistralai/Mistral-Large-3-675B-Instruct-2512"
  TP_SIZE="${TP_SIZE:-8}"
else
  MODEL="mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4"
  TP_SIZE="${TP_SIZE:-4}"
fi

make install
uv pip install --python .venv/bin/python "mistral-common>=1.11.0"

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
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --tensor-parallel-size "$TP_SIZE" \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --enable-prefix-caching \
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

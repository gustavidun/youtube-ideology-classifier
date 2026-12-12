#!/usr/bin/env bash
set -euo pipefail

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1

SPLIT_DIR="data/out/splits/danish_updated"
VIDEOS_PATH="${SPLIT_DIR}/videos.parquet"
CONTEXT_PATH="splits/danish_updated/context.parquet"
RANKED_OUT="splits/danish_updated/pair_ranked.parquet"
ABSOLUTE_OUT="splits/danish_updated/absolute.parquet"

NUM_WORKERS=192
TP_SIZE="${TP_SIZE:-4}"
SALIENCE_THRESHOLD="${SALIENCE_THRESHOLD:-0.05}"
FP8=false
VLLM_PID=""

for arg in "$@"; do
  case "$arg" in
    --fp8) FP8=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [ "$FP8" = true ]; then
  MODEL="zai-org/GLM-5.3-Flash"
else
  MODEL="RedHatAI/GLM-5.3-Flash-NVFP4"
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
  --tokenizer-mode glm5_next \
  --tensor-parallel-size "$TP_SIZE" \
  --kv-cache-dtype fp8 \
  --reasoning-parser glm47 \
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

# 1. Generate synthetic context + political saliency
.venv/bin/python -m src.teacher \
  --mode context \
  --videos_path "$VIDEOS_PATH" \
  --context_path "$CONTEXT_PATH" \
  --context_model "$MODEL" \
  --local \
  --overwrite \
  --num_workers "$NUM_WORKERS"

# 2. Pairwise ranking with context
.venv/bin/python -m src.teacher \
  --mode pairs \
  --context_path "$CONTEXT_PATH" \
  --out_path "$RANKED_OUT" \
  --decision_model "$MODEL" \
  --local \
  --overwrite \
  --num_workers "$NUM_WORKERS" \
  --salience_threshold "$SALIENCE_THRESHOLD"

# 3. Absolute estimation with context
.venv/bin/python -m src.teacher \
  --mode absolute \
  --context_path "$CONTEXT_PATH" \
  --out_path "$ABSOLUTE_OUT" \
  --decision_model "$MODEL" \
  --local \
  --overwrite \
  --num_workers "$NUM_WORKERS" \
  --salience_threshold "$SALIENCE_THRESHOLD"

stop_vllm

# 4. Build train/test splits
.venv/bin/python -m src.wrangle --split_dir "$SPLIT_DIR"

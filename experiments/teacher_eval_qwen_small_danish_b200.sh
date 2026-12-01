#!/usr/bin/env bash
set -euo pipefail

export VLLM_USE_RUST_FRONTEND=1

VLLM_LOG="vllm_server.log"
VLLM_PID=""

VLLM_PY=$(awk 'NR==1{sub(/^#!/,""); print $1}' .venv/bin/vllm 2>/dev/null || true)
if ! .venv/bin/python -c "" >/dev/null 2>&1 || [ -z "$VLLM_PY" ] || [ ! -x "$VLLM_PY" ]; then
  make venv
else
  make install
fi

.venv/bin/vllm download-kernels

cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping vLLM server (PID $VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

.venv/bin/vllm serve Inferact/Qwen3.8-Flash-Next-NVFP4 \
  --served-model-name Qwen/Qwen3.8-Flash-Next \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  --enable-expert-parallel \
  --tensor-parallel-size 2 \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM server (PID $VLLM_PID) on http://localhost:8000 (logs: $VLLM_LOG)..."
until curl -fsS http://localhost:8000/v1/models >/dev/null 2>&1; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM server exited unexpectedly. Last 150 lines of $VLLM_LOG:" >&2
    tail -n 150 "$VLLM_LOG" >&2 || true
    exit 1
  fi
  sleep 5
done
echo "vLLM server is ready."

make eval-teacher \
  MODEL=Qwen/Qwen3.8-Flash-Next \
  TEST_ID=danish_small \
  HUMAN_METADATA=data/human_labels/danish_small.parquet \
  LOCAL=true \
  NUM_WORKERS=192

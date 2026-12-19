#!/usr/bin/env bash
set -euo pipefail

SKIP_INIT=false
for arg in "$@"; do
  case "$arg" in
    --no-init) SKIP_INIT=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [ "$SKIP_INIT" = false ]; then
  cd /work
  source youtube-ideology-classifier/ucloud_init.sh
fi

TEST_ID="${TEST_ID:-danish_updated}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MODELS=(
  "bge-m3-bradley-terry"
  "bge-m3-bradley-terry-no-align"
  "bge-m3-bradley-terry-cultural"
)

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false

for model in "${MODELS[@]}"; do
  if [ ! -d "models/${model}" ]; then
    echo "Skipping models/${model} (not found)"
    continue
  fi
  echo "Evaluating student model ${model} on ${TEST_ID} (GPU ${CUDA_VISIBLE_DEVICES})..."
  make eval-student TEST_ID="$TEST_ID" STUDENT_MODEL="$model" BATCH_SIZE="$BATCH_SIZE"
done

make benchmark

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

CONFIG="${CONFIG:-configs/mpnet_salience.yaml}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Starting saliency training with ${CONFIG} on GPU ${CUDA_VISIBLE_DEVICES}..."
.venv/bin/python -m src.model_salience --path "$CONFIG"

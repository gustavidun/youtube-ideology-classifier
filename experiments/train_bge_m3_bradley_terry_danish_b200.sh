#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/bge_m3_bradley_terry.yaml}"
SPLIT_DIR="${SPLIT_DIR:-data/out/splits/danish_updated}"
FORCE_WRANGLE=false

for arg in "$@"; do
  case "$arg" in
    --wrangle) FORCE_WRANGLE=true ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

UV="${UV:-$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")}"
"$UV" pip install --python .venv/bin/python -r requirements.txt

if [ "$FORCE_WRANGLE" = true ] || [ ! -f "${SPLIT_DIR}/train/overall_ranked.parquet" ]; then
  echo "Wrangling splits in ${SPLIT_DIR}..."
  .venv/bin/python -m src.wrangle --split_dir "$SPLIT_DIR"
fi

echo "Starting training with ${CONFIG} on GPU ${CUDA_VISIBLE_DEVICES}..."
.venv/bin/python -m src.model --path "$CONFIG"

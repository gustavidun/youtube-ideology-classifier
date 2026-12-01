# ==============================================================================
# YouTube Ideology Classifier — Canonical Pipeline Makefile
# ==============================================================================

SHELL := /bin/bash
PYTHON := .venv/bin/python
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

# Default Configurations & Paths
CONFIG ?= configs/small_ranked.yaml
VIDEOS_PATH ?= data/slants_train.csv
CONTEXT_PATH ?= context.parquet
OUT_PATH ?= pair_similarity.parquet
MODEL ?= Qwen/Qwen3.8-Flash-Next
DECISION_MODEL ?= $(MODEL)
CONTEXT_MODEL ?= $(MODEL)
TEST_ID ?= american
HUMAN_METADATA ?= data/human_labels/vid_metadata.parquet
LOCAL ?= true
OVERWRITE ?= false
NUM_WORKERS ?=
.PHONY: help uv-check install venv teacher-context teacher-pairs eval-teacher benchmark wrangle train serve-qwen8b serve-jev27b serve-qwen-flash clean all

# ------------------------------------------------------------------------------
# Help / Documentation
# ------------------------------------------------------------------------------
help:
	@echo "=============================================================================="
	@echo " YouTube Ideology Classifier — Pipeline Commands"
	@echo "=============================================================================="
	@echo " Environment:"
	@echo "   make venv              Create virtual environment and install requirements"
	@echo "   make install           Install/update dependencies from requirements.txt"
	@echo ""
	@echo " LLM Teacher Supervision:"
	@echo "   make teacher-context   Run context generation (mode=context)"
	@echo "                          Options: VIDEOS_PATH=... CONTEXT_PATH=... CONTEXT_MODEL=... LOCAL=true/false OVERWRITE=true/false NUM_WORKERS=..."
	@echo "   make teacher-pairs     Run pairwise scoring (mode=pairs)"
	@echo "                          Options: CONTEXT_PATH=... OUT_PATH=... DECISION_MODEL=... LOCAL=true/false OVERWRITE=true/false NUM_WORKERS=..."
	@echo "   make eval-teacher      Run teacher evaluation across all conditions on human test set"
	@echo "                          Options: CONTEXT_MODEL=... DECISION_MODEL=... TEST_ID=... HUMAN_METADATA=... LOCAL=true/false NUM_WORKERS=..."
	@echo ""
	@echo " Benchmarking & Visualization:"
	@echo "   make benchmark         Evaluate teacher models against human labels and update plots"
	@echo ""
	@echo " Student Model Training:"
	@echo "   make wrangle           Wrangle and split dataset pairs for sentence-transformer"
	@echo "   make train             Train political embedding model using CONFIG (default: $(CONFIG))"
	@echo "                          Options: CONFIG=configs/bge_m3.yaml"
	@echo ""
	@echo " Local Inference Servers (vLLM):"
	@echo "   make serve-qwen8b      Start local Qwen3-8B server (port 8000)"
	@echo "   make serve-jev27b      Start local JEV-27B server (port 8001)"
	@echo "   make serve-qwen-flash  Start local Qwen-Flash-Next server"

# ------------------------------------------------------------------------------
# Environment Setup
# ------------------------------------------------------------------------------
uv-check:
	@if [ ! -x "$(UV)" ] && ! command -v "$(UV)" >/dev/null 2>&1; then \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi

venv: uv-check
	"$(UV)" venv --clear .venv
	"$(UV)" pip install --python $(PYTHON) -r requirements.txt

install: uv-check
	@if ! "$(PYTHON)" -c "" >/dev/null 2>&1; then "$(UV)" venv --clear .venv; fi
	"$(UV)" pip install --python $(PYTHON) -r requirements.txt

# ------------------------------------------------------------------------------
# Teacher LLM Inference Pipeline
# ------------------------------------------------------------------------------
teacher-context:
	$(PYTHON) -m src.teacher \
		--mode context \
		--videos_path $(VIDEOS_PATH) \
		--context_path $(CONTEXT_PATH) \
		--context_model $(CONTEXT_MODEL) \
		$(if $(filter true,$(LOCAL)),--local,--no-local) \
		$(if $(filter true,$(OVERWRITE)),--overwrite,--no-overwrite) \
		$(if $(strip $(NUM_WORKERS)),--num_workers $(NUM_WORKERS))

teacher-pairs:
	$(PYTHON) -m src.teacher \
		--mode pairs \
		--context_path $(CONTEXT_PATH) \
		--out_path $(OUT_PATH) \
		--decision_model $(DECISION_MODEL) \
		$(if $(filter true,$(LOCAL)),--local,--no-local) \
		$(if $(filter true,$(OVERWRITE)),--overwrite,--no-overwrite) \
		$(if $(strip $(NUM_WORKERS)),--num_workers $(NUM_WORKERS))

eval-teacher:
	$(PYTHON) -m src.eval.teacher \
		--context_model $(CONTEXT_MODEL) \
		--decision_model $(DECISION_MODEL) \
		--test_id $(TEST_ID) \
		--human_metadata $(HUMAN_METADATA) \
		$(if $(filter true,$(LOCAL)),--local,--no-local) \
		$(if $(strip $(NUM_WORKERS)),--num_workers $(NUM_WORKERS))

# ------------------------------------------------------------------------------
# Evaluation Benchmark & Leaderboard
# ------------------------------------------------------------------------------
benchmark:
	$(PYTHON) -m src.eval.benchmark

# ------------------------------------------------------------------------------
# Data Wrangling & Student Training
# ------------------------------------------------------------------------------
wrangle:
	$(PYTHON) -m src.wrangle

train:
	$(PYTHON) -m src.model --path $(CONFIG)

all: wrangle train

# ------------------------------------------------------------------------------
# Local vLLM Inference Servers
# ------------------------------------------------------------------------------
serve-qwen8b:
	chmod +x ./serve_qwen8b_spark.sh
	./serve_qwen8b_spark.sh

serve-jev27b:
	chmod +x ./serve_jev27b_spark.sh
	./serve_jev27b_spark.sh

serve-qwen-flash:
	chmod +x ./serve_qwen-flash-next_spark.sh
	./serve_qwen-flash-next_spark.sh


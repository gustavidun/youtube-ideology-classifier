# YouTube Ideology Classifier

Classification of political ideology and political saliency in YouTube videos along overall, economic, and cultural (GAL-TAN) axes. The pipeline distills LLM teacher supervision (structured context analysis, pairwise ranking, and pointwise scoring) into sentence-transformer student embeddings.

## Benchmarks

### Teacher Evaluation Benchmark

![Teacher Ideology Benchmark (Danish)](plots/leaderboard_danish_updated.png)

![Political Saliency Benchmark (Danish)](plots/saliency/saliency_danish_updated.png)

## Setup

### 1. Environment Variables
The following environment variables must be set in `.env` located in the project root:
- `HF-TOKEN`: HuggingFace token for authentication with the Hub.
- `YT-API-KEYS`: Comma separated list of Google YouTube API keys (optional, for fetching new data).
- `OPENAI_API_KEY`: API key for OpenAI (optional, for running gpt-4o-mini).
- `OPENROUTER_API_KEY`: API key for OpenRouter (optional, for running jev).

### 2. Fetch Data
All data files required to run the pipeline are available on [Hugging Face](https://huggingface.co/datasets/gustavidun/yt-ideology-classifier-data)
If running on ucloud, set `ucloud_init.sh` as initialization file to automatically download/sync on job startup.

```bash
# To fetch data from the HuggingFace repo:
make fetch_data
```
### 3. Environment and Installation
Install dependencies and configure vllm:

```bash
make venv
make install
```

### 4. Model Config
Define training arguments for student model in `configs` folder.

## Usage

### Experiments
Bash scripts for automated reproduction of teacher evaluation, teacher labelling, and student training/evaluation experiments on the Danish dataset (`danish_updated`) are located in the `experiments` folder.
*Note:* Scripts are configured for B200 GPU clusters and may require modification on other hardware.

| Stage | Script | Description | Flags |
|---|---|---|---|
| Teacher Eval | `experiments/teacher_eval_qwen_danish_b200.sh` | **Qwen3.8-Flash-Next** (TP=2; default NVFP4, no reasoning) | `--fp8`, `--reasoning-low`, `--reasoning-high` |
| Teacher Eval | `experiments/teacher_eval_glm53_danish.sh` | **GLM-5.3-Flash** (default `TP_SIZE=4`, NVFP4, `reasoning_effort=low`) | `--fp8` |
| Teacher Eval | `experiments/teacher_eval_mistral_small4_danish_b200.sh` | **Mistral-Small-4-119B-2603** (default `TP_SIZE=2`, NVFP4, no reasoning) | `--fp8`, `--reasoning` |
| Teacher Eval | `experiments/teacher_eval_mistral_large3_danish_b200.sh` | **Mistral-Large-3-675B-Instruct-2512** (FP8 / NVFP4) | `--fp8` |
| Teacher Eval | `experiments/teacher_eval_deepseek_v41_danish_b200.sh` | **DeepSeek-V4.1-Flash-1017** (default `TP_SIZE=4`, NVFP4, no reasoning) | `--fp8`, `--reasoning` |
| Teacher Eval | `experiments/teacher_eval_munin2_danish_b200.sh` | **Munin-2.0** (FP8 per-block, default `TP_SIZE=2`, no reasoning) | `--reasoning` |
| Teacher Labelling | `experiments/teacher_label_glm53_danish_b200.sh` | Generate GLM-5.3-Flash context and pairwise/absolute supervision on full Danish corpus | — |
| Student Training | `experiments/train_bge_m3_bradley_terry_danish_b200.sh` | Train **BGE-M3** Bradley–Terry student models (`bt`, `no_align`, `cultural`) on 1× B200 | `--no-init`, `--wrangle` |
| Student Training | `experiments/train_mpe_net_salience_danish_b200.sh` | Train binary saliency classifier (`paraphrase-multilingual-mpnet-base-v2`, threshold `0.1`) on 1× B200 | `--no-init` |
| Student Eval | `experiments/student_eval_bradley_terry_danish_b200.sh` | Run student inference across human, test, and train splits (`make eval-student`) and regenerate plots (`make benchmark`) | `--no-init` |

### Generate Benchmarks

```bash
make benchmark
```

### Supported Models
See `src/teacher/__init__.py` for all supported model identifiers and quantization/reasoning variants.

| Model | Provider | Variants |
|---|---|---|
| Qwen3.8-Flash-Next | Local (vLLM) | NVFP4, FP8 (+ Reasoning / Low / High) |
| GLM-5.3-Flash | Local (vLLM) | NVFP4, FP8 (Reasoning Low) |
| Mistral-Small-4-119B-2603 | Local (vLLM) | NVFP4, FP8 (+ Reasoning) |
| Mistral-Large-3-675B-Instruct-2512 | Local (vLLM) | NVFP4, FP8 |
| DeepSeek-V4.1-Flash-1017 | Local (vLLM) | NVFP4, FP8 (+ Reasoning) |
| Munin-2.0 | Local (vLLM) | FP8 (+ Reasoning) |
| Qwen3-8B | Local (vLLM) | Default |
| GPT-4o-mini | OpenAI | Default |

### Teacher Generation

Run teacher model on data. Use flags: `--context_model`, `--videos_path`, `--context_path` to specify model, video data, and context data paths.

```bash
# Generate teacher context and pairwise labels on the training set
make teacher-context 
make teacher-pairs
```


```bash 
# Wrangle pairs and train student embedding model
make wrangle
make train CONFIG=configs/small_ranked.yaml
```

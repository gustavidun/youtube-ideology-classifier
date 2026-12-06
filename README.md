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
All data files required to run the pipeline are available on [Hugging Face](https://huggingface.co/datasets/gustavidun/youtube-ideology-classifier-data)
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
Bash scripts for automated reproduction of experiments are located in the `experiments` folder.
*Note:* Experiments are configured to run on B200 GPU clusters and will likely require modification to run on other hardware.

- `experiments/teacher_eval_qwen_danish_b200.sh`: Run Qwen-Flash-Next on Danish test set for human evaluation. Default reasoning is none. Use flags `--reasoning-low` or `--reasoning-high` to control reasoning effort. Default quantization is fp4. Use `--fp8` to enable fp8 quantization. 

### Generate Benchmarks

```bash
make benchmark
```

### Supported Models
See `teacher/__init__.py` for all supported models.

| Model | Provider |
|---|---|
| Qwen-Flash-Next | Local |
| Qwen-8b | Local |
| Jev-27b | Local |
| Jev | Run on OpenRouter |
| GPT-4o-mini | Run on OpenAI |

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

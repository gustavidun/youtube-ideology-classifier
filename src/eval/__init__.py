MODEL_NAME_MAP: dict[str, str] = {
    "qwen3.8-flash-next-qwen3.8-flash-next": "qwen3.8-flash-next",
    "qwen3.8-flash-next-nvfp4-qwen3.8-flash-next-nvfp4": "qwen3.8-flash-next-nvfp4",
    "qwen3.8-flash-next-nvfp4-reasoning-qwen3.8-flash-next-nvfp4-reasoning": "qwen3.8-flash-next-nvfp4-reasoning",
    "qwen3.8-flash-next-nvfp4-reasoning-low-qwen3.8-flash-next-nvfp4-reasoning-low": "qwen3.8-flash-next-nvfp4-reasoning-low",
    "qwen3.8-flash-next-nvfp4-reasoning-high-qwen3.8-flash-next-nvfp4-reasoning-high": "qwen3.8-flash-next-nvfp4-reasoning-high",
    "qwen3.8-flash-next-fp8-qwen3.8-flash-next-fp8": "qwen3.8-flash-next-fp8",
    "qwen3.8-flash-next-fp8-reasoning-qwen3.8-flash-next-fp8-reasoning": "qwen3.8-flash-next-fp8-reasoning",
    "qwen3.8-flash-next-fp8-reasoning-low-qwen3.8-flash-next-fp8-reasoning-low": "qwen3.8-flash-next-fp8-reasoning-low",
    "qwen3.8-flash-next-fp8-reasoning-high-qwen3.8-flash-next-fp8-reasoning-high": "qwen3.8-flash-next-fp8-reasoning-high",
    "mistral-small-4-119b-2603-mistral-small-4-119b-2603": "mistral-small-4-fp8",
    "mistral-small-4-119b-2603-reasoning-mistral-small-4-119b-2603-reasoning": "mistral-small-4-fp8-reasoning",
    "mistral-small-4-119b-2603-nvfp4-mistral-small-4-119b-2603-nvfp4": "mistral-small-4-nvfp4",
    "mistral-small-4-119b-2603-nvfp4-reasoning-mistral-small-4-119b-2603-nvfp4-reasoning": "mistral-small-4-nvfp4-reasoning",
    "mistral-large-3-675b-instruct-2512-mistral-large-3-675b-instruct-2512": "mistral-large-3-fp8",
    "mistral-large-3-675b-instruct-2512-nvfp4-mistral-large-3-675b-instruct-2512-nvfp4": "mistral-large-3-nvfp4",
    "glm-5.3-flash-glm-5.3-flash": "glm-5.3-flash-fp8",
    "glm-5.3-flash-nvfp4-glm-5.3-flash-nvfp4": "glm-5.3-flash-nvfp4",
    "deepseek-v4.1-flash-1017-deepseek-v4.1-flash-1017": "deepseek-v4.1-flash-fp8",
    "deepseek-v4.1-flash-1017-reasoning-deepseek-v4.1-flash-1017-reasoning": "deepseek-v4.1-flash-fp8-reasoning",
    "deepseek-v4.1-flash-1017-nvfp4-deepseek-v4.1-flash-1017-nvfp4": "deepseek-v4.1-flash-nvfp4",
    "deepseek-v4.1-flash-1017-nvfp4-reasoning-deepseek-v4.1-flash-1017-nvfp4-reasoning": "deepseek-v4.1-flash-nvfp4-reasoning",
    "munin-2.0-munin-2.0": "munin-2.0",
    "munin-2.0-reasoning-munin-2.0-reasoning": "munin-2.0-reasoning",
    "gpt-4o-mini-jev": "gpt-4o-mini + jev",
    "gpt-4o-mini-jev-1.14": "gpt-4o-mini + jev-1.14",
    "qwen3-8b-jev-27b": "qwen3-8b + jev-27b",
}


def format_model_name(name: str) -> str:
    if name in MODEL_NAME_MAP:
        return MODEL_NAME_MAP[name]
    mid = len(name) // 2
    if len(name) % 2 == 1 and name[mid] == "-" and name[:mid] == name[mid + 1 :]:
        return name[:mid]
    return name

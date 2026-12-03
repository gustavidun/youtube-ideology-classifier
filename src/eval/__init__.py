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

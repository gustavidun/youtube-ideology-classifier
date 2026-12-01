import re
from typing import Literal
from dotenv import load_dotenv
import httpx
from openai import OpenAI, OpenAIError
from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import ROOT

load_dotenv(ROOT / ".env", override=True)

LOCAL_SERVER = True

D_MODELS = Literal["typesafe/jev-1.14", "autotrust/JEV-27B", "gpt-4o-mini", "Qwen/Qwen3-8B", "Qwen/Qwen3.8-Flash-Next"]
C_MODELS = Literal["gpt-4o-mini", "Qwen/Qwen3-8B", "Qwen/Qwen3.8-Flash-Next"]

DECISION_MODEL: D_MODELS = "Qwen/Qwen3.8-Flash-Next"
CONTEXT_MODEL: C_MODELS = "Qwen/Qwen3.8-Flash-Next"

MODEL_EXTRA_ARGS: dict[str, dict] = {
    "Qwen/Qwen3.8-Flash-Next": {
        "temperature": 0.7,
        "top_p": 0.80,
        "presence_penalty": 1.5,
        "max_tokens": 4096,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    },
    "Qwen/Qwen3-8B": {},
    "gpt-4o-mini": {},
}

teacher_retry = retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, OpenAIError, ValidationError, ValueError)),
    reraise=True,
)

_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def _clean_json_content(content: str | None) -> str:
    if not content:
        raise ValueError("Model returned empty response content")
    cleaned = _THINK_BLOCK_RE.sub("", content).strip()
    if not cleaned.startswith("{") and "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    return cleaned


def parse_structured_completion(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_format,
    extra_args: dict | None = None,
):
    """Run chat completion with strict JSON schema and strip leaked <think> blocks."""
    model_kwargs = dict(MODEL_EXTRA_ARGS.get(model, {}))
    if extra_args:
        model_kwargs.update(extra_args)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=type_to_response_format_param(response_format),
        **model_kwargs,
    )
    cleaned = _clean_json_content(response.choices[0].message.content)
    return response_format.model_validate_json(cleaned), response.usage


def get_model_name(name: str) -> str:
    return name.split("/")[-1].lower()


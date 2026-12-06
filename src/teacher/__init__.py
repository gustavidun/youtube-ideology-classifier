from typing import Literal
from dotenv import load_dotenv
import httpx
from openai import OpenAIError
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import ROOT

load_dotenv(ROOT / ".env", override=True)

LOCAL_SERVER = True

D_MODELS = Literal[
    "gpt-4o-mini",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.8-Flash-Next",
    "Inferact/Qwen3.8-Flash-Next-NVFP4",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-Low",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-High",
    "Qwen/Qwen3.8-Flash-Next-FP8",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-Low",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-High",
    "RedHatAI/GLM-5.3-Flash-NVFP4",
    "zai-org/GLM-5.3-Flash",
    "mistralai/Mistral-Small-4-119B-2603-NVFP4",
    "mistralai/Mistral-Small-4-119B-2603-NVFP4-Reasoning",
    "mistralai/Mistral-Small-4-119B-2603",
    "mistralai/Mistral-Small-4-119B-2603-Reasoning",
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4",
    "mistralai/Mistral-Large-3-675B-Instruct-2512",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Reasoning",
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4",
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4-Reasoning",
    "munin-2.0",
    "munin-2.0-reasoning",
]
C_MODELS = Literal[
    "gpt-4o-mini",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.8-Flash-Next",
    "Inferact/Qwen3.8-Flash-Next-NVFP4",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-Low",
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-High",
    "Qwen/Qwen3.8-Flash-Next-FP8",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-Low",
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-High",
    "RedHatAI/GLM-5.3-Flash-NVFP4",
    "zai-org/GLM-5.3-Flash",
    "mistralai/Mistral-Small-4-119B-2603-NVFP4",
    "mistralai/Mistral-Small-4-119B-2603-NVFP4-Reasoning",
    "mistralai/Mistral-Small-4-119B-2603",
    "mistralai/Mistral-Small-4-119B-2603-Reasoning",
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4",
    "mistralai/Mistral-Large-3-675B-Instruct-2512",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Reasoning",
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4",
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4-Reasoning",
    "munin-2.0",
    "munin-2.0-reasoning",
]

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
    "Inferact/Qwen3.8-Flash-Next-NVFP4": {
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
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 8192,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-Low": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "Inferact/Qwen3.8-Flash-Next-NVFP4-Reasoning-High": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 8192,
        "reasoning_effort": "high",
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "Qwen/Qwen3.8-Flash-Next-FP8": {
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
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 8192,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-Low": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "Qwen/Qwen3.8-Flash-Next-FP8-Reasoning-High": {
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": 8192,
        "reasoning_effort": "high",
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "RedHatAI/GLM-5.3-Flash-NVFP4": {
        "max_tokens": 4096,
        "reasoning_effort": "low",
    },
    "zai-org/GLM-5.3-Flash": {
        "max_tokens": 4096,
        "reasoning_effort": "low",
    },
    "mistralai/Mistral-Small-4-119B-2603-NVFP4": {
        "temperature": 0.2,
        "presence_penalty": 0.5,
        "max_tokens": 4096,
        "reasoning_effort": "none",
    },
    "mistralai/Mistral-Small-4-119B-2603-NVFP4-Reasoning": {
        "temperature": 0.7,
        "presence_penalty": 0.5,
        "max_tokens": 8192,
        "reasoning_effort": "high",
    },
    "mistralai/Mistral-Small-4-119B-2603": {
        "temperature": 0.2,
        "presence_penalty": 0.5,
        "max_tokens": 4096,
        "reasoning_effort": "none",
    },
    "mistralai/Mistral-Small-4-119B-2603-Reasoning": {
        "temperature": 0.7,
        "presence_penalty": 0.5,
        "max_tokens": 8192,
        "reasoning_effort": "high",
    },
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4": {
        "temperature": 0.2,
        "presence_penalty": 0.5,
        "max_tokens": 4096,
    },
    "mistralai/Mistral-Large-3-675B-Instruct-2512": {
        "temperature": 0.2,
        "presence_penalty": 0.5,
        "max_tokens": 4096,
    },
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
        "max_tokens": 4096,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    },
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Reasoning": {
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4": {
        "max_tokens": 4096,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    },
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4-Reasoning": {
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
            },
        },
    },
    "munin-2.0": {
        "temperature": 0.8,
        "max_tokens": 4096,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    },
    "munin-2.0-reasoning": {
        "temperature": 0.8,
        "max_tokens": 8192,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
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

def get_model_name(name: str) -> str:
    return name.split("/")[-1].lower()


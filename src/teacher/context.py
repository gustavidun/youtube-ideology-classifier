import os
from typing import Literal
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from dotenv import load_dotenv
import httpx
from openai import OpenAI
import polars as pl
from pydantic import BaseModel, Field
from tqdm import tqdm

from src.config import OUT_DIR, ROOT, SLANTS_TRAIN
from src.teacher import CONTEXT_MODEL, MODEL_EXTRA_ARGS, teacher_retry

load_dotenv(ROOT / ".env", override=True)

LOCAL_SERVER = True
NUM_WORKERS_CONTEXT = 10 if LOCAL_SERVER else 40

CHUNK_SIZE = 5000
VIDEO_ANALYSIS_PROMPT = """Analyze a single YouTube video to assess its political character.

- Use the channel context to establish the creator's ideological baseline.
- Decode irony, satire, and dog-whistles through that lens.
- Identify Actors: figures, guests, or authorities featured or deferred to.
- Deconstruct Targets & Stances:
  * Extracted Targets: institutions, policies, groups, or ideas discussed (separate from the speakers).
  * Detected Stances: posture (supportive, critical, satirical, oppositional) toward those targets.
- Assign political_saliency [0.0 to 1.0]:
  * 1.0: Highly explicit political commentary.
  * 0.5: Moderate or latent political commentary.
  * 0.0: Completely devoid of political commentary or ideological signaling.
"""

class VideoAnalysis(BaseModel):
    channel_context: str = Field(description="Creator's niche, genre, and known ideological leanings.")
    tone: str = Field(description="Irony, satire, literal framing, clickbait etc.")
    actors: list[str] = Field(description="Actors that appear to feature in the video (e.g. politicians, activists, journalists, corporations etc.)")
    extracted_targets: list[str] = Field(description="Policies, institutions, or groups referenced")
    detected_stances: str = Field(description="Stance toward identified targets")
    functional_intent: str = Field(description="The deeper purpose of the video (e.g. to inform, persuade, entertain, satirize)")
    political_saliency_reasoning: str = Field(description="Brief reasoning on video's political salience.")
    political_saliency: float = Field(description="Political salience of this video (0.0 = apolitical, 1.0 = explicit political commentary)", ge=0.0, le=1.0)

def create_context_client(num_workers: int | None = None):
    pool_size = max(256, num_workers or NUM_WORKERS_CONTEXT)
    http_client = httpx.Client(
        limits=httpx.Limits(max_connections=pool_size, max_keepalive_connections=pool_size),
        timeout=300.0,
    )
    if LOCAL_SERVER:
        return OpenAI(
            base_url="http://localhost:8000/v1",
            api_key="EMPTY",
            http_client=http_client,
        )
    else:
        return OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            http_client=http_client,
        )

def query_model(
        system_prompt: str,
        user_prompt: str,
        response_format,
        client: OpenAI,
        model: str = CONTEXT_MODEL,
        extra_args: dict | None = None,
):
    model_kwargs = dict(MODEL_EXTRA_ARGS.get(model, {}))
    if extra_args:
        model_kwargs.update(extra_args)

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=response_format,
        **model_kwargs,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned empty parsed response")
    return parsed, response.usage

@teacher_retry
def analyze_video(video_data: dict, client: OpenAI, model: str = CONTEXT_MODEL):
    user_prompt = f"""
    Channel: {video_data['channel']}
    Channel Description: {video_data.get('channel_description', '')}
    Title: {video_data['title']}
    Description: {video_data['description']}
    Tags: {video_data['tags']}
    """
    analysis, usage = query_model(
        system_prompt=VIDEO_ANALYSIS_PROMPT,
        user_prompt=user_prompt,
        response_format=VideoAnalysis,
        client=client,
        model=model,
    )
    return {
        "id": video_data.get("id"),
        "title": video_data["title"],
        "channel": video_data["channel"],
        "channel_description": video_data.get("channel_description"),
        "description": video_data.get("description"),
        "tags": video_data.get("tags"),
        "slant": video_data.get("slant"),
        "political_saliency": analysis.political_saliency,
        "analysis_json": analysis.model_dump_json(),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }

def analyze_videos(videos : list[dict], dest : Path, client : OpenAI, model: str = CONTEXT_MODEL, num_workers: int | None = None):
    """Analyze videos in batches and save to dest."""
    workers = num_workers if num_workers is not None else NUM_WORKERS_CONTEXT
    dest.parent.mkdir(parents=True, exist_ok=True)
    df_videos = pl.read_parquet(dest) if dest.exists() else pl.DataFrame()
    if len(df_videos) < len(videos):
        remaining = videos[len(df_videos):]
        for i in range(0, len(remaining), CHUNK_SIZE):
            chunk = remaining[i : i + CHUNK_SIZE]
            analyze_partial = partial(analyze_video, client=client, model=model)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                analyses = list(tqdm(executor.map(analyze_partial, chunk), total=len(chunk), desc=f"Stage 1 chunk {i // CHUNK_SIZE + 1}"))
            df_videos = pl.concat([df_videos, pl.DataFrame(analyses)])
            df_videos.write_parquet(dest)
    print(f"{len(df_videos)} analyzed videos ready in {dest.name}")

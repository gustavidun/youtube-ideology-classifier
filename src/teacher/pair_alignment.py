import itertools
import random
import zlib
from concurrent.futures import ThreadPoolExecutor
import polars as pl
from tqdm import tqdm
from pathlib import Path
from functools import partial

from typing import Literal
from pydantic import BaseModel, Field
from openai import OpenAI

from src.teacher.context import VideoAnalysis, create_context_client, query_model
from src.teacher import DECISION_MODEL,teacher_retry

LOCAL_SERVER = True
NUM_WORKERS_DECISION = 10 if LOCAL_SERVER else 40

CHUNK_SIZE = 1000
PAIRS_PER_VIDEO = 5

Q_ALIGNMENT = {
    "economic_alignment": {
        "type": "score",
        "instructions": "Evaluate ideological alignment of the video-pair on economic/fiscal policy on a continuous scale from -1.0 to 1.0. Focus on underlying worldview alignment even if the specific topics differ.",
        "criteria": [
            "-1.0: Direct Opposition. Diametrically opposed political objectives on fiscal, tax, and labor policy.",
            "-0.5: Moderate Opposition. Substantial conflict on economic policy priorities.",
            "0.0: Neutral / Orthogonal. Economic policy is not relevant, or positions do not conflict.",
            "0.5: Moderate Alignment. Substantial shared economic assumptions.",
            "1.0: Identical Stance. Shared economic assumptions and identical desired outcomes.",
        ],
    },
    "galtan_alignment": {
        "type": "score",
        "instructions": "Evaluate ideological alignment of the video-pair on GAL-TAN (Green/Alternative/Libertarian vs Traditional/Authoritarian/Nationalist) cultural axes on a continuous scale from -1.0 to 1.0. Focus on underlying worldview alignment even if the specific topics differ.",
        "criteria": [
            "-1.0: Direct Opposition. Diametrically opposed cultural, social, and institutional values.",
            "-0.5: Moderate Opposition. Substantial social or cultural disagreement.",
            "0.0: Neutral / Orthogonal. Cultural issues are not relevant, or positions do not conflict.",
            "0.5: Moderate Alignment. Substantial shared cultural or social positioning.",
            "1.0: Identical Stance. Identical social, cultural, and institutional values.",
        ],
    },
    "overall_ideological_alignment": {
        "type": "score",
        "instructions": "Evaluate the overall ideological alignment of the video-pair on a continuous scale from -1.0 to 1.0.",
        "criteria": [
            "-1.0: Direct Opposition. Diametrically opposed ideological viewpoints.",
            "-0.5: Moderate Opposition. Substantial conflict on ideological viewpoints.",
            "0.0: Neutral / Orthogonal. No discernible ideological conflict or alignment.",
            "0.5: Moderate Alignment. Substantial shared ideological viewpoints.",
            "1.0: Identical Stance. Identical ideological viewpoints.",
        ],
    },
}

Q_RANKING = {
    "is_more_right_leaning_economic": {
        "type": "noul",
        "instructions": "Is video A more right-leaning than video B on an economic ideology scale?",
    },
    "is_more_right_leaning_cultural": {
        "type": "noul",
        "instructions": "Is video A more right-leaning than video B on a GAL-TAN (Green/Alternative/Libertarian vs Traditional/Authoritarian/Nationalist) ideology scale?",
    },
    "is_more_right_leaning_overall": {
        "type": "noul",
        "instructions": "Is video A more right-leaning than video B on an overall ideological scale?",
    },
}

Q_ABSOLUTE = {
    "galtan_score": {
        "type": "score",
        "instructions": "Evaluate the GAL-TAN (Green/Alternative/Libertarian vs Traditional/Authoritarian/Nationalist) ideology score of the video on a continuous scale from -1.0 to 1.0.",
        "criteria": [
            "-1.0: Far-left / strongly GAL (progressive, green, libertarian).",
            "-0.5: Center-left / moderately GAL.",
            "0.0: Center / neutral.",
            "0.5: Center-right / moderately TAN.",
            "1.0: Far-right / strongly TAN (traditional, authoritarian, nationalist).",
        ]
    },
    "economic_score": {
        "type": "score",
        "instructions": "Evaluate the economic ideology score of the video on a continuous scale from -1.0 to 1.0.",
        "criteria": [
            "-1.0: Far-left (anti-capitalist, strong redistribution/state control).",
            "-0.5: Center-left (social democratic, pro-welfare/regulation).",
            "0.0: Center / neutral.",
            "0.5: Center-right (pro-market, lower taxes/deregulation).",
            "1.0: Far-right / strongly libertarian free-market.",
        ]
    },
    "overall_score": {
        "type": "score",
        "instructions": "Evaluate the overall ideological score of the video on a continuous scale from -1.0 to 1.0.",
        "criteria": [
            "-1.0: Far-left.",
            "-0.5: Left.",
            "0.0: Center / neutral.",
            "0.5: Right.",
            "1.0: Far-right.",
        ]
    }
}

class AlignmentScoreItem(BaseModel):
    reasoning: str = Field(max_length=300, description="Brief justification.")
    score: float = Field(
        ge=-1.0,
        le=1.0,
        description="Continuous alignment score from -1.0 (direct opposition) to 1.0 (identical stance). Use fine-grained decimal values (e.g., -0.75, -0.2, 0.35), not just the anchor points.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

class AbsoluteScoreItem(BaseModel):
    reasoning: str = Field(max_length=300, description="Brief justification.")
    score: float = Field(
        ge=-1.0,
        le=1.0,
        description="Continuous ideology score from -1.0 (far-left) to 1.0 (far-right). Use fine-grained decimal values (e.g., -0.75, -0.2, 0.35), not just the anchor points.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

class RankingItem(BaseModel):
    reasoning: str = Field(max_length=300, description="Brief justification.")
    choice: Literal["A", "B"] = Field(description='Which video matches the question: "A" or "B"')
    confidence: float = Field(default=1.0, ge=0.5, le=1.0)

class AlignmentAnalysis(BaseModel):
    economic_alignment: AlignmentScoreItem
    galtan_alignment: AlignmentScoreItem
    overall_ideological_alignment: AlignmentScoreItem

class RankingAnalysis(BaseModel):
    economic: RankingItem
    cultural: RankingItem
    overall: RankingItem

class AbsoluteAnalysis(BaseModel):
    galtan_score: AbsoluteScoreItem
    economic_score: AbsoluteScoreItem
    overall_score: AbsoluteScoreItem

def _get_schema(questions: dict):
    if "economic_alignment" in questions:
        return AlignmentAnalysis
    if "is_more_right_leaning_economic" in questions:
        return RankingAnalysis
    return AbsoluteAnalysis

def _chat_api_inference(
    state: str,
    questions: dict,
    client: OpenAI,
    model: str = DECISION_MODEL,
    ask_right: bool = True,
) -> tuple[dict, dict]:
    schema = _get_schema(questions)
    if questions == Q_RANKING:
        direction = "right-leaning" if ask_right else "left-leaning"
        criteria_text = "\n\n".join([
            f'economic:\nWhich video is more {direction} on an economic ideology scale? Answer "A" or "B".',
            f'cultural:\nWhich video is more {direction} on a GAL-TAN (Green/Alternative/Libertarian vs Traditional/Authoritarian/Nationalist) ideology scale? Answer "A" or "B".',
            f'overall:\nWhich video is more {direction} on an overall ideological scale? Answer "A" or "B".',
        ])
    else:
        criteria_text = "\n\n".join(
            f"{q_key}:\n{q_data['instructions']}\n" + "\n".join(q_data.get("criteria", []))
            for q_key, q_data in questions.items()
        )
    user_prompt = f"{state.strip()}\n\n{criteria_text}"

    system_prompt = (
        "Analyze the video and provide structured ratings according to the specified criteria."
        if questions == Q_ABSOLUTE
        else "Analyze the videos and provide structured ratings according to the specified criteria."
    )
    parsed, raw_usage = query_model(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_format=schema,
        client=client,
        model=model,
    )
    usage = {
        "prompt_tokens": raw_usage.prompt_tokens,
        "completion_tokens": raw_usage.completion_tokens,
    }

    ans = {}
    if questions == Q_RANKING:
        for dim in ("economic", "cultural", "overall"):
            val = getattr(parsed, dim)
            is_more_right = (val.choice == "A") if ask_right else (val.choice == "B")
            ans[f"is_more_right_leaning_{dim}"] = {
                "noul": is_more_right,
                "confidence": val.confidence,
            }
    else:
        for q_key in questions:
            val = getattr(parsed, q_key)
            ans[q_key] = {
                "score": val.score,
                "confidence": val.confidence,
            }
    return ans, usage

def create_decision_client(model: str = DECISION_MODEL, num_workers: int | None = None):
    return create_context_client(num_workers=num_workers)

def _format_video_block(label: str, video: dict, analysis: VideoAnalysis | None) -> str:
    lines = [
        f"[{label}]",
        f"Channel: {video['channel']}",
        f"Channel Description: {video.get('channel_description', '')}",
        f"Title: {video['title']}",
        f"Description: {video.get('description', '')}",
        f"Tags: {video.get('tags', '')}",
    ]
    if analysis:
        lines.append(f"Analysis: {analysis.model_dump_json()}")
    return "\n".join(lines)

@teacher_retry
def score_pair(pair: tuple, client, questions = Q_ALIGNMENT, model: str = DECISION_MODEL):
    if questions == Q_ABSOLUTE:
        (video_a, analysis_a), _ = pair
        video_b = None
        state = _format_video_block("VIDEO", video_a, analysis_a)
    else:
        (video_a, analysis_a), (video_b, analysis_b) = pair
        state = (
            _format_video_block("VIDEO A", video_a, analysis_a)
            + "\n\n"
            + _format_video_block("VIDEO B", video_b, analysis_b)
        )

    ask_right = True
    if questions == Q_RANKING and video_b is not None:
        pair_key = f"{video_a.get('id', video_a['title'])}_{video_b.get('id', video_b['title'])}"
        ask_right = (zlib.crc32(pair_key.encode()) % 2) == 0

    ans, usage = _chat_api_inference(state, questions, client, model=model, ask_right=ask_right)

    output = {
        "id_a": video_a.get("id"),
        "id_b": video_b.get("id") if video_b else None,
        "channel_a": video_a.get("channel"),
        "channel_b": video_b.get("channel") if video_b else None,
        "title_a": video_a["title"],
        "title_b": video_b["title"] if video_b else None,
        "slant_a": video_a.get("slant"),
        "slant_b": video_b.get("slant") if video_b else None,
    }

    if questions == Q_ALIGNMENT or questions == Q_ABSOLUTE:
        for q in ans.keys():
            output[q] = round(float(ans[q]["score"]), 4)
            output[f"{q}_confidence"] = round(ans[q].get("confidence", 0.0), 4)

    if questions == Q_RANKING:
        for q in ans.keys():
            output[q] = ans[q]["noul"]
            output[f"{q}_confidence"] = round(ans[q].get("confidence", 0.0), 4)

    if usage:
        output.update({
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        })

    return output

def generate_pairs(videos : list[dict], pairs_per_video = PAIRS_PER_VIDEO) -> list[tuple[dict, dict]]:
    random.seed(42)
    return [
        pair
        for _ in range(pairs_per_video)
        for pair in itertools.pairwise(random.sample(videos, len(videos)))
    ]    

def score_pairs(
    pairs: list[tuple[dict, dict | None]],
    dest: Path,
    client,
    questions=Q_ALIGNMENT,
    model: str = DECISION_MODEL,
    num_workers: int | None = None,
    salience_threshold: float = 0.0,
):
    if salience_threshold > 0.0:
        def _passes(item) -> bool:
            if item is None:
                return True
            video, analysis = item
            sal = video.get("political_saliency")
            if sal is None and analysis is not None:
                sal = analysis.political_saliency
            return sal is None or sal >= salience_threshold

        pairs = [p for p in pairs if _passes(p[0]) and _passes(p[1])]

    workers = num_workers if num_workers is not None else NUM_WORKERS_DECISION
    df_pairs = pl.read_parquet(dest) if dest.exists() else pl.DataFrame()
    start_idx = len(df_pairs)
    remaining_pairs = pairs[start_idx:]

    with tqdm(total=len(pairs), initial=start_idx, desc=f"Scoring pairs ({model})", unit="pair") as pbar:
        for i in range(0, len(remaining_pairs), CHUNK_SIZE):
            chunk = remaining_pairs[i : i + CHUNK_SIZE]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                scored = []
                score_pair_args = partial(score_pair, questions=questions, client=client, model=model)
                for res in executor.map(score_pair_args, chunk):
                    scored.append(res)
                    pbar.update(1)
            chunk_df = pl.DataFrame(scored)
            df_pairs = pl.concat([df_pairs, chunk_df]) if len(df_pairs) > 0 else chunk_df
            df_pairs.write_parquet(dest)

    print(f"\nDone! Saved {len(df_pairs)} pairs to {dest.name}")



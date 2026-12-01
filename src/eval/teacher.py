""" Generate teacher scores on human-labeled test set across conditions (with/without context, ranking, alignment, pointwise estimation etc.) """

import polars as pl
from pathlib import Path

from src.teacher.pair_alignment import generate_pairs, score_pairs, Q_ALIGNMENT, Q_RANKING, Q_ABSOLUTE, create_decision_client
from src.teacher.context import analyze_videos, VideoAnalysis, create_context_client
from src.teacher import get_model_name, CONTEXT_MODEL, DECISION_MODEL
from src.config import DATA_DIR


PAIRS_PER_VIDEO = 5
TEST_ID = "american"
EVAL_PATH = DATA_DIR / "out" / "eval" / "teacher" / TEST_ID

model_names = get_model_name(CONTEXT_MODEL) + "-" + get_model_name(DECISION_MODEL)

EVAL_DEST = EVAL_PATH / f"{model_names}"
CONTEXT_PATH = EVAL_DEST / "human_metadata_with_context.parquet"
HUMAN_METADATA_PATH = DATA_DIR / "human_labels" / "vid_metadata.parquet"

print("Metadata dest: ", CONTEXT_PATH)
print("Human metadata dest: ", HUMAN_METADATA_PATH)
print("Eval dest: ", EVAL_PATH)

CONDITIONS = {
    "context": {
        "ranking": Q_RANKING,
        "absolute": Q_ABSOLUTE,
        "alignment": Q_ALIGNMENT,
    },
    "no_context": {
        "ranking": Q_RANKING,
        "absolute": Q_ABSOLUTE,
        "alignment": Q_ALIGNMENT,
    }
}

CONTEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
human_metadata = pl.read_parquet(HUMAN_METADATA_PATH)

def generate_context():
    if CONTEXT_PATH.exists():
        return pl.read_parquet(CONTEXT_PATH)
    context_client = create_context_client()
    analyze_videos(human_metadata.to_dicts(), CONTEXT_PATH, context_client)
    return pl.read_parquet(CONTEXT_PATH)

if __name__ == "__main__":
    decision_client = create_decision_client()
    for cond in CONDITIONS["context"].keys():
        context = generate_context()
        context = [(v, VideoAnalysis.model_validate_json(v["analysis_json"])) for v in context.to_dicts()]
        pairs = generate_pairs(context, PAIRS_PER_VIDEO)
        score_pairs(pairs, Path(EVAL_DEST / f"context_{cond}.parquet"), decision_client, CONDITIONS["context"][cond])
    
    for cond in CONDITIONS["no_context"].keys():
        metadata = [(v, None) for v in human_metadata.to_dicts()]
        pairs = generate_pairs(metadata, PAIRS_PER_VIDEO)
        score_pairs(pairs, Path(EVAL_DEST / f"no_context_{cond}.parquet"), decision_client, CONDITIONS["no_context"][cond])
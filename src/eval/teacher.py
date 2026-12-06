""" Generate teacher scores on human-labeled test set across conditions (with/without context, ranking, alignment, pointwise estimation etc.) """

import argparse
import polars as pl
from pathlib import Path

from src.teacher.pair_alignment import generate_pairs, score_pairs, Q_ALIGNMENT, Q_RANKING, Q_ABSOLUTE, create_decision_client
from src.teacher.context import analyze_videos, VideoAnalysis, create_context_client
from src.teacher import get_model_name, CONTEXT_MODEL, DECISION_MODEL, LOCAL_SERVER
from src.config import DATA_DIR
import src.teacher.pair_alignment as pa
import src.teacher.context as pc

PAIRS_PER_VIDEO = 10
TEST_ID = "american"
HUMAN_METADATA_PATH = DATA_DIR / "human_labels" / "american.parquet"

parser = argparse.ArgumentParser()
parser.add_argument("--context_model", default=CONTEXT_MODEL)
parser.add_argument("--decision_model", default=DECISION_MODEL)
parser.add_argument("--test_id", default=TEST_ID)
parser.add_argument("--human_metadata", default=HUMAN_METADATA_PATH)
parser.add_argument("--local", action=argparse.BooleanOptionalAction, default=LOCAL_SERVER)
parser.add_argument("--num_workers", type=int, default=None, help="Number of concurrent worker threads")
args, _ = parser.parse_known_args()

pa.LOCAL_SERVER = args.local
pc.LOCAL_SERVER = args.local

model_names = get_model_name(args.context_model) + "-" + get_model_name(args.decision_model)
EVAL_PATH = DATA_DIR / "out" / "eval" / "teacher" / args.test_id
EVAL_DEST = EVAL_PATH / f"{model_names}"
CONTEXT_PATH = EVAL_DEST / "human_metadata_with_context.parquet"

print("Metadata dest: ", CONTEXT_PATH)
print("Human metadata dest: ", args.human_metadata)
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
human_metadata = pl.read_parquet(args.human_metadata)

def generate_context():
    if CONTEXT_PATH.exists():
        return pl.read_parquet(CONTEXT_PATH)
    context_client = create_context_client(num_workers=args.num_workers)
    analyze_videos(human_metadata.to_dicts(), CONTEXT_PATH, context_client, model=args.context_model, num_workers=args.num_workers)
    return pl.read_parquet(CONTEXT_PATH)

if __name__ == "__main__":
    decision_client = create_decision_client(model=args.decision_model, num_workers=args.num_workers)
    for cond in CONDITIONS["context"].keys():
        context = generate_context()
        context = [(v, VideoAnalysis.model_validate_json(v["analysis_json"])) for v in context.to_dicts()]
        pairs = [(item, None) for item in context] if cond == "absolute" else generate_pairs(context, PAIRS_PER_VIDEO)
        score_pairs(pairs, Path(EVAL_DEST / f"context_{cond}.parquet"), decision_client, CONDITIONS["context"][cond], model=args.decision_model, num_workers=args.num_workers)
    
    for cond in CONDITIONS["no_context"].keys():
        metadata = [(v, None) for v in human_metadata.to_dicts()]
        pairs = [(item, None) for item in metadata] if cond == "absolute" else generate_pairs(metadata, PAIRS_PER_VIDEO)
        score_pairs(pairs, Path(EVAL_DEST / f"no_context_{cond}.parquet"), decision_client, CONDITIONS["no_context"][cond], model=args.decision_model, num_workers=args.num_workers)

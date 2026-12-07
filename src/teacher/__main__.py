import argparse
from pathlib import Path
import polars as pl
from typing import get_args

from src.config import OUT_DIR, SLANTS_TRAIN
from src.teacher import DECISION_MODEL, CONTEXT_MODEL, C_MODELS, D_MODELS, LOCAL_SERVER
import src.teacher.pair_alignment as pa
import src.teacher.context as pc

def main():
    parser = argparse.ArgumentParser(description="Generate context and pairwise predictions.")
    parser.add_argument("--mode", choices=["context", "pairs", "absolute"], required=True, help="Mode to run")
    parser.add_argument("--videos_path", default=str(SLANTS_TRAIN), required=False)
    parser.add_argument("--context_path", default="context.parquet", required=False)
    parser.add_argument("--out_path", default="pair_similarity.parquet", required=False)
    parser.add_argument("--overwrite", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--context_model", default=CONTEXT_MODEL, required=False)
    parser.add_argument("--decision_model", default=DECISION_MODEL, required=False)
    parser.add_argument("--local", action=argparse.BooleanOptionalAction, default=LOCAL_SERVER)
    parser.add_argument("--num_workers", type=int, default=None, help="Number of concurrent worker threads")
    parser.add_argument("--salience_threshold", type=float, default=0.0, help="Minimum political_saliency to include (0.0 = no filtering)")
    
    args_cli = parser.parse_args()

    if args_cli.decision_model not in get_args(D_MODELS):
        raise Exception(f"Decision model '{args_cli.decision_model}' not in supported models {get_args(D_MODELS)}.")

    if args_cli.context_model not in get_args(C_MODELS):
        raise Exception(f"Context model '{args_cli.context_model}' not in supported models {get_args(C_MODELS)}.")

    pa.LOCAL_SERVER = args_cli.local
    pc.LOCAL_SERVER = args_cli.local

    decision_client = pa.create_decision_client(model=args_cli.decision_model, num_workers=args_cli.num_workers)
    context_client = pc.create_context_client(num_workers=args_cli.num_workers)

    if args_cli.mode == "context":
        filter_parquet = OUT_DIR / args_cli.context_path
        filter_parquet.parent.mkdir(parents=True, exist_ok=True)

        if filter_parquet.exists() and not args_cli.overwrite:
            raise Exception(f"Out file {filter_parquet} exists and overwrite is set to False.")

        videos_path = Path(args_cli.videos_path)
        df_raw = (
            pl.read_parquet(videos_path)
            if videos_path.suffix == ".parquet"
            else pl.read_csv(videos_path, ignore_errors=True)
        )
        wanted_cols = ["id", "title", "channel", "channel_description", "description", "tags", "slant"]
        select_cols = [c for c in wanted_cols if c in df_raw.columns]
        videos = (
            df_raw
            .select(select_cols)
            .filter(pl.col("id").str.contains(r"^[A-Za-z0-9_-]{11}$"))
            .unique(subset=["id"], keep="first")
            .to_dicts()
        )
        pc.analyze_videos(videos, filter_parquet, context_client, model=args_cli.context_model, num_workers=args_cli.num_workers)

    elif args_cli.mode in ("pairs", "absolute"):
        context = OUT_DIR / args_cli.context_path
        out_parquet = OUT_DIR / args_cli.out_path
        out_parquet.parent.mkdir(parents=True, exist_ok=True)

        if out_parquet.exists() and not args_cli.overwrite:
            raise Exception(f"Out file {out_parquet} exists and overwrite is set to False.")

        df_videos = pl.read_parquet(context)
        political_records = df_videos.filter(pl.col("political_saliency") >= args_cli.salience_threshold).to_dicts()
        print(f"Loaded {len(political_records)} / {len(df_videos)} videos from {context.name} (salience >= {args_cli.salience_threshold}).")

        political = [(v, pc.VideoAnalysis.model_validate_json(v["analysis_json"])) for v in political_records]

        if args_cli.mode == "pairs":
            pairs = pa.generate_pairs(political)
            questions = pa.Q_RANKING
        else:
            pairs = [(item, None) for item in political]
            questions = pa.Q_ABSOLUTE

        pa.score_pairs(pairs, out_parquet, decision_client, questions=questions, model=args_cli.decision_model, num_workers=args_cli.num_workers)


if __name__ == "__main__":
    main()

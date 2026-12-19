"""Run student model inference on human validation, eval (test), and train splits."""

import argparse
from pathlib import Path

import polars as pl

from src.config import DATA_DIR, OUT_DIR
from src.inference import load_linear_heads, load_model, resolve_model_dir, score_texts
from src.wrangle import build_assembled_text


def _unique_split_videos(split_path: Path) -> pl.DataFrame:
    """Extract unique (id, text) rows across all *_ranked.parquet files in a split directory."""
    frames = []
    for p in sorted(split_path.glob("*_ranked.parquet")):
        df = pl.read_parquet(p, columns=["id_a", "id_b", "sentence1", "sentence2"])
        frames.append(df.select(pl.col("id_a").cast(pl.String).alias("id"), pl.col("sentence1").alias("text")))
        frames.append(df.select(pl.col("id_b").cast(pl.String).alias("id"), pl.col("sentence2").alias("text")))
    if not frames:
        return pl.DataFrame(schema={"id": pl.String, "text": pl.String})
    return pl.concat(frames).drop_nulls().unique(subset=["id"], maintain_order=True)


def _score_and_save(model, heads, ids: list[str], texts: list[str], out_path: Path, batch_size: int) -> None:
    scores = score_texts(model, heads, texts, batch_size=batch_size)
    df_scores = pl.DataFrame({"id_a": ids, **scores})
    df_scores.write_parquet(out_path)
    print(f"Saved {len(df_scores):,} video scores to {out_path}")


def run_student_inference(
    model_name: str,
    test_id: str = "danish_updated",
    human_metadata: Path | None = None,
    split_dir: Path | None = None,
    batch_size: int = 64,
) -> Path:
    resolved_name = resolve_model_dir(model_name).name
    out_dir = DATA_DIR / "out" / "eval" / "student" / test_id / resolved_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_name)
    heads = load_linear_heads(model_name)

    # 1. Human validation set
    metadata_path = Path(human_metadata) if human_metadata else DATA_DIR / "human_labels" / f"{test_id}.parquet"
    df_meta = build_assembled_text(pl.read_parquet(metadata_path))
    _score_and_save(
        model, heads,
        df_meta["id"].cast(pl.String).to_list(),
        df_meta["assembled_text"].to_list(),
        out_dir / "scores.parquet",
        batch_size,
    )

    # 2. Teacher eval (test) and train splits
    splits_root = Path(split_dir) if split_dir else OUT_DIR / "splits" / test_id
    for split in ("test", "train"):
        split_path = splits_root / split
        if not split_path.exists():
            print(f"Skipping {split} split: missing {split_path}")
            continue
        df_split = _unique_split_videos(split_path)
        if df_split.is_empty():
            print(f"Skipping {split} split: no *_ranked.parquet files in {split_path}")
            continue
        _score_and_save(
            model, heads,
            df_split["id"].to_list(),
            df_split["text"].to_list(),
            out_dir / f"{split}_scores.parquet",
            batch_size,
        )

    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Run student model inference on human validation, eval, and train splits.")
    parser.add_argument("--model", required=True, help="Model directory name under models/ or full path")
    parser.add_argument("--test_id", default="danish_updated", help="Human validation / split ID")
    parser.add_argument("--human_metadata", default=None, help="Optional override path to human metadata parquet")
    parser.add_argument("--split_dir", default=None, help="Optional override path to train/test split directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size")
    args = parser.parse_args()

    run_student_inference(
        model_name=args.model,
        test_id=args.test_id,
        human_metadata=args.human_metadata,
        split_dir=args.split_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import polars as pl
from datasets import Dataset
from src.config import OUT_DIR

CONFIDENCE_THRESHOLD = 0.3
TEST_SIZE = 0.1
SEED = 42


def process_and_split(df: pl.DataFrame, name: str, out_dir: Path = OUT_DIR):
    """Converts Polars to HF Dataset, splits deterministically, and saves."""
    hf_dataset = Dataset(df.to_arrow())
    
    split_dataset = hf_dataset.train_test_split(test_size=TEST_SIZE, seed=SEED)
    
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "test").mkdir(parents=True, exist_ok=True)
    
    split_dataset["train"].to_parquet(out_dir / "train" / f"{name}.parquet")
    split_dataset["test"].to_parquet(out_dir / "test" / f"{name}.parquet")
    
    print(f"{name.capitalize()}: {len(split_dataset['train'])} train, {len(split_dataset['test'])} test")

def wrangle_pairs(pairs: pl.DataFrame, context: pl.DataFrame):
    pairs = pairs.join(
        context.select(["id", "assembled_text"]), 
        left_on="id_a", 
        right_on="id", 
        how="left"
    ).rename({"assembled_text": "sentence1"})

    pairs = pairs.join(
        context.select(["id", "assembled_text"]), 
        left_on="id_b", 
        right_on="id", 
        how="left"
    ).rename({"assembled_text": "sentence2"})
    return pairs

def filter_pairs(
    pairs: pl.DataFrame,
    score_cols: list = ["economic_alignment", "galtan_alignment", "overall_ideological_alignment"],
    confidence_cols: list = ["economic_confidence", "galtan_confidence", "overall_ideological_confidence"]
):
    if confidence_cols:
        for col in confidence_cols:
            pairs = pairs.filter(pl.col(col) >= CONFIDENCE_THRESHOLD)

    economic = (
        pairs
        .select(["sentence1", "sentence2", score_cols[0]])
        .drop_nulls()
        .rename({score_cols[0]: "score"})
    )
    galtan = (
        pairs
        .select(["sentence1", "sentence2", score_cols[1]])
        .drop_nulls()
        .rename({score_cols[1]: "score"})
    )
    overall = (
        pairs
        .select(["sentence1", "sentence2", score_cols[2]])
        .drop_nulls()
        .rename({score_cols[2]: "score"})
    )
    return economic, galtan, overall

def wrangle_absolute(absolute: pl.DataFrame, context: pl.DataFrame):
    return absolute.join(
        context.select(["id", "assembled_text"]),
        left_on="id_a",
        right_on="id",
        how="left",
    ).rename({"assembled_text": "sentence"})


def filter_absolute(
    absolute: pl.DataFrame,
    score_cols: list = ["economic_score", "galtan_score", "overall_score"],
):
    return tuple(
        absolute.select(["sentence", col]).drop_nulls().rename({col: "score"})
        for col in score_cols
    )


def build_assembled_text(context: pl.DataFrame) -> pl.DataFrame:
    parts = [pl.lit("Channel: "), pl.col("channel").fill_null(""), pl.lit("\n")]
    if "channel_description" in context.columns:
        parts.extend([pl.lit("Channel Description: "), pl.col("channel_description").fill_null(""), pl.lit("\n")])
    parts.extend([
        pl.lit("Title: "), pl.col("title").fill_null(""), pl.lit("\n"),
        pl.lit("Description: "), pl.col("description").fill_null(""), pl.lit("\n"),
        pl.lit("Tags: "), pl.col("tags").cast(pl.String).fill_null(""),
    ])
    return context.with_columns(assembled_text=pl.concat_str(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wrangle teacher outputs into train/test splits.")
    parser.add_argument("--split_dir", type=Path, default=OUT_DIR, help="Directory containing context/label parquets and output train/test folders")
    args = parser.parse_args()

    split_dir = args.split_dir
    context = build_assembled_text(pl.read_parquet(split_dir / "context.parquet"))

    pairs_ranked_path = split_dir / "pair_ranked.parquet"
    if pairs_ranked_path.exists():
        pairs_ranked = wrangle_pairs(pl.read_parquet(pairs_ranked_path), context)
        economic_ranked, galtan_ranked, overall_ranked = filter_pairs(
            pairs_ranked,
            score_cols=["is_more_right_leaning_economic", "is_more_right_leaning_cultural", "is_more_right_leaning_overall"],
            confidence_cols=[],
        )
        process_and_split(economic_ranked, "economic_ranked", out_dir=split_dir)
        process_and_split(galtan_ranked, "galtan_ranked", out_dir=split_dir)
        process_and_split(overall_ranked, "overall_ranked", out_dir=split_dir)

    absolute_path = split_dir / "absolute.parquet"
    if absolute_path.exists():
        absolute_df = wrangle_absolute(pl.read_parquet(absolute_path), context)
        economic_abs, galtan_abs, overall_abs = filter_absolute(absolute_df)
        process_and_split(economic_abs, "economic_absolute", out_dir=split_dir)
        process_and_split(galtan_abs, "galtan_absolute", out_dir=split_dir)
        process_and_split(overall_abs, "overall_absolute", out_dir=split_dir)
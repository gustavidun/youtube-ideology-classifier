import argparse
from pathlib import Path
import numpy as np
import polars as pl
from src.config import DATA_DIR, OUT_DIR

CONFIDENCE_THRESHOLD = 0.3
TEST_SIZE = 0.1
SEED = 42


def load_excluded_ids(split_dir: Path, exclude_eval: Path | None) -> set[str]:
    """Load human-evaluation video IDs to exclude from train/test splits."""
    if exclude_eval is None:
        candidate = DATA_DIR / "human_labels" / f"{split_dir.name}.parquet"
        if not candidate.exists():
            return set()
        exclude_eval = candidate

    df_eval = pl.read_parquet(exclude_eval)
    id_col = "id" if "id" in df_eval.columns else "video_id"
    ids = set(df_eval[id_col].drop_nulls().cast(pl.String).to_list())
    print(f"Excluding {len(ids)} human-eval video IDs from {exclude_eval.name}")
    return ids


def split_video_ids(
    context: pl.DataFrame,
    exclude_ids: set[str],
    split_by: str = "video",
    test_size: float = TEST_SIZE,
    seed: int = SEED,
) -> tuple[set[str], set[str]]:
    """Create a deterministic, leak-free train/test split over video IDs (or channels)."""
    clean = context.filter(~pl.col("id").cast(pl.String).is_in(exclude_ids))
    rng = np.random.default_rng(seed)

    if split_by == "channel" and "channel" in clean.columns:
        groups = sorted(clean["channel"].fill_null("").unique().to_list())
        perm = rng.permutation(len(groups))
        n_test = max(1, int(round(len(groups) * test_size)))
        test_groups = {groups[i] for i in perm[:n_test]}
        test_ids = set(clean.filter(pl.col("channel").fill_null("").is_in(test_groups))["id"].cast(pl.String).to_list())
        train_ids = set(clean.filter(~pl.col("channel").fill_null("").is_in(test_groups))["id"].cast(pl.String).to_list())
    else:
        ids = sorted(clean["id"].drop_nulls().cast(pl.String).unique().to_list())
        perm = rng.permutation(len(ids))
        n_test = max(1, int(round(len(ids) * test_size)))
        test_ids = {ids[i] for i in perm[:n_test]}
        train_ids = {ids[i] for i in perm[n_test:]}

    assert train_ids.isdisjoint(test_ids), "Train and test video IDs overlap!"
    assert train_ids.isdisjoint(exclude_ids) and test_ids.isdisjoint(exclude_ids), "Human eval IDs leaked into splits!"
    print(f"Video split ({split_by}-level): {len(train_ids)} train videos, {len(test_ids)} test videos")
    return train_ids, test_ids


def save_split(train_df: pl.DataFrame, test_df: pl.DataFrame, name: str, out_dir: Path):
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "test").mkdir(parents=True, exist_ok=True)
    train_df.write_parquet(out_dir / "train" / f"{name}.parquet")
    test_df.write_parquet(out_dir / "test" / f"{name}.parquet")
    print(f"  {name}: {len(train_df)} train, {len(test_df)} test")


def wrangle_pairs(pairs: pl.DataFrame, context: pl.DataFrame) -> pl.DataFrame:
    ctx_text = context.select(["id", "assembled_text"])
    pairs = pairs.join(
        ctx_text,
        left_on="id_a",
        right_on="id",
        how="left",
    ).rename({"assembled_text": "sentence1"})

    pairs = pairs.join(
        ctx_text,
        left_on="id_b",
        right_on="id",
        how="left",
    ).rename({"assembled_text": "sentence2"})
    return pairs


def split_pair_df(
    pairs: pl.DataFrame, train_ids: set[str], test_ids: set[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep only pure train-train and test-test pairs (drop cross-split & excluded pairs)."""
    id_a = pl.col("id_a").cast(pl.String)
    id_b = pl.col("id_b").cast(pl.String)
    train_df = pairs.filter(id_a.is_in(train_ids) & id_b.is_in(train_ids))
    test_df = pairs.filter(id_a.is_in(test_ids) & id_b.is_in(test_ids))
    return train_df, test_df


def wrangle_absolute(absolute: pl.DataFrame, context: pl.DataFrame) -> pl.DataFrame:
    return absolute.join(
        context.select(["id", "assembled_text"]),
        left_on="id_a",
        right_on="id",
        how="left",
    ).rename({"assembled_text": "sentence"})


def split_single_df(
    df: pl.DataFrame, train_ids: set[str], test_ids: set[str], id_col: str = "id_a"
) -> tuple[pl.DataFrame, pl.DataFrame]:
    vid = pl.col(id_col).cast(pl.String)
    return df.filter(vid.is_in(train_ids)), df.filter(vid.is_in(test_ids))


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


def main():
    parser = argparse.ArgumentParser(description="Wrangle teacher outputs into leak-free train/test splits.")
    parser.add_argument(
        "--split_dir",
        type=Path,
        default=OUT_DIR,
        help="Directory containing context/label parquets and output train/test folders",
    )
    parser.add_argument(
        "--exclude_eval",
        type=Path,
        default=None,
        help="Human-eval parquet whose video IDs should be excluded (auto-detected from data/human_labels/<split_dir.name>.parquet if omitted)",
    )
    parser.add_argument(
        "--no_exclude_eval",
        action="store_true",
        help="Disable automatic exclusion of human-eval video IDs",
    )
    parser.add_argument(
        "--split_by",
        choices=["video", "channel"],
        default="video",
        help="Entity level for train/test splitting (default: video)",
    )
    args = parser.parse_args()

    split_dir = args.split_dir
    context = build_assembled_text(pl.read_parquet(split_dir / "context.parquet"))
    exclude_ids = set() if args.no_exclude_eval else load_excluded_ids(split_dir, args.exclude_eval)
    train_ids, test_ids = split_video_ids(context, exclude_ids, split_by=args.split_by)

    # 1. Pairwise ranking (+ alignment inside pair_ranked)
    pairs_ranked_path = split_dir / "pair_ranked.parquet"
    if pairs_ranked_path.exists():
        pairs_ranked = wrangle_pairs(pl.read_parquet(pairs_ranked_path), context)
        train_pairs, test_pairs = split_pair_df(pairs_ranked, train_ids, test_ids)

        multi_cols = [
            c for c in [
                "id_a",
                "id_b",
                "sentence1",
                "sentence2",
                "is_more_right_leaning_economic",
                "is_more_right_leaning_economic_confidence",
                "is_more_right_leaning_cultural",
                "is_more_right_leaning_cultural_confidence",
                "is_more_right_leaning_overall",
                "is_more_right_leaning_overall_confidence",
                "alignment",
                "alignment_confidence",
            ]
            if c in train_pairs.columns
        ]
        save_split(
            train_pairs.select(multi_cols).drop_nulls(subset=["sentence1", "sentence2"]),
            test_pairs.select(multi_cols).drop_nulls(subset=["sentence1", "sentence2"]),
            "pair_ranked",
            split_dir,
        )

        axis_specs = [
            ("economic_ranked", "is_more_right_leaning_economic", "is_more_right_leaning_economic_confidence"),
            ("galtan_ranked", "is_more_right_leaning_cultural", "is_more_right_leaning_cultural_confidence"),
            ("overall_ranked", "is_more_right_leaning_overall", "is_more_right_leaning_overall_confidence"),
            ("alignment", "alignment", "alignment_confidence"),
        ]
        for out_name, score_col, conf_col in axis_specs:
            if score_col not in train_pairs.columns:
                continue
            cols = ["id_a", "id_b", "sentence1", "sentence2", score_col]
            rename_map = {score_col: "score"}
            if conf_col in train_pairs.columns:
                cols.append(conf_col)
                rename_map[conf_col] = "confidence"
            save_split(
                train_pairs.select(cols).drop_nulls(subset=["sentence1", "sentence2", score_col]).rename(rename_map),
                test_pairs.select(cols).drop_nulls(subset=["sentence1", "sentence2", score_col]).rename(rename_map),
                out_name,
                split_dir,
            )

    # 2. Absolute scores
    absolute_path = split_dir / "absolute.parquet"
    if absolute_path.exists():
        absolute_df = wrangle_absolute(pl.read_parquet(absolute_path), context)
        train_abs, test_abs = split_single_df(absolute_df, train_ids, test_ids, id_col="id_a")

        abs_multi_cols = [
            c for c in [
                "id_a",
                "sentence",
                "economic_score",
                "economic_score_confidence",
                "galtan_score",
                "galtan_score_confidence",
                "overall_score",
                "overall_score_confidence",
            ]
            if c in train_abs.columns
        ]
        save_split(
            train_abs.select(abs_multi_cols).drop_nulls(subset=["sentence"]).rename({"id_a": "id"}),
            test_abs.select(abs_multi_cols).drop_nulls(subset=["sentence"]).rename({"id_a": "id"}),
            "absolute",
            split_dir,
        )

        for out_name, score_col, conf_col in [
            ("economic_absolute", "economic_score", "economic_score_confidence"),
            ("galtan_absolute", "galtan_score", "galtan_score_confidence"),
            ("overall_absolute", "overall_score", "overall_score_confidence"),
        ]:
            if score_col not in train_abs.columns:
                continue
            cols = ["id_a", "sentence", score_col]
            rename_map = {"id_a": "id", score_col: "score"}
            if conf_col in train_abs.columns:
                cols.append(conf_col)
                rename_map[conf_col] = "confidence"
            save_split(
                train_abs.select(cols).drop_nulls(subset=["sentence", score_col]).rename(rename_map),
                test_abs.select(cols).drop_nulls(subset=["sentence", score_col]).rename(rename_map),
                out_name,
                split_dir,
            )


if __name__ == "__main__":
    main()

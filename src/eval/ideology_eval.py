"""Ideology pairwise (Bradley-Terry) and absolute evaluation against human labels."""

from pathlib import Path
import choix
import numpy as np
import pandas as pd
from scipy.stats import bootstrap

from src.eval import format_model_name

METHOD_SPECS = [
    (
        "ranking",
        "Ranking (BT)",
        "Ranking",
        [("Overall", "is_more_right_leaning_overall"), ("Economic", "is_more_right_leaning_economic"), ("GAL-TAN", "is_more_right_leaning_cultural")],
    ),
    (
        "absolute",
        "Absolute (Direct)",
        "Absolute",
        [("Overall", "overall_score"), ("Economic", "economic_score"), ("GAL-TAN", "galtan_score")],
    ),
]


def fit_bradley_terry(df_rank: pd.DataFrame, col: str, reg: float = 0.01) -> dict[str, float]:
    """Fit an L2-regularized Bradley-Terry model on pairwise comparisons."""
    df_valid = df_rank.dropna(subset=["id_a", "id_b", col])
    if df_valid.empty:
        return {}
    ids = pd.Index(pd.concat([df_valid["id_a"], df_valid["id_b"]]).unique())
    idx_a, idx_b = ids.get_indexer(df_valid["id_a"]), ids.get_indexer(df_valid["id_b"])
    pairs = [(a, b) if w else (b, a) for a, b, w in zip(idx_a, idx_b, df_valid[col])]
    return dict(zip(ids, choix.opt_pairwise(len(ids), pairs, alpha=reg)))


def _pair_correct_series(score_dict: dict, human_labels: pd.DataFrame) -> pd.Series:
    df_eval = human_labels.assign(
        human_label=human_labels["human_label"].replace({"bottom": "bot"}),
        top=human_labels["top_video_id"].map(score_dict),
        bot=human_labels["bottom_video_id"].map(score_dict),
    ).dropna(subset=["top", "bot", "human_label"])
    if df_eval.empty:
        return pd.Series(dtype=float)

    pred_is_top = (df_eval["top"] > df_eval["bot"]) == (
        df_eval["category_name"] == "Which video is more right leaning?"
    )
    correct = (df_eval["human_label"] == np.where(pred_is_top, "top", "bot")).astype(float)
    return pd.Series(correct.to_numpy(), index=df_eval.index)


def _bootstrap_mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    ci = bootstrap((values,), np.mean, n_resamples=1000, batch=100, method="percentile", random_state=42).confidence_interval
    return round(float(values.mean()), 2), round(float(ci.low), 2), round(float(ci.high), 2)


def evaluate_ideology_dir(test_dir: Path, human_labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records, pair_series = [], []
    for m_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        model_name = format_model_name(m_dir.name)
        for suffix, method, short_method, dims in METHOD_SPECS:
            for ctx, ctx_label in [("context", "With Context"), ("no_context", "No Context")]:
                p = m_dir / f"{ctx}_{suffix}.parquet"
                if not p.exists():
                    continue
                df = pd.read_parquet(p)
                for dim, col in dims:
                    if col not in df.columns:
                        continue
                    scores = fit_bradley_terry(df, col) if suffix == "ranking" else df.groupby("id_a")[col].mean().to_dict()
                    correct = _pair_correct_series(scores, human_labels)
                    if correct.empty:
                        continue
                    acc, lo, hi = _bootstrap_mean_ci(correct.to_numpy() * 100.0)
                    records.append({
                        "Model": model_name,
                        "Method": method,
                        "Dimension": dim,
                        "Context": ctx_label,
                        "Setup": f"{model_name}  |  {short_method} ({dim})",
                        "Accuracy (%)": acc,
                        "CI Low (%)": lo,
                        "CI High (%)": hi,
                        "Pairs": len(correct),
                    })
                    pair_series.append((model_name, method, ctx_label, correct))

    agg_records = []
    for group_name, idx in [("Context", 2), ("Method", 1)]:
        grouped: dict[tuple[str, str], list[pd.Series]] = {}
        for item in pair_series:
            grouped.setdefault((item[0], item[idx]), []).append(item[3])
        for (model_name, cond), series_list in grouped.items():
            acc, lo, hi = _bootstrap_mean_ci(pd.concat(series_list, axis=1).mean(axis=1).dropna().to_numpy() * 100.0)
            agg_records.append({
                "Model": model_name,
                "Group": group_name,
                "Condition": cond,
                "Accuracy (%)": acc,
                "CI Low (%)": lo,
                "CI High (%)": hi,
            })

    return pd.DataFrame(records), pd.DataFrame(agg_records)


def _teacher_pair_correct_series(score_dict: dict, pairs_df: pd.DataFrame) -> pd.Series:
    df_eval = pairs_df.assign(
        a=pairs_df["id_a"].astype(str).map(score_dict),
        b=pairs_df["id_b"].astype(str).map(score_dict),
    ).dropna(subset=["a", "b", "score"])
    if df_eval.empty:
        return pd.Series(dtype=float)
    correct = ((df_eval["a"] > df_eval["b"]) == df_eval["score"].astype(bool)).astype(float)
    return pd.Series(correct.to_numpy(), index=df_eval.index)


def evaluate_student_dir(
    test_dir: Path,
    human_labels: pd.DataFrame,
    split_dir: Path | None = None,
) -> pd.DataFrame:
    dims = [
        ("Overall", "overall_score", "overall_ranked"),
        ("Economic", "economic_score", "economic_ranked"),
        ("GAL-TAN", "galtan_score", "galtan_ranked"),
    ]
    split_cache: dict[tuple[str, str], pd.DataFrame] = {}
    records = []

    for m_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        # 1. Human validation
        human_scores_path = m_dir / "scores.parquet"
        if human_scores_path.exists():
            df = pd.read_parquet(human_scores_path)
            for dim, col, _ in dims:
                if col not in df.columns:
                    continue
                correct = _pair_correct_series(dict(zip(df["id_a"], df[col])), human_labels)
                if correct.empty:
                    continue
                acc, lo, hi = _bootstrap_mean_ci(correct.to_numpy() * 100.0)
                records.append({
                    "Model": m_dir.name, "Dimension": dim, "Split": "Human",
                    "Accuracy (%)": acc, "CI Low (%)": lo, "CI High (%)": hi, "Pairs": len(correct),
                })

        # 2. Teacher eval (test) & train splits
        if split_dir is None:
            continue
        for split_key, split_label in [("test", "Teacher Eval"), ("train", "Teacher Train")]:
            scores_path = m_dir / f"{split_key}_scores.parquet"
            if not scores_path.exists():
                continue
            df = pd.read_parquet(scores_path)
            for dim, col, task in dims:
                if col not in df.columns:
                    continue
                pairs_path = split_dir / split_key / f"{task}.parquet"
                if not pairs_path.exists():
                    continue
                if (split_key, task) not in split_cache:
                    split_cache[(split_key, task)] = pd.read_parquet(pairs_path, columns=["id_a", "id_b", "score"])
                correct = _teacher_pair_correct_series(dict(zip(df["id_a"], df[col])), split_cache[(split_key, task)])
                if correct.empty:
                    continue
                acc, lo, hi = _bootstrap_mean_ci(correct.to_numpy() * 100.0)
                records.append({
                    "Model": m_dir.name, "Dimension": dim, "Split": split_label,
                    "Accuracy (%)": acc, "CI Low (%)": lo, "CI High (%)": hi, "Pairs": len(correct),
                })

    return pd.DataFrame(records)

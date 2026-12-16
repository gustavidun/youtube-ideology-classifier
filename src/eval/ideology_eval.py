"""Ideology pairwise (Bradley-Terry) and absolute evaluation against human labels."""

from pathlib import Path
import choix
import numpy as np
import pandas as pd
from scipy.stats import bootstrap

from src.eval import format_model_name


def fit_bradley_terry(df_rank: pd.DataFrame, col: str, reg: float = 0.01) -> dict[str, float]:
    """Fit an L2-regularized Bradley-Terry model on pairwise comparisons."""
    df_valid = df_rank.dropna(subset=["id_a", "id_b", col])
    if df_valid.empty:
        return {}

    ids = pd.Index(pd.concat([df_valid["id_a"], df_valid["id_b"]]).unique())
    idx_a, idx_b = ids.get_indexer(df_valid["id_a"]), ids.get_indexer(df_valid["id_b"])
    pairs = [(a, b) if w else (b, a) for a, b, w in zip(idx_a, idx_b, df_valid[col])]
    theta = choix.opt_pairwise(len(ids), pairs, alpha=reg)
    return dict(zip(ids, theta))


def evaluate_scores(score_dict: dict, human_labels: pd.DataFrame) -> tuple[float, float, float, int]:
    df_eval = human_labels.assign(
        human_label=human_labels["human_label"].replace({"bottom": "bot"}),
        top=human_labels["top_video_id"].map(score_dict),
        bot=human_labels["bottom_video_id"].map(score_dict),
    ).dropna(subset=["top", "bot", "human_label"])
    if df_eval.empty:
        return 0.0, 0.0, 0.0, 0

    pred_is_top = (df_eval["top"] > df_eval["bot"]) == (
        df_eval["category_name"] == "Which video is more right leaning?"
    )
    correct = (df_eval["human_label"] == np.where(pred_is_top, "top", "bot")).to_numpy(dtype=float)
    ci = bootstrap((correct,), np.mean, n_resamples=1000, method="percentile", random_state=42).confidence_interval
    return round(correct.mean() * 100, 2), round(ci.low * 100, 2), round(ci.high * 100, 2), len(correct)


def evaluate_ideology_dir(test_dir: Path, human_labels: pd.DataFrame) -> pd.DataFrame:
    records = []
    for m_dir in sorted(test_dir.iterdir()):
        if not m_dir.is_dir():
            continue
        model_name = format_model_name(m_dir.name)

        # 1. Ranking (Bradley-Terry)
        for ctx in ["context", "no_context"]:
            p = m_dir / f"{ctx}_ranking.parquet"
            if not p.exists():
                continue
            df_rank = pd.read_parquet(p)
            for dim in ["overall", "economic", "cultural"]:
                col = f"is_more_right_leaning_{dim}"
                if col not in df_rank.columns:
                    continue
                scores = fit_bradley_terry(df_rank, col)
                acc, ci_low, ci_high, pairs = evaluate_scores(scores, human_labels)
                records.append({
                    "Model": model_name,
                    "Method": "Ranking (BT)",
                    "Dimension": dim.title(),
                    "Context": "With Context" if ctx == "context" else "No Context",
                    "Setup": f"{model_name}  |  Ranking ({dim.title()})",
                    "Accuracy (%)": acc,
                    "CI Low (%)": ci_low,
                    "CI High (%)": ci_high,
                    "Pairs": pairs,
                })

        # 2. Absolute (Direct)
        for ctx in ["context", "no_context"]:
            p = m_dir / f"{ctx}_absolute.parquet"
            if not p.exists():
                continue
            df_abs = pd.read_parquet(p)
            dims = [
                ("Overall", "overall_score"),
                ("Economic", "economic_score"),
                ("Cultural", "galtan_score"),
            ]
            for dim, col in dims:
                if col not in df_abs.columns:
                    continue
                score_dict = df_abs.groupby("id_a")[col].mean().to_dict()
                acc, ci_low, ci_high, pairs = evaluate_scores(score_dict, human_labels)
                records.append({
                    "Model": model_name,
                    "Method": "Absolute (Direct)",
                    "Dimension": dim,
                    "Context": "With Context" if ctx == "context" else "No Context",
                    "Setup": f"{model_name}  |  Absolute ({dim})",
                    "Accuracy (%)": acc,
                    "CI Low (%)": ci_low,
                    "CI High (%)": ci_high,
                    "Pairs": pairs,
                })

    return pd.DataFrame(records)

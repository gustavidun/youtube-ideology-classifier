"""Ideology pairwise (Bradley-Terry) and absolute evaluation against human labels."""

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import accuracy_score

from src.eval import format_model_name


def fit_bradley_terry(df_rank: pd.DataFrame, col: str, reg: float = 0.01) -> dict[str, float]:
    """Fit an L2-regularized Bradley-Terry model on pairwise comparisons."""
    df_valid = df_rank.dropna(subset=["id_a", "id_b", col])
    if df_valid.empty:
        return {}

    ids = pd.Index(pd.concat([df_valid["id_a"], df_valid["id_b"]]).astype(str).unique())
    idx_a = ids.get_indexer(df_valid["id_a"].astype(str))
    idx_b = ids.get_indexer(df_valid["id_b"].astype(str))
    y = df_valid[col].astype(float).to_numpy()

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[idx_a] - theta[idx_b]
        loss = float(np.sum(np.logaddexp(0.0, diff) - y * diff) + 0.5 * reg * np.dot(theta, theta))
        resid = expit(diff) - y
        grad = reg * theta
        np.add.at(grad, idx_a, resid)
        np.add.at(grad, idx_b, -resid)
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(len(ids)), jac=True, method="L-BFGS-B")
    theta = res.x - res.x.mean()
    return dict(zip(ids, theta.tolist()))


def _bootstrap_accuracy_ci(
    correct: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_accs = correct[idx].mean(axis=1) * 100.0
    ci_low, ci_high = np.percentile(boot_accs, [2.5, 97.5])
    return round(float(ci_low), 2), round(float(ci_high), 2)


def _eval_correct_series(score_dict: dict, human_labels: pd.DataFrame) -> pd.Series:
    df_eval = human_labels.copy()
    df_eval["human_label"] = df_eval["human_label"].replace({"bottom": "bot"})
    df_eval["top"] = df_eval["top_video_id"].map(score_dict)
    df_eval["bot"] = df_eval["bottom_video_id"].map(score_dict)
    df_eval = df_eval.dropna(subset=["top", "bot", "human_label"])
    if len(df_eval) == 0:
        return pd.Series(dtype=bool)

    pred_is_top = (df_eval["top"] > df_eval["bot"]) == (
        df_eval["category_name"] == "Which video is more right leaning?"
    )
    pred_label = np.where(pred_is_top, "top", "bot")
    return pd.Series(df_eval["human_label"].to_numpy() == pred_label, index=df_eval.index)


def evaluate_scores(score_dict: dict, human_labels: pd.DataFrame) -> tuple[float, float, float, int]:
    correct_s = _eval_correct_series(score_dict, human_labels)
    if len(correct_s) == 0:
        return 0.0, 0.0, 0.0, 0

    correct = correct_s.astype(float).to_numpy()
    acc = round(float(correct.mean() * 100), 2)
    ci_low, ci_high = _bootstrap_accuracy_ci(correct)
    return acc, ci_low, ci_high, len(correct)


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
            df_rank = pl.read_parquet(p).to_pandas()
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
            df_abs = pl.read_parquet(p).to_pandas()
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

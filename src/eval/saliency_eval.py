"""Political saliency evaluation on unique videos against human labels."""

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from src.eval import format_model_name


def _bootstrap_roc_auc_ci(
    y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        aucs.append(roc_auc_score(yt, scores[idx]))
    if len(aucs) < 2:
        return np.nan, np.nan
    ci_low, ci_high = np.percentile(aucs, [2.5, 97.5])
    return round(float(ci_low), 4), round(float(ci_high), 4)


def evaluate_saliency(saliency_map: dict, human_labels: pd.DataFrame):
    if not {"is_political_top", "is_political_bottom"}.issubset(human_labels.columns):
        return None

    pol_df = pd.concat(
        [
            human_labels[["top_video_id", "is_political_top"]].rename(
                columns={"top_video_id": "id", "is_political_top": "is_political"}
            ),
            human_labels[["bottom_video_id", "is_political_bottom"]].rename(
                columns={"bottom_video_id": "id", "is_political_bottom": "is_political"}
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["id", "is_political"])

    pol_df["is_political"] = pol_df["is_political"].astype(float)
    pol_df = pol_df.groupby("id", as_index=False)["is_political"].mean().rename(
        columns={"is_political": "human_saliency"}
    )
    pol_df["saliency"] = pol_df["id"].map(saliency_map)
    pol_df = pol_df.dropna(subset=["saliency"])
    if len(pol_df) == 0:
        return None

    y_true = pol_df["human_saliency"] >= 0.5
    scores = pol_df["saliency"]
    if y_true.nunique() > 1:
        roc_auc = round(float(roc_auc_score(y_true, scores)), 4)
        ci_low, ci_high = _bootstrap_roc_auc_ci(y_true.to_numpy(), scores.to_numpy())
    else:
        roc_auc = np.nan
        ci_low, ci_high = np.nan, np.nan
    thresholds = [-1.0] + sorted(scores.unique().tolist())
    best_f1, best_thresh = max(
        ((f1_score(y_true, scores > t, average="macro", zero_division=0), t) for t in thresholds),
        key=lambda x: x[0],
    )
    best_f1 = round(float(best_f1), 4)

    y_pred = scores > 0
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    report_rows = []
    for label, vals in report.items():
        if isinstance(vals, dict):
            report_rows.append({
                "Class": label,
                "precision": round(vals["precision"], 4),
                "recall": round(vals["recall"], 4),
                "f1-score": round(vals["f1-score"], 4),
                "support": int(vals["support"]),
            })
        else:
            report_rows.append({
                "Class": label,
                "precision": np.nan,
                "recall": np.nan,
                "f1-score": round(float(vals), 4),
                "support": len(pol_df),
            })
    return roc_auc, ci_low, ci_high, best_f1, best_thresh, report_rows


def evaluate_saliency_dir(
    test_dir: Path, human_labels: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    plot_records = []
    report_records = []
    for m_dir in sorted(test_dir.iterdir()):
        if not m_dir.is_dir():
            continue
        ctx_path = m_dir / "human_metadata_with_context.parquet"
        if not ctx_path.exists():
            continue
        df_ctx = pl.read_parquet(ctx_path).to_pandas()
        if "id" not in df_ctx.columns or "political_saliency" not in df_ctx.columns:
            continue
        saliency_map = df_ctx.set_index("id")["political_saliency"].to_dict()
        res = evaluate_saliency(saliency_map, human_labels)
        if res is None:
            continue
        roc_auc, ci_low, ci_high, best_f1, best_thresh, report_rows = res
        model_name = format_model_name(m_dir.name)
        plot_records.append({
            "Model": model_name,
            "ROC-AUC": roc_auc,
            "ROC-AUC CI Low": ci_low,
            "ROC-AUC CI High": ci_high,
            "Max Macro F1": best_f1,
            "Best Thresh": best_thresh,
        })
        for row in report_rows:
            report_records.append({"Model": model_name, **row})

    return pd.DataFrame(plot_records), pd.DataFrame(report_records)

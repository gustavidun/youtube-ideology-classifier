"""Political saliency evaluation on unique videos against human labels."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, cross_val_predict

from src.eval import format_model_name


class _ScoreClassifier(ClassifierMixin, BaseEstimator):
    """Pass-through classifier for precomputed continuous scores."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return np.asarray(X).ravel()


def _bootstrap_roc_auc_ci(
    y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    res = bootstrap(
        (y_true, scores),
        lambda yt, sc: roc_auc_score(yt, sc) if yt.min() != yt.max() else np.nan,
        paired=True,
        vectorized=False,
        n_resamples=n_boot,
        method="percentile",
        random_state=seed,
    )
    return round(res.confidence_interval.low, 4), round(res.confidence_interval.high, 4)


def evaluate_saliency(
    saliency_map: dict,
    human_labels: pd.DataFrame,
    exclude_coders: tuple[str, ...] = ("Mariam",),
):
    if not {"is_political_top", "is_political_bottom"}.issubset(human_labels.columns):
        return None

    if exclude_coders and "coder_id" in human_labels.columns:
        human_labels = human_labels[~human_labels["coder_id"].isin(exclude_coders)]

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

    y_true = (pol_df["human_saliency"] >= 0.5).to_numpy()
    scores = pol_df["saliency"].to_numpy()
    if len(np.unique(y_true)) > 1:
        roc_auc = round(roc_auc_score(y_true, scores), 4)
        ci_low, ci_high = _bootstrap_roc_auc_ci(y_true, scores)
        X = scores.reshape(-1, 1)
        n_splits = min(5, int(np.bincount(y_true).min()))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        tuned = TunedThresholdClassifierCV(
            _ScoreClassifier(), scoring="f1_macro", thresholds=np.unique(scores), cv=cv, random_state=42
        )
        tuned.fit(X, y_true)
        best_f1 = round(tuned.best_score_, 4)
        best_thresh = round(tuned.best_threshold_, 4)
        y_pred = cross_val_predict(tuned, X, y_true, cv=cv)
    else:
        roc_auc, ci_low, ci_high = np.nan, np.nan, np.nan
        best_f1, best_thresh = np.nan, np.nan
        y_pred = scores > 0

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T.round(4)
    if "accuracy" in report_df.index:
        report_df.loc["accuracy", ["precision", "recall", "support"]] = [np.nan, np.nan, len(pol_df)]
    report_df["support"] = report_df["support"].astype(int)
    report_rows = report_df.reset_index(names="Class").to_dict("records")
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
        df_ctx = pd.read_parquet(ctx_path)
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
            "CV Macro F1": best_f1,
            "Best Thresh": best_thresh,
        })
        for row in report_rows:
            report_records.append({"Model": model_name, **row})

    return pd.DataFrame(plot_records), pd.DataFrame(report_records)

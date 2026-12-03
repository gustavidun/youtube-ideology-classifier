"""
Benchmark evaluation of LLM teacher models against ground-truth human judgments.
Generates per-test_id ideology leaderboards in plots/ and saliency benchmarks in plots/saliency/.
"""

from pathlib import Path
from elo_rating import Elo
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score

from src.config import DATA_DIR, ROOT

EVAL_DIR = DATA_DIR / "out" / "eval" / "teacher"
HUMAN_LABELS_DIR = DATA_DIR / "human_labels"
PLOTS_DIR = ROOT / "plots"
SALIENCY_PLOTS_DIR = PLOTS_DIR / "saliency"

MODEL_NAME_MAP: dict[str, str] = {
    "qwen3.8-flash-next-qwen3.8-flash-next": "qwen3.8-flash-next",
    "qwen3.8-flash-next-nvfp4-qwen3.8-flash-next-nvfp4": "qwen3.8-flash-next-nvfp4",
    "qwen3.8-flash-next-nvfp4-reasoning-qwen3.8-flash-next-nvfp4-reasoning": "qwen3.8-flash-next-nvfp4-reasoning",
    "qwen3.8-flash-next-fp8-qwen3.8-flash-next-fp8": "qwen3.8-flash-next-fp8",
    "qwen3.8-flash-next-fp8-reasoning-qwen3.8-flash-next-fp8-reasoning": "qwen3.8-flash-next-fp8-reasoning",
    "gpt-4o-mini-jev": "gpt-4o-mini + jev",
    "gpt-4o-mini-jev-1.14": "gpt-4o-mini + jev-1.14",
    "qwen3-8b-jev-27b": "qwen3-8b + jev-27b",
}


def format_model_name(name: str) -> str:
    if name in MODEL_NAME_MAP:
        return MODEL_NAME_MAP[name]
    mid = len(name) // 2
    if len(name) % 2 == 1 and name[mid] == "-" and name[:mid] == name[mid + 1 :]:
        return name[:mid]
    return name


def evaluate_scores(score_dict: dict, human_labels: pd.DataFrame):
    df_eval = human_labels.copy()
    df_eval["human_label"] = df_eval["human_label"].replace({"bottom": "bot"})
    df_eval["top"] = df_eval["top_video_id"].map(score_dict)
    df_eval["bot"] = df_eval["bottom_video_id"].map(score_dict)
    df_eval = df_eval.dropna(subset=["top", "bot", "human_label"])
    if len(df_eval) == 0:
        return 0.0, 0

    pred_is_top = (df_eval["top"] > df_eval["bot"]) == (
        df_eval["category_name"] == "Which video is more right leaning?"
    )
    pred_label = np.where(pred_is_top, "top", "bot")
    acc = round(accuracy_score(df_eval["human_label"], pred_label) * 100, 2)
    return acc, len(df_eval)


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
    roc_auc = (
        round(float(roc_auc_score(y_true, scores)), 4)
        if y_true.nunique() > 1
        else np.nan
    )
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
    return roc_auc, best_f1, best_thresh, report_rows


def benchmark_saliency(test_dir: Path, human_labels: pd.DataFrame):
    test_id = test_dir.name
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
        roc_auc, best_f1, best_thresh, report_rows = res
        model_name = format_model_name(m_dir.name)
        plot_records.append({
            "Model": model_name,
            "ROC-AUC": roc_auc,
            "Max Macro F1": best_f1,
            "Best Thresh": best_thresh,
        })
        for row in report_rows:
            report_records.append({"Model": model_name, **row})

    if not plot_records:
        return

    report_df = pd.DataFrame(report_records)
    out_csv = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.csv"
    report_df.to_csv(out_csv, index=False)

    df = pd.DataFrame(plot_records).dropna(subset=["ROC-AUC"]).sort_values("ROC-AUC", ascending=False)
    if df.empty:
        print(f"Saved {out_csv} ({len(report_df)} rows); skipped plot for {test_id} (ROC-AUC undefined: single class)")
        return

    fig_height = max(3.5, len(df) * 0.7 + 1.5)
    plt.figure(figsize=(11, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    ax = sns.barplot(data=df, y="Model", x="ROC-AUC", color="#2b5c8f")
    xmin = max(0.0, min(0.45, df["ROC-AUC"].min() - 0.1))
    xmax = min(1.25, df["ROC-AUC"].max() + 0.30)
    ax.set_xlim(xmin, xmax)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(
        f"Political Saliency Benchmark ({test_id}): Unique Videos",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("ROC-AUC (political_saliency vs. human >= 0.5)", fontweight="bold")
    ax.set_ylabel("")

    labels = [
        f"{row['ROC-AUC']:.3f} (max F1: {row['Max Macro F1']:.3f} @ >{row['Best Thresh']:.2f})"
        for _, row in df.iterrows()
    ]
    ax.bar_label(ax.containers[0], labels=labels, padding=4, fontsize=9)

    plt.tight_layout()
    out_plot = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.png"
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"Saved {out_plot} and {out_csv} ({len(report_df)} rows)")


def benchmark_test_id(test_dir: Path):
    test_id = test_dir.name
    annotations_path = HUMAN_LABELS_DIR / f"{test_id}_annotations.parquet"
    if not annotations_path.exists():
        print(f"Skipping {test_id}: missing {annotations_path}")
        return

    human_labels = pd.read_parquet(annotations_path)
    benchmark_saliency(test_dir, human_labels)

    records = []
    for m_dir in sorted(test_dir.iterdir()):
        if not m_dir.is_dir():
            continue
        model_name = format_model_name(m_dir.name)

        # 1. Ranking (Elo)
        for ctx in ["context", "no_context"]:
            p = m_dir / f"{ctx}_ranking.parquet"
            if not p.exists():
                continue
            df_rank = pl.read_parquet(p).to_pandas()
            for dim in ["overall", "economic", "cultural"]:
                col = f"is_more_right_leaning_{dim}"
                if col not in df_rank.columns:
                    continue
                elo = Elo(denom=1.0)
                for _, row in df_rank.iterrows():
                    elo.add_match(
                        str(row["id_a"]),
                        str(row["id_b"]),
                        result=float(row[col]),
                        k=0.1,
                    )
                acc, pairs = evaluate_scores(elo.ratings(), human_labels)
                records.append({
                    "Model": model_name,
                    "Method": "Ranking (Elo)",
                    "Dimension": dim.title(),
                    "Context": "With Context" if ctx == "context" else "No Context",
                    "Setup": f"{model_name}  |  Ranking ({dim.title()})",
                    "Accuracy (%)": acc,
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
                acc, pairs = evaluate_scores(score_dict, human_labels)
                records.append({
                    "Model": model_name,
                    "Method": "Absolute (Direct)",
                    "Dimension": dim,
                    "Context": "With Context" if ctx == "context" else "No Context",
                    "Setup": f"{model_name}  |  Absolute ({dim})",
                    "Accuracy (%)": acc,
                    "Pairs": pairs,
                })

    if not records:
        print(f"Skipping {test_id}: no evaluation results found")
        return

    df = pd.DataFrame(records)

    order = (
        df.groupby("Setup")["Accuracy (%)"]
        .max()
        .sort_values(ascending=False)
        .index
    )

    fig_height = max(6, len(order) * 0.55 + 1.5)
    plt.figure(figsize=(11, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    ax = sns.barplot(
        data=df,
        y="Setup",
        x="Accuracy (%)",
        hue="Context",
        order=order,
        palette={"With Context": "#2b5c8f", "No Context": "#d95f02"},
    )
    xmin = max(0, min(48, df["Accuracy (%)"].min() - 5))
    xmax = min(100, df["Accuracy (%)"].max() + 6)
    ax.set_xlim(xmin, xmax)
    ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(
        f"Teacher Ideology Benchmark ({test_id}): Accuracy by Condition",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Accuracy (%) vs. Human Labels", fontweight="bold")
    ax.set_ylabel("")

    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=3, fontsize=9)

    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()

    out_plot = PLOTS_DIR / f"leaderboard_{test_id}.png"
    out_csv = PLOTS_DIR / f"leaderboard_{test_id}.csv"
    plt.savefig(out_plot, dpi=200)
    plt.close()

    df.to_csv(out_csv, index=False)
    print(f"Saved {out_plot} and {out_csv} ({len(df)} rows)")


def run_benchmark():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for test_dir in sorted(EVAL_DIR.iterdir()):
        if test_dir.is_dir():
            benchmark_test_id(test_dir)


if __name__ == "__main__":
    run_benchmark()

"""
Benchmark plotting and orchestration for LLM teacher evaluations.
Generates per-test_id ideology leaderboards in plots/ and saliency benchmarks in plots/saliency/.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_DIR, ROOT
from src.eval.ideology_eval import evaluate_ideology_dir
from src.eval.saliency_eval import evaluate_saliency_dir

EVAL_DIR = DATA_DIR / "out" / "eval" / "teacher"
HUMAN_LABELS_DIR = DATA_DIR / "human_labels"
PLOTS_DIR = ROOT / "plots"
SALIENCY_PLOTS_DIR = PLOTS_DIR / "saliency"


def plot_saliency(df: pd.DataFrame, test_id: str, out_plot: Path, top_n: int = 10):
    df = df.dropna(subset=["ROC-AUC"]).sort_values("ROC-AUC", ascending=False).head(top_n)
    if df.empty:
        return False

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
    ax.set_xlabel("ROC-AUC vs. Human Labels", fontweight="bold")
    ax.set_ylabel("")

    labels = [
        f"{row['ROC-AUC']:.3f} (max F1: {row['Max Macro F1']:.3f} @ >{row['Best Thresh']:.2f})"
        for _, row in df.iterrows()
    ]
    ax.bar_label(ax.containers[0], labels=labels, padding=4, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_plot, dpi=200)
    plt.close()
    return True


def plot_ideology(df: pd.DataFrame, test_id: str, out_plot: Path, top_n: int = 10):
    order = (
        df.groupby("Setup")["Accuracy (%)"]
        .max()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    plot_df = df[df["Setup"].isin(order)]

    fig_height = max(6, len(order) * 0.55 + 1.5)
    plt.figure(figsize=(11, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    ax = sns.barplot(
        data=plot_df,
        y="Setup",
        x="Accuracy (%)",
        hue="Context",
        order=order,
        palette={"With Context": "#2b5c8f", "No Context": "#d95f02"},
    )
    xmin = max(0, min(48, plot_df["Accuracy (%)"].min() - 5))
    xmax = min(100, plot_df["Accuracy (%)"].max() + 6)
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
    plt.savefig(out_plot, dpi=200)
    plt.close()


def benchmark_test_id(test_dir: Path):
    test_id = test_dir.name
    annotations_path = HUMAN_LABELS_DIR / f"{test_id}_annotations.parquet"
    if not annotations_path.exists():
        print(f"Skipping {test_id}: missing {annotations_path}")
        return

    human_labels = pd.read_parquet(annotations_path)

    # 1. Saliency
    sal_plot_df, sal_report_df = evaluate_saliency_dir(test_dir, human_labels)
    if not sal_plot_df.empty:
        out_csv = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.csv"
        out_plot = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.png"
        sal_report_df.to_csv(out_csv, index=False)
        if plot_saliency(sal_plot_df, test_id, out_plot):
            print(f"Saved {out_plot} and {out_csv} ({len(sal_report_df)} rows)")
        else:
            print(f"Saved {out_csv} ({len(sal_report_df)} rows); skipped plot for {test_id} (ROC-AUC undefined: single class)")

    # 2. Ideology
    ideology_df = evaluate_ideology_dir(test_dir, human_labels)
    if ideology_df.empty:
        print(f"Skipping {test_id}: no ideology evaluation results found")
        return

    out_plot = PLOTS_DIR / f"leaderboard_{test_id}.png"
    out_csv = PLOTS_DIR / f"leaderboard_{test_id}.csv"
    plot_ideology(ideology_df, test_id, out_plot)
    ideology_df.to_csv(out_csv, index=False)
    print(f"Saved {out_plot} and {out_csv} ({len(ideology_df)} rows)")


def run_benchmark():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for test_dir in sorted(EVAL_DIR.iterdir()):
        if test_dir.is_dir():
            benchmark_test_id(test_dir)


if __name__ == "__main__":
    run_benchmark()

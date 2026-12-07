"""
Benchmark plotting and orchestration for LLM teacher evaluations.
Generates per-test_id ideology leaderboards in plots/ and saliency benchmarks in plots/saliency/.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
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
    df = (
        df.dropna(subset=["ROC-AUC"])
        .sort_values("ROC-AUC", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    if df.empty:
        return False

    fig_height = max(3.5, len(df) * 0.7 + 1.5)
    plt.figure(figsize=(12, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    ax = sns.barplot(data=df, y="Model", x="ROC-AUC", color="#2b5c8f", errorbar=None)

    vals = df["ROC-AUC"].to_numpy()
    ci_lows = df["ROC-AUC CI Low"].fillna(df["ROC-AUC"]).to_numpy()
    ci_highs = df["ROC-AUC CI High"].fillna(df["ROC-AUC"]).to_numpy()
    err_low = np.maximum(0.0, vals - ci_lows)
    err_high = np.maximum(0.0, ci_highs - vals)
    y_pos = np.arange(len(df))
    ax.errorbar(
        vals,
        y_pos,
        xerr=[err_low, err_high],
        fmt="none",
        ecolor="#1f2937",
        elinewidth=1.2,
        capsize=3,
    )

    xmin = max(0.0, min(0.45, ci_lows.min() - 0.08))
    xmax = min(1.45, ci_highs.max() + 0.42)
    ax.set_xlim(xmin, xmax)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(
        f"Political Saliency Benchmark ({test_id}): Unique Videos (95% Bootstrap CI)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("ROC-AUC vs. Human Labels", fontweight="bold")
    ax.set_ylabel("")

    x_pad = (xmax - xmin) * 0.012
    for i, row in df.iterrows():
        lo = row["ROC-AUC"] if pd.isna(row["ROC-AUC CI Low"]) else row["ROC-AUC CI Low"]
        hi = row["ROC-AUC"] if pd.isna(row["ROC-AUC CI High"]) else row["ROC-AUC CI High"]
        label = f"{row['ROC-AUC']:.3f} [{lo:.3f}, {hi:.3f}] (max F1: {row['Max Macro F1']:.3f} @ >{row['Best Thresh']:.2f})"
        ax.text(
            hi + x_pad,
            i,
            label,
            va="center",
            ha="left",
            fontsize=8.5,
        )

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
        .tolist()
    )
    plot_df = df[df["Setup"].isin(order)]
    hue_order = [h for h in ["With Context", "No Context"] if h in plot_df["Context"].unique()]

    fig_height = max(6, len(order) * 0.58 + 1.5)
    plt.figure(figsize=(12, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    ax = sns.barplot(
        data=plot_df,
        y="Setup",
        x="Accuracy (%)",
        hue="Context",
        order=order,
        hue_order=hue_order,
        palette={"With Context": "#2b5c8f", "No Context": "#d95f02"},
        errorbar=None,
    )

    ci_lookup = {
        (row["Setup"], row["Context"]): (row["CI Low (%)"], row["CI High (%)"])
        for _, row in plot_df.iterrows()
    }
    max_right = plot_df["CI High (%)"].fillna(plot_df["Accuracy (%)"]).max()
    min_left = plot_df["CI Low (%)"].fillna(plot_df["Accuracy (%)"]).min()
    xmin = max(0, min(48, min_left - 4))
    xmax = min(118, max_right + 14)
    ax.set_xlim(xmin, xmax)
    ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(
        f"Teacher Ideology Benchmark ({test_id}): Accuracy by Condition (95% Bootstrap CI)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Accuracy (%) vs. Human Labels", fontweight="bold")
    ax.set_ylabel("")

    x_pad = (xmax - xmin) * 0.012
    for container, ctx in zip(ax.containers, hue_order):
        for patch, setup in zip(container, order):
            val = patch.get_width()
            if np.isnan(val) or (setup, ctx) not in ci_lookup:
                continue
            lo, hi = ci_lookup[(setup, ctx)]
            err_low = max(0.0, val - lo)
            err_high = max(0.0, hi - val)
            y_center = patch.get_y() + patch.get_height() / 2
            ax.errorbar(
                val,
                y_center,
                xerr=[[err_low], [err_high]],
                fmt="none",
                ecolor="#1f2937",
                elinewidth=1.2,
                capsize=2.5,
            )
            ax.text(
                hi + x_pad,
                y_center,
                f"{val:.1f}% [{lo:.1f}, {hi:.1f}]",
                va="center",
                ha="left",
                fontsize=8.5,
            )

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

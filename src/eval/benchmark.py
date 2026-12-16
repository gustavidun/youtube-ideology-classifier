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


def _plot_ci_barplot(
    df: pd.DataFrame,
    *,
    y: str,
    x: str,
    lo_col: str,
    hi_col: str,
    order: list[str],
    title: str,
    xlabel: str,
    ref_x: float,
    xlim: tuple[float, float],
    fig_height: float,
    label_fn,
    out_plot: Path,
    hue: str | None = None,
    hue_order: list[str] | None = None,
    palette: dict[str, str] | None = None,
):
    plt.figure(figsize=(12, fig_height))
    sns.set_theme(style="whitegrid", font_scale=1.0)
    bar_kwargs = {"hue": hue, "hue_order": hue_order, "palette": palette} if hue else {"color": "#2b5c8f"}
    ax = sns.barplot(data=df, y=y, x=x, order=order, errorbar=None, **bar_kwargs)

    ax.set_xlim(*xlim)
    ax.axvline(ref_x, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel("")

    lookup = {(r[y], r[hue]) if hue else r[y]: r for _, r in df.iterrows()}
    containers = zip(ax.containers, hue_order) if hue else [(ax.containers[0], None)]
    x_pad = (xlim[1] - xlim[0]) * 0.012
    for container, h_val in containers:
        for patch, y_val in zip(container, order):
            row = lookup.get((y_val, h_val) if hue else y_val)
            if row is None:
                continue
            val = row[x]
            lo = val if pd.isna(row[lo_col]) else row[lo_col]
            hi = val if pd.isna(row[hi_col]) else row[hi_col]
            yc = patch.get_y() + patch.get_height() / 2
            ax.errorbar(val, yc, xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]], fmt="none", ecolor="#1f2937", elinewidth=1.2, capsize=2.5)
            ax.text(hi + x_pad, yc, label_fn(row, lo, hi), va="center", ha="left", fontsize=8.5)

    if hue:
        plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_plot, dpi=200)
    plt.close()


def plot_saliency(df: pd.DataFrame, test_id: str, out_plot: Path, top_n: int = 10):
    df = df.dropna(subset=["ROC-AUC"]).sort_values("ROC-AUC", ascending=False).head(top_n)
    if df.empty:
        return False

    lo_min = df["ROC-AUC CI Low"].fillna(df["ROC-AUC"]).min()
    hi_max = df["ROC-AUC CI High"].fillna(df["ROC-AUC"]).max()
    _plot_ci_barplot(
        df,
        y="Model",
        x="ROC-AUC",
        lo_col="ROC-AUC CI Low",
        hi_col="ROC-AUC CI High",
        order=df["Model"].tolist(),
        title=f"Political Saliency Benchmark ({test_id}): Unique Videos (95% Bootstrap CI)",
        xlabel="ROC-AUC vs. Human Labels",
        ref_x=0.5,
        xlim=(max(0.0, min(0.45, lo_min - 0.08)), min(1.45, hi_max + 0.42)),
        fig_height=max(3.5, len(df) * 0.7 + 1.5),
        label_fn=lambda r, lo, hi: f"{r['ROC-AUC']:.3f} [{lo:.3f}, {hi:.3f}] (CV F1: {r['CV Macro F1']:.3f} @ >={r['Best Thresh']:.2f})",
        out_plot=out_plot,
    )
    return True


def plot_ideology(df: pd.DataFrame, test_id: str, out_plot: Path, top_n: int = 10):
    order = df.groupby("Setup")["Accuracy (%)"].max().sort_values(ascending=False).head(top_n).index.tolist()
    plot_df = df[df["Setup"].isin(order)]
    hue_order = [h for h in ["With Context", "No Context"] if h in plot_df["Context"].unique()]

    lo_min = plot_df["CI Low (%)"].fillna(plot_df["Accuracy (%)"]).min()
    hi_max = plot_df["CI High (%)"].fillna(plot_df["Accuracy (%)"]).max()
    _plot_ci_barplot(
        plot_df,
        y="Setup",
        x="Accuracy (%)",
        lo_col="CI Low (%)",
        hi_col="CI High (%)",
        order=order,
        hue="Context",
        hue_order=hue_order,
        palette={"With Context": "#2b5c8f", "No Context": "#d95f02"},
        title=f"Teacher Ideology Benchmark ({test_id}): Accuracy by Condition (95% Bootstrap CI)",
        xlabel="Accuracy (%) vs. Human Labels",
        ref_x=50,
        xlim=(max(0, min(48, lo_min - 4)), min(118, hi_max + 14)),
        fig_height=max(6, len(order) * 0.58 + 1.5),
        label_fn=lambda r, lo, hi: f"{r['Accuracy (%)']:.1f}% [{lo:.1f}, {hi:.1f}]",
        out_plot=out_plot,
    )


def benchmark_test_id(test_dir: Path):
    test_id = test_dir.name
    annotations_path = HUMAN_LABELS_DIR / f"{test_id}_annotations.parquet"
    if not annotations_path.exists():
        print(f"Skipping {test_id}: missing {annotations_path}")
        return

    human_labels = pd.read_parquet(annotations_path)

    sal_plot_df, sal_report_df = evaluate_saliency_dir(test_dir, human_labels)
    if not sal_plot_df.empty:
        out_csv = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.csv"
        out_plot = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.png"
        sal_report_df.to_csv(out_csv, index=False)
        if plot_saliency(sal_plot_df, test_id, out_plot):
            print(f"Saved {out_plot} and {out_csv} ({len(sal_report_df)} rows)")
        else:
            print(f"Saved {out_csv} ({len(sal_report_df)} rows); skipped plot for {test_id} (ROC-AUC undefined: single class)")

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

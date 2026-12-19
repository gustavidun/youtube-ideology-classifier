"""
Benchmark plotting and orchestration for LLM teacher evaluations.
Generates per-test_id ideology leaderboards in plots/ and saliency benchmarks in plots/saliency/.
"""

from pathlib import Path
import re
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_DIR, OUT_DIR, ROOT
from src.eval.ideology_eval import evaluate_ideology_dir, evaluate_student_dir
from src.eval.saliency_eval import evaluate_saliency_dir

EVAL_DIR = DATA_DIR / "out" / "eval" / "teacher"
STUDENT_EVAL_DIR = DATA_DIR / "out" / "eval" / "student"
SPLITS_DIR = OUT_DIR / "splits"
HUMAN_LABELS_DIR = DATA_DIR / "human_labels"
PLOTS_DIR = ROOT / "plots"
SALIENCY_PLOTS_DIR = PLOTS_DIR / "saliency"

NAVY, ORANGE, TEAL, PURPLE = "#1f5a99", "#d95f02", "#0f766e", "#7e22ce"


def _strip_quant(name: str) -> str:
    return re.sub(r"-(?:nvfp4|fp8)(?=$|-)", "", name)


def plot_saliency(df: pd.DataFrame, test_id: str, out_plot: Path, top_n: int = 10) -> bool:
    df = df.dropna(subset=["ROC-AUC"]).assign(BaseModel=lambda d: d["Model"].map(_strip_quant))
    df = df.sort_values("ROC-AUC", ascending=False).drop_duplicates("BaseModel").head(top_n).reset_index(drop=True)
    if df.empty:
        return False

    plt.figure(figsize=(12, max(4.0, len(df) * 0.8 + 1.6)))
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=1.25)
    ax = sns.barplot(data=df, y="BaseModel", x="ROC-AUC", color="#2b5c8f", errorbar=None)

    lo_s = df["ROC-AUC CI Low"].fillna(df["ROC-AUC"])
    hi_s = df["ROC-AUC CI High"].fillna(df["ROC-AUC"])
    xmin, xmax = max(0.0, min(0.45, lo_s.min() - 0.08)), min(1.65, hi_s.max() + 0.58)
    x_pad = (xmax - xmin) * 0.012

    for i, r in df.iterrows():
        val, lo, hi = r["ROC-AUC"], lo_s.iloc[i], hi_s.iloc[i]
        ax.errorbar(val, i, xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]], fmt="none", ecolor="#1f2937", elinewidth=1.5, capsize=3)
        ax.text(hi + x_pad, i, f"{val:.3f} [{lo:.3f}, {hi:.3f}] (CV F1: {r['CV Macro F1']:.3f} @ >={r['Best Thresh']:.2f})", va="center", ha="left", fontsize=11)

    ax.set(xlim=(xmin, xmax), xlabel="ROC-AUC vs. Human Labels", ylabel="")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title(f"Political Saliency Benchmark ({test_id}): Unique Videos (95% Bootstrap CI)", fontweight="bold", fontsize=14, pad=14)
    plt.tight_layout()
    plt.savefig(out_plot, dpi=200)
    plt.close()
    return True


def _draw_forest_panel(ax, items: list[dict], ylabels: list[str], title: str, xlabel: str, pad_right: float):
    seen = set()
    for i in range(len(ylabels)):
        if i % 2 == 1:
            ax.axhspan(i - 0.45, i + 0.45, color="#f3f4f6", zorder=0)
    for it in items:
        val, lo, hi = it["val"], it["lo"], it["hi"]
        lbl = it["legend"] if it["legend"] not in seen else None
        seen.add(it["legend"])
        ax.errorbar(
            val, it["y"], xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
            fmt=it["marker"], color=it["color"], ecolor=it["color"],
            markersize=7.2, elinewidth=1.7, capsize=3.2, zorder=4, label=lbl,
        )
        ax.text(hi + 0.35, it["y"], it["text"], va="center", ha="left", fontsize=10.8, color=it["text_color"])

    lo_min = min((it["lo"] for it in items), default=50.0)
    hi_max = max((it["hi"] for it in items), default=90.0)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=11.5)
    ax.tick_params(axis="x", labelsize=11)
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, lo_min - 2.5), min(115.0, hi_max + pad_right))
    ax.set_title(title, fontweight="normal", fontsize=14, pad=30)
    ax.set_xlabel(xlabel, fontsize=12.5, labelpad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.55, color="#9ca3af")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if seen:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11, handletextpad=0.35, columnspacing=1.0)


def plot_ideology(df: pd.DataFrame, agg_df: pd.DataFrame, out_plot: Path, top_n: int = 7, max_models: int = 8):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    best_quant = (
        df.groupby("Model")["Accuracy (%)"].max().sort_values(ascending=False)
        .reset_index().assign(BaseModel=lambda d: d["Model"].map(_strip_quant))
        .drop_duplicates("BaseModel")
    )
    df = df[df["Model"].isin(best_quant["Model"])].assign(Model=lambda d: d["Model"].map(_strip_quant))
    agg_df = agg_df[agg_df["Model"].isin(best_quant["Model"])].assign(Model=lambda d: d["Model"].map(_strip_quant))

    top = df.sort_values(["Accuracy (%)", "CI Low (%)"], ascending=[False, False]).head(top_n).reset_index(drop=True)
    models = best_quant["BaseModel"].head(max_models).tolist()

    fig_height = max(5.8, max(len(top) * 0.82, len(models) * 1.0) + 1.3)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.5, fig_height), gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]}, layout="constrained"
    )

    top_labels = [
        f"{r['Model']}\n"
        + "-".join(
            rf"$\mathit{{{part}}}$"
            for part in f"{'Ranked' if 'Ranking' in r['Method'] else 'Pointwise'},\\ {r['Dimension']}".split("-")
        )
        for _, r in top.iterrows()
    ]
    top_items = [
        {
            "y": i, "val": r["Accuracy (%)"], "lo": r["CI Low (%)"], "hi": r["CI High (%)"],
            "color": NAVY if r["Context"] == "With Context" else ORANGE,
            "marker": "o" if r["Context"] == "With Context" else "D",
            "legend": r["Context"],
            "text": f"{r['Accuracy (%)']:.1f}% [{r['CI Low (%)']:.1f}, {r['CI High (%)']:.1f}]",
            "text_color": "#1f2937",
        }
        for i, r in top.iterrows()
    ]
    _draw_forest_panel(ax1, top_items, top_labels, rf"$\mathbf{{(a)}}$ Top {len(top)} conditions", "Accuracy (%)", pad_right=11.5)

    def _agg_items(group: str, specs: list[tuple]) -> list[dict]:
        sub = agg_df[agg_df["Group"] == group].set_index(["Model", "Condition"])
        return [
            {
                "y": i + off, "val": sub.loc[(m, cond), "Accuracy (%)"],
                "lo": sub.loc[(m, cond), "CI Low (%)"], "hi": sub.loc[(m, cond), "CI High (%)"],
                "color": color, "marker": marker, "legend": disp,
                "text": f"{sub.loc[(m, cond), 'Accuracy (%)']:.1f}%", "text_color": color,
            }
            for i, m in enumerate(models)
            for cond, disp, color, marker, off in specs
            if (m, cond) in sub.index
        ]

    _draw_forest_panel(
        ax2, _agg_items("Context", [("With Context", "With Context", NAVY, "o", -0.16), ("No Context", "No Context", ORANGE, "D", +0.16)]),
        models, r"$\mathbf{(b)}$ Context vs. No Context", "Accuracy (%)", pad_right=6.2,
    )
    _draw_forest_panel(
        ax3, _agg_items("Method", [("Ranking (BT)", "Ranked (BT)", TEAL, "o", -0.16), ("Absolute (Direct)", "Pointwise", PURPLE, "s", +0.16)]),
        [""] * len(models), r"$\mathbf{(c)}$ Ranked vs Pointwise", "Accuracy (%)", pad_right=6.2,
    )

    plt.savefig(out_plot, dpi=220, bbox_inches="tight")
    plt.close()


def plot_student_ideology(df: pd.DataFrame, test_id: str, out_plot: Path):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    split_specs = [
        ("Human", NAVY, "o"),
        ("Teacher Eval", TEAL, "s"),
        ("Teacher Train", ORANGE, "D"),
    ]
    present = [(s, c, m) for s, c, m in split_specs if s in set(df["Split"])]
    offsets = {s: (i - (len(present) - 1) / 2) * 0.22 for i, (s, _, _) in enumerate(present)}

    sort_df = df[df["Split"] == "Human"] if "Human" in set(df["Split"]) else df
    order = (
        sort_df.groupby(["Model", "Dimension"], as_index=False)["Accuracy (%)"].max()
        .sort_values("Accuracy (%)", ascending=False)
        .reset_index(drop=True)
    )
    sub = df.set_index(["Model", "Dimension", "Split"])

    labels = [
        f"{r['Model']}\n" + "-".join(rf"$\mathit{{{p}}}$" for p in r["Dimension"].split("-"))
        for _, r in order.iterrows()
    ]
    items = [
        {
            "y": i + offsets[split],
            "val": sub.loc[(r["Model"], r["Dimension"], split), "Accuracy (%)"],
            "lo": sub.loc[(r["Model"], r["Dimension"], split), "CI Low (%)"],
            "hi": sub.loc[(r["Model"], r["Dimension"], split), "CI High (%)"],
            "color": color, "marker": marker, "legend": split,
            "text": f"{sub.loc[(r['Model'], r['Dimension'], split), 'Accuracy (%)']:.1f}%",
            "text_color": color,
        }
        for i, r in order.iterrows()
        for split, color, marker in present
        if (r["Model"], r["Dimension"], split) in sub.index
    ]

    fig, ax = plt.subplots(figsize=(10.5, max(4.2, len(order) * 1.05 + 1.4)), layout="constrained")
    _draw_forest_panel(ax, items, labels, f"Student Validation Accuracy ({test_id})", "Accuracy (%)", pad_right=7.5)
    if len(present) > 2:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=11, handletextpad=0.35, columnspacing=1.0)
    plt.savefig(out_plot, dpi=220, bbox_inches="tight")
    plt.close()


def benchmark_student_test_id(test_dir: Path):
    test_id = test_dir.name
    annotations_path = HUMAN_LABELS_DIR / f"{test_id}_annotations.parquet"
    if not annotations_path.exists():
        print(f"Skipping student {test_id}: missing {annotations_path}")
        return

    split_dir = SPLITS_DIR / test_id
    df = evaluate_student_dir(test_dir, pd.read_parquet(annotations_path), split_dir=split_dir if split_dir.exists() else None)
    if df.empty:
        return
    out_plot, out_csv = PLOTS_DIR / f"student_{test_id}.png", PLOTS_DIR / f"student_{test_id}.csv"
    plot_student_ideology(df, test_id, out_plot)
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_plot} and {out_csv} ({len(df)} rows)")


def benchmark_test_id(test_dir: Path):
    test_id = test_dir.name
    annotations_path = HUMAN_LABELS_DIR / f"{test_id}_annotations.parquet"
    if not annotations_path.exists():
        print(f"Skipping {test_id}: missing {annotations_path}")
        return

    human_labels = pd.read_parquet(annotations_path)

    sal_plot_df, sal_report_df = evaluate_saliency_dir(test_dir, human_labels)
    if not sal_plot_df.empty:
        out_csv, out_plot = SALIENCY_PLOTS_DIR / f"saliency_{test_id}.csv", SALIENCY_PLOTS_DIR / f"saliency_{test_id}.png"
        sal_report_df.to_csv(out_csv, index=False)
        if plot_saliency(sal_plot_df, test_id, out_plot):
            print(f"Saved {out_plot} and {out_csv} ({len(sal_report_df)} rows)")
        else:
            print(f"Saved {out_csv} ({len(sal_report_df)} rows); skipped plot for {test_id} (ROC-AUC undefined: single class)")

    ideology_df, agg_df = evaluate_ideology_dir(test_dir, human_labels)
    if ideology_df.empty:
        print(f"Skipping {test_id}: no ideology evaluation results found")
        return

    out_plot, out_csv = PLOTS_DIR / f"leaderboard_{test_id}.png", PLOTS_DIR / f"leaderboard_{test_id}.csv"
    plot_ideology(ideology_df, agg_df, out_plot)
    ideology_df.to_csv(out_csv, index=False)
    print(f"Saved {out_plot} and {out_csv} ({len(ideology_df)} rows)")


def run_benchmark():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for test_dir in sorted(p for p in EVAL_DIR.iterdir() if p.is_dir()):
        benchmark_test_id(test_dir)
    if STUDENT_EVAL_DIR.exists():
        for test_dir in sorted(p for p in STUDENT_EVAL_DIR.iterdir() if p.is_dir()):
            benchmark_student_test_id(test_dir)


if __name__ == "__main__":
    run_benchmark()

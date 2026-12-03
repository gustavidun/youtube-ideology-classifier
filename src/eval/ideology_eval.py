"""Ideology pairwise and absolute evaluation against human labels."""

from pathlib import Path
from elo_rating import Elo
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import accuracy_score

from src.eval import format_model_name


def evaluate_scores(score_dict: dict, human_labels: pd.DataFrame) -> tuple[float, int]:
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


def evaluate_ideology_dir(test_dir: Path, human_labels: pd.DataFrame) -> pd.DataFrame:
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

    return pd.DataFrame(records)

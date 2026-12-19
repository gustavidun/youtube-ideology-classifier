"""Train a binary sequence classification model to predict political saliency."""

import argparse
import os
from pathlib import Path

from datasets import Dataset
import polars as pl
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.config import OUT_DIR, ROOT
from src.wrangle import build_assembled_text, load_excluded_ids, split_single_df, split_video_ids

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _to_dataset(df: pl.DataFrame, tokenizer, max_length: int, threshold: float) -> Dataset:
    df = df.drop_nulls(subset=["assembled_text", "political_saliency"])
    ds = Dataset.from_dict({
        "text": df["assembled_text"].to_list(),
        "label": (df["political_saliency"] >= threshold).cast(pl.Int64).to_list(),
    })
    return ds.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def train():
    parser = argparse.ArgumentParser(description="Train a political saliency regression model.")
    parser.add_argument("--path", default="configs/mpnet_salience.yaml", help="Path to YAML config file")
    args_cli = parser.parse_args()

    with open(args_cli.path) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model_name"]
    max_length = int(cfg.get("max_seq_length", 512))
    threshold = float(cfg.get("threshold", 0.1))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "non_political", 1: "political"},
        label2id={"non_political": 0, "political": 1},
    )

    split_dir = Path(cfg["split_dir"]) if cfg.get("split_dir") else OUT_DIR
    if not split_dir.is_absolute():
        split_dir = ROOT / split_dir

    context = build_assembled_text(pl.read_parquet(split_dir / "context.parquet"))
    exclude_ids = load_excluded_ids(split_dir, None)
    train_ids, test_ids = split_video_ids(context, exclude_ids)
    train_df, test_df = split_single_df(context, train_ids, test_ids, id_col="id")

    train_ds = _to_dataset(train_df, tokenizer, max_length, threshold)
    eval_ds = _to_dataset(test_df, tokenizer, max_length, threshold)

    training_args = cfg.get("training_args", {})
    out_dir = training_args.get("output_dir", "models/mpnet-salience")
    out_dir = str(ROOT / out_dir) if not os.path.isabs(out_dir) else out_dir
    training_args["output_dir"] = out_dir

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_args),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()

    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    trainer.state.save_to_json(str(Path(out_dir) / "trainer_state.json"))


if __name__ == "__main__":
    train()

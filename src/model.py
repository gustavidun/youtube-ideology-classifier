import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments

from src.config import OUT_DIR, ROOT

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class BradleyTerryLoss(nn.Module):
    """Pairwise logistic (Bradley-Terry / RankNet) loss with L2 score centering."""

    def __init__(self, model: SentenceTransformer, reg: float = 1e-3):
        super().__init__()
        self.model = model
        self.head = nn.Linear(model.get_embedding_dimension(), 1, bias=False)
        self.reg = reg

    def forward(self, sentence_features: list[dict[str, torch.Tensor]], labels: torch.Tensor) -> torch.Tensor:
        score_a = self.head(self.model(sentence_features[0])["sentence_embedding"]).squeeze(-1)
        score_b = self.head(self.model(sentence_features[1])["sentence_embedding"]).squeeze(-1)
        target = labels.to(device=score_a.device, dtype=score_a.dtype)
        loss = F.binary_cross_entropy_with_logits(score_a - score_b, target)
        if self.reg > 0:
            loss = loss + self.reg * (score_a.pow(2).mean() + score_b.pow(2).mean())
        return loss


def _prepare_task_dataset(ds, task: str, use_soft_labels: bool = True):
    """Select only the columns required by SentenceTransformerTrainer for each task type."""
    if task.endswith("_ranked"):
        def _to_bt_label(batch):
            scores = batch["score"]
            if use_soft_labels and "confidence" in batch:
                confs = batch["confidence"]
                labels = [
                    float(c) if s else float(1.0 - c)
                    for s, c in zip(scores, confs)
                ]
            else:
                labels = [1.0 if s else 0.0 for s in scores]
            return {"label": labels}

        ds = ds.map(_to_bt_label, batched=True)
        keep = {"sentence1", "sentence2", "label"}
        drop_cols = [c for c in ds["train"].column_names if c not in keep]
        return ds.remove_columns(drop_cols)

    # Symmetric similarity / alignment task (CoSENTLoss)
    keep = {"sentence1", "sentence2", "score"}
    drop_cols = [c for c in ds["train"].column_names if c not in keep]
    return ds.remove_columns(drop_cols)


def train():
    parser = argparse.ArgumentParser(description="Train a political sentence embedding model from a config file.")
    parser.add_argument("--path", required=True, help="Path to YAML or JSON config file")
    args_cli = parser.parse_args()

    with open(args_cli.path) as f:
        cfg = yaml.safe_load(f)

    model = SentenceTransformer(cfg["model_name"])
    if "max_seq_length" in cfg:
        model.max_seq_length = cfg["max_seq_length"]

    split_dir = Path(cfg["split_dir"]) if cfg.get("split_dir") else OUT_DIR
    if not split_dir.is_absolute():
        split_dir = ROOT / split_dir
    use_soft_labels = cfg.get("use_soft_labels", True)
    bt_reg = float(cfg.get("bt_reg", 1e-3))

    train_dict, eval_dict, loss_functions = {}, {}, {}
    for task in cfg.get("tasks", ["galtan"]):
        ds = load_dataset(
            "parquet",
            data_files={
                "train": str(split_dir / "train" / f"{task}.parquet"),
                "test": str(split_dir / "test" / f"{task}.parquet"),
            },
            keep_in_memory=True,
        )
        ds = _prepare_task_dataset(ds, task, use_soft_labels=use_soft_labels)
        task_key = f"{task}_task"
        train_dict[task_key] = ds["train"]
        eval_dict[task_key] = ds["test"]

        if task.endswith("_ranked"):
            loss_functions[task_key] = BradleyTerryLoss(model, reg=bt_reg)
        else:
            loss_functions[task_key] = losses.CoSENTLoss(model)

    training_args = cfg.get("training_args", {})
    out_dir = training_args.get("output_dir", "models/political-embedder")
    out_dir = str(ROOT / out_dir) if not os.path.isabs(out_dir) else out_dir
    training_args["output_dir"] = out_dir
    args = SentenceTransformerTrainingArguments(**training_args)

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dict,
        eval_dataset=eval_dict,
        loss=loss_functions,
    )
    trainer.train()

    model.save_pretrained(out_dir)
    trainer.state.save_to_json(str(Path(out_dir) / "trainer_state.json"))
    linear_heads = {k: fn.head.state_dict() for k, fn in loss_functions.items() if hasattr(fn, "head")}
    if linear_heads:
        torch.save(linear_heads, Path(out_dir) / "linear_heads.pt")


if __name__ == "__main__":
    train()

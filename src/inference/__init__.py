from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from src.config import MODEL_DIR

HEAD_TO_COL = {
    "overall_ranked_task": "overall_score",
    "economic_ranked_task": "economic_score",
    "galtan_ranked_task": "galtan_score",
}


def resolve_model_dir(name: str) -> Path:
    path = Path(name)
    return path if path.exists() else MODEL_DIR / name


def load_model(name: str) -> SentenceTransformer:
    model_dir = resolve_model_dir(name)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    if (model_dir / "modules.json").exists():
        model_path = model_dir
    else:
        checkpoints = sorted(
            [d for d in model_dir.glob("checkpoint-*") if d.is_dir()],
            key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
        )
        model_path = checkpoints[-1] if checkpoints else model_dir

    print(f"Loading checkpoint from: {model_path}")
    model = SentenceTransformer(str(model_path), device=device)
    print(f"Model {name} successfully loaded on {device}.")
    return model


def load_linear_heads(name: str) -> dict[str, np.ndarray]:
    heads_path = resolve_model_dir(name) / "linear_heads.pt"
    if not heads_path.exists():
        raise FileNotFoundError(f"No linear_heads.pt found at {heads_path}")
    raw = torch.load(heads_path, map_location="cpu", weights_only=True)
    return {k: state["weight"].squeeze(0).float().numpy() for k, state in raw.items()}


def encode_batch(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 1024,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    print(f"Generating embeddings for {len(texts):,} videos...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    print("Embeddings complete.")
    return embeddings


def score_texts(
    model: SentenceTransformer,
    heads: dict[str, np.ndarray],
    texts: list[str],
    batch_size: int = 64,
) -> dict[str, list[float]]:
    embeddings = encode_batch(model, texts, batch_size=batch_size, normalize_embeddings=False)
    return {
        HEAD_TO_COL.get(k, f"{k.removesuffix('_task')}_score"): (embeddings @ w).tolist()
        for k, w in heads.items()
    }

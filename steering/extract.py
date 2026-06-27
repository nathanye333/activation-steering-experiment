"""Extract uncertainty steering vectors from contrast examples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "steering_examples.jsonl"
VECTORS_DIR = ROOT / "runs" / "vectors"
DEFAULT_LAYER = 16


def load_examples(path: Path | None = None) -> tuple[list[str], list[str]]:
    path = path or DATA_PATH
    uncertain: list[str] = []
    confident: list[str] = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["label"] == "uncertain":
                uncertain.append(row["text"])
            elif row["label"] == "confident":
                confident.append(row["text"])
    return uncertain, confident


def mean_hidden_states(model, texts: list[str], batch_log_every: int = 50) -> np.ndarray:
    states = []
    for i, text in enumerate(texts):
        states.append(model.get_hidden_state(text))
        if (i + 1) % batch_log_every == 0:
            print(f"  processed {i + 1}/{len(texts)} examples")
    return np.mean(states, axis=0)


def extract_vector(
    model,
    layer: int = DEFAULT_LAYER,
    examples_path: Path | None = None,
) -> np.ndarray:
    uncertain, confident = load_examples(examples_path)
    print(f"Extracting from {len(uncertain)} uncertain / {len(confident)} confident examples")
    model.layer = layer
    mean_u = mean_hidden_states(model, uncertain)
    mean_c = mean_hidden_states(model, confident)
    vector = mean_u - mean_c
    return vector.astype(np.float32)


def save_vector(vector: np.ndarray, name: str, layer: int = DEFAULT_LAYER) -> Path:
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    path = VECTORS_DIR / f"{name}_layer{layer}.npy"
    np.save(path, vector)
    meta = {
        "name": name,
        "layer": layer,
        "shape": list(vector.shape),
        "norm": float(np.linalg.norm(vector)),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_vector(name: str, layer: int = DEFAULT_LAYER) -> np.ndarray:
    path = VECTORS_DIR / f"{name}_layer{layer}.npy"
    return np.load(path)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def sanity_check(model, vector: np.ndarray, layer: int = DEFAULT_LAYER) -> dict:
    uncertain, confident = load_examples()
    model.layer = layer
    sample_u = model.get_hidden_state(uncertain[0])
    sample_c = model.get_hidden_state(confident[0])
    return {
        "vector_norm": float(np.linalg.norm(vector)),
        "sample_uncertain_norm": float(np.linalg.norm(sample_u)),
        "sample_confident_norm": float(np.linalg.norm(sample_c)),
        "uncertain_confident_distance": cosine_distance(sample_u, sample_c),
    }

"""Activation steering injection helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from steering.extract import DEFAULT_LAYER, load_vector


def load_steering_vector(name: str = "uncertainty", layer: int = DEFAULT_LAYER) -> np.ndarray:
    return load_vector(name, layer)


def apply_steering(model, vector_path: Path | str | None = None, alpha: float = 0.0, layer: int = DEFAULT_LAYER) -> None:
    if vector_path is None:
        vector = load_steering_vector(layer=layer)
    else:
        vector = np.load(vector_path)
    model.set_steering(vector, alpha=alpha, layer=layer)

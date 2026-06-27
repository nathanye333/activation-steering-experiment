"""Shared naming helpers."""

from __future__ import annotations


def alpha_condition_name(alpha: float) -> str:
    if alpha == int(alpha):
        return f"alpha_{int(alpha)}"
    return f"alpha_{alpha}".replace(".", "p")

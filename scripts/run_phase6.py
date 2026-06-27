#!/usr/bin/env python3
"""Phase 6: generate steering data + verify cloud model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.generate_steering_data import write_examples  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: steering data + cloud setup")
    parser.add_argument("--n-per-class", type=int, default=500)
    parser.add_argument("--verify-cloud", action="store_true")
    parser.add_argument("--backend", choices=["auto", "mock", "cloud"], default="auto")
    args = parser.parse_args()

    path = write_examples(n_per_class=args.n_per_class)
    print(f"Steering examples: {path}")

    if args.verify_cloud:
        from models.cloud import get_cloud_model

        model = get_cloud_model(backend=args.backend)
        sample = "I may be wrong about this bug."
        hidden = model.get_hidden_state(sample)
        print(f"Cloud model OK. Hidden state shape: {hidden.shape}")


if __name__ == "__main__":
    main()

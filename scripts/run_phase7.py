#!/usr/bin/env python3
"""Phase 7: extract uncertainty steering vector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.cloud import get_cloud_model  # noqa: E402
from steering.extract import DEFAULT_LAYER, extract_vector, sanity_check, save_vector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: extract steering vector")
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--name", type=str, default="uncertainty")
    parser.add_argument("--backend", choices=["auto", "mock", "cloud"], default="auto")
    args = parser.parse_args()

    model = get_cloud_model(backend=args.backend)
    vector = extract_vector(model, layer=args.layer)
    path = save_vector(vector, args.name, layer=args.layer)
    check = sanity_check(model, vector, layer=args.layer)
    print(f"Saved vector to {path}")
    print(f"Sanity check: {check}")


if __name__ == "__main__":
    main()

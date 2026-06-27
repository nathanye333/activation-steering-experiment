#!/usr/bin/env python3
"""Phase 8: inject steering vector, sweep alpha."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_metrics, format_table  # noqa: E402
from harness.agent import load_prompt  # noqa: E402
from models.cloud import get_cloud_model  # noqa: E402
from scripts.run_common import add_common_args, get_tasks, run_condition  # noqa: E402
from scripts.naming import alpha_condition_name  # noqa: E402
from steering.extract import DEFAULT_LAYER, load_vector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8: alpha sweep")
    add_common_args(parser)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--alphas", type=str, default="0,0.5,1,2")
    args = parser.parse_args()

    tasks = get_tasks(args)
    alphas = [float(a) for a in args.alphas.split(",")]
    vector = load_vector("uncertainty", layer=args.layer)

    for alpha in alphas:
        condition = alpha_condition_name(alpha)
        model = get_cloud_model(backend=args.backend)
        model.set_steering(vector, alpha=alpha, layer=args.layer)

        def on_alpha_change(a: float) -> None:
            model.alpha = a

        run_condition(
            condition,
            tasks,
            model,
            system_prompt=load_prompt("baseline"),
            alpha=alpha,
            max_iterations=args.max_iterations,
            max_tokens=args.max_tokens,
            on_alpha_change=on_alpha_change,
        )

    metrics = [compute_metrics(alpha_condition_name(a)) for a in alphas]
    print("\n" + format_table([m for m in metrics if m.num_tasks > 0]))


if __name__ == "__main__":
    main()

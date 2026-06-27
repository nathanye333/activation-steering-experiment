#!/usr/bin/env python3
"""Phase 9: adaptive activation steering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.bootstrap import compare_conditions  # noqa: E402
from analysis.metrics import compute_metrics, format_table  # noqa: E402
from harness.agent import load_prompt  # noqa: E402
from models.cloud import get_cloud_model  # noqa: E402
from scripts.run_common import add_common_args, get_tasks, run_condition  # noqa: E402
from scripts.naming import alpha_condition_name  # noqa: E402
from steering.extract import DEFAULT_LAYER, load_vector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9: adaptive activation steering")
    add_common_args(parser)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    args = parser.parse_args()

    tasks = get_tasks(args)
    vector = load_vector("uncertainty", layer=args.layer)
    model = get_cloud_model(backend=args.backend)
    model.set_steering(vector, alpha=0.0, layer=args.layer)

    def on_alpha_change(alpha: float) -> None:
        model.alpha = alpha

    run_condition(
        "adaptive_activation",
        tasks,
        model,
        system_prompt=load_prompt("baseline"),
        prompt_mode="fixed",
        max_iterations=args.max_iterations,
        max_tokens=args.max_tokens,
        on_alpha_change=on_alpha_change,
    )

    alpha0 = compute_metrics(alpha_condition_name(0))
    adaptive_act = compute_metrics("adaptive_activation")
    adaptive_prompt = compute_metrics("adaptive_prompt")

    print("\n" + format_table([m for m in [alpha0, adaptive_act, adaptive_prompt] if m.num_tasks > 0]))

    if alpha0.num_tasks and adaptive_act.num_tasks:
        print("\n" + compare_conditions(alpha0.successes, adaptive_act.successes, alpha_condition_name(0), "adaptive_activation"))


if __name__ == "__main__":
    main()

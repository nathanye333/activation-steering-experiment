#!/usr/bin/env python3
"""Phase 4: uncertainty + length-matched control prompts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_metrics, format_table  # noqa: E402
from harness.agent import load_prompt  # noqa: E402
from scripts.run_common import add_common_args, get_model_for_backend, get_tasks, run_condition  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: prompt steering")
    add_common_args(parser)
    args = parser.parse_args()

    tasks = get_tasks(args)
    model = get_model_for_backend(args.backend)

    for condition, prompt_name in [
        ("uncertainty", "uncertainty"),
        ("control", "control_length_matched"),
    ]:
        run_condition(
            condition,
            tasks,
            model,
            system_prompt=load_prompt(prompt_name),
            max_iterations=args.max_iterations,
            max_tokens=args.max_tokens,
        )

    metrics = [
        compute_metrics("baseline"),
        compute_metrics("uncertainty"),
        compute_metrics("control"),
    ]
    print("\n" + format_table([m for m in metrics if m.num_tasks > 0]))


if __name__ == "__main__":
    main()

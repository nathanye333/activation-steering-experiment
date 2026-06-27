#!/usr/bin/env python3
"""Phase 3: baseline prompt over all tasks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_metrics, format_table  # noqa: E402
from scripts.run_common import add_common_args, get_model_for_backend, get_tasks, run_condition  # noqa: E402
from harness.agent import load_prompt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: baseline")
    add_common_args(parser)
    args = parser.parse_args()

    tasks = get_tasks(args)
    if not tasks:
        print("No tasks found. Run: python3 scripts/build_tasks.py")
        sys.exit(1)

    model = get_model_for_backend(args.backend)
    run_condition(
        "baseline",
        tasks,
        model,
        system_prompt=load_prompt("baseline"),
        max_iterations=args.max_iterations,
        max_tokens=args.max_tokens,
    )
    metrics = compute_metrics("baseline")
    print("\n" + format_table([metrics]))


if __name__ == "__main__":
    main()

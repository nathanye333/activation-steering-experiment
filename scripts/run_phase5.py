#!/usr/bin/env python3
"""Phase 5: adaptive prompt steering + decision gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.bootstrap import compare_conditions  # noqa: E402
from analysis.metrics import compute_metrics, format_table  # noqa: E402
from scripts.run_common import add_common_args, get_model_for_backend, get_tasks, run_condition  # noqa: E402


def decision_gate(baseline, adaptive) -> str:
    diff = adaptive.success_rate - baseline.success_rate
    if diff > 0.05:
        return "PROCEED: adaptive prompt shows promising improvement (>5pp). Cloud phases recommended."
    if diff > 0:
        return "CAUTION: small positive effect. Consider cloud phases with reduced scope."
    return "STOP: no improvement from adaptive prompt. Reconsider cloud GPU spend for activation steering."


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: adaptive prompt")
    add_common_args(parser)
    args = parser.parse_args()

    tasks = get_tasks(args)
    model = get_model_for_backend(args.backend)

    run_condition(
        "adaptive_prompt",
        tasks,
        model,
        prompt_mode="adaptive",
        max_iterations=args.max_iterations,
        max_tokens=args.max_tokens,
    )

    baseline = compute_metrics("baseline")
    adaptive = compute_metrics("adaptive_prompt")
    uncertainty = compute_metrics("uncertainty")
    control = compute_metrics("control")

    print("\n" + format_table([m for m in [baseline, uncertainty, control, adaptive] if m.num_tasks > 0]))

    if baseline.num_tasks and adaptive.num_tasks:
        print("\n" + compare_conditions(baseline.successes, adaptive.successes, "baseline", "adaptive_prompt"))
        print("\nDecision gate:", decision_gate(baseline, adaptive))


if __name__ == "__main__":
    main()

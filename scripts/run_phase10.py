#!/usr/bin/env python3
"""Phase 10: final analysis tables and hypothesis-switching stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.bootstrap import bootstrap_ci, compare_conditions  # noqa: E402
from analysis.hypothesis_switch import hypothesis_switch_table  # noqa: E402
from analysis.metrics import compute_metrics, format_table  # noqa: E402
from scripts.naming import alpha_condition_name  # noqa: E402


DEFAULT_CONDITIONS = [
    "baseline",
    "uncertainty",
    "control",
    "adaptive_prompt",
    alpha_condition_name(0),
    alpha_condition_name(0.5),
    alpha_condition_name(1),
    alpha_condition_name(2),
    "adaptive_activation",
    "trajectory_steer",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10: analysis")
    parser.add_argument("--conditions", type=str, default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "analysis_summary.json")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    metrics = [compute_metrics(c) for c in conditions if compute_metrics(c).num_tasks > 0]

    report_lines = ["# Experiment Analysis Summary", "", "## Success Metrics", format_table(metrics), ""]

    report_lines.append("## Bootstrap 95% CIs (success rate)")
    for m in metrics:
        point, lo, hi = bootstrap_ci(m.successes)
        report_lines.append(f"  {m.condition}: {point:.1%} [{lo:.1%}, {hi:.1%}]")
    report_lines.append("")

    report_lines.append("## Hypothesis Switching")
    report_lines.append(hypothesis_switch_table([m.condition for m in metrics]))
    report_lines.append("")

    if compute_metrics("baseline").num_tasks and compute_metrics("adaptive_prompt").num_tasks:
        report_lines.append("## Key Comparisons")
        b = compute_metrics("baseline")
        a = compute_metrics("adaptive_prompt")
        report_lines.append(compare_conditions(b.successes, a.successes, "baseline", "adaptive_prompt"))
        report_lines.append("")

    a0_name = alpha_condition_name(0)
    if compute_metrics(a0_name).num_tasks and compute_metrics("adaptive_activation").num_tasks:
        a0 = compute_metrics(a0_name)
        aa = compute_metrics("adaptive_activation")
        report_lines.append(compare_conditions(a0.successes, aa.successes, a0_name, "adaptive_activation"))

    report = "\n".join(report_lines)
    print(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "conditions": [
            {
                "condition": m.condition,
                "success_rate": m.success_rate,
                "avg_iterations": m.avg_iterations,
                "avg_tokens": m.avg_tokens,
                "num_tasks": m.num_tasks,
                "bootstrap_ci": bootstrap_ci(m.successes),
            }
            for m in metrics
        ]
    }
    args.output.write_text(json.dumps(summary, indent=2))
    (args.output.with_suffix(".txt")).write_text(report)
    print(f"\nSaved to {args.output} and {args.output.with_suffix('.txt')}")


if __name__ == "__main__":
    main()

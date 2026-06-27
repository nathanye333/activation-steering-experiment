"""Aggregate experiment metrics from run logs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"


@dataclass
class ConditionMetrics:
    condition: str
    num_tasks: int
    success_rate: float
    avg_iterations: float
    avg_tokens: float
    successes: list[bool]


def load_run_summaries(condition_dir: Path) -> list[dict]:
    summaries = []
    for path in sorted(condition_dir.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "summary":
                    summaries.append(row)
                    break
    return summaries


def load_run_iterations(condition_dir: Path) -> list[list[dict]]:
    all_iters: list[list[dict]] = []
    for path in sorted(condition_dir.glob("*.jsonl")):
        iters: list[dict] = []
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "iteration":
                    iters.append(row)
        all_iters.append(iters)
    return all_iters


def compute_metrics(condition: str, runs_dir: Path | None = None) -> ConditionMetrics:
    runs_dir = runs_dir or RUNS_DIR
    condition_dir = runs_dir / condition
    if not condition_dir.exists():
        return ConditionMetrics(condition, 0, 0.0, 0.0, 0.0, [])

    summaries = load_run_summaries(condition_dir)
    iterations = load_run_iterations(condition_dir)
    successes = [s["final_success"] for s in summaries]
    num = len(successes) or 1
    avg_iters = sum(s["num_iterations"] for s in summaries) / num
    total_tokens = sum(sum(it.get("tokens", 0) for it in its) for its in iterations)
    num_iters = sum(len(its) for its in iterations) or 1

    return ConditionMetrics(
        condition=condition,
        num_tasks=len(summaries),
        success_rate=sum(successes) / num,
        avg_iterations=avg_iters,
        avg_tokens=total_tokens / num_iters,
        successes=successes,
    )


def format_table(metrics_list: list[ConditionMetrics]) -> str:
    header = f"{'Condition':<25} {'Success':>10} {'AvgIter':>10} {'AvgTok':>10} {'N':>5}"
    lines = [header, "-" * len(header)]
    for m in metrics_list:
        lines.append(
            f"{m.condition:<25} {m.success_rate:>9.1%} {m.avg_iterations:>10.2f} "
            f"{m.avg_tokens:>10.1f} {m.num_tasks:>5}"
        )
    return "\n".join(lines)

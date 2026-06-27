"""Measure hypothesis switching across agent iterations."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"


def normalize_hypothesis(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def hypotheses_from_run(path: Path) -> list[str]:
    hyps: list[str] = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("type") == "iteration" and row.get("hypothesis"):
                hyps.append(normalize_hypothesis(row["hypothesis"]))
    return hyps


def count_switches(hypotheses: list[str]) -> int:
    if len(hypotheses) <= 1:
        return 0
    switches = 0
    for i in range(1, len(hypotheses)):
        if hypotheses[i] and hypotheses[i - 1] and hypotheses[i] != hypotheses[i - 1]:
            switches += 1
    return switches


def distinct_hypotheses(hypotheses: list[str]) -> int:
    return len({h for h in hypotheses if h})


def condition_hypothesis_stats(condition: str, runs_dir: Path | None = None) -> dict:
    runs_dir = runs_dir or RUNS_DIR
    condition_dir = runs_dir / condition
    if not condition_dir.exists():
        return {"condition": condition, "mean_switches": 0.0, "mean_distinct": 0.0, "n": 0}

    switches: list[int] = []
    distinct: list[int] = []
    for path in sorted(condition_dir.glob("*.jsonl")):
        hyps = hypotheses_from_run(path)
        switches.append(count_switches(hyps))
        distinct.append(distinct_hypotheses(hyps))

    n = len(switches) or 1
    return {
        "condition": condition,
        "mean_switches": sum(switches) / n,
        "mean_distinct": sum(distinct) / n,
        "n": len(switches),
    }


def hypothesis_switch_table(conditions: list[str], runs_dir: Path | None = None) -> str:
    stats = [condition_hypothesis_stats(c, runs_dir) for c in conditions]
    header = f"{'Condition':<25} {'MeanSwitches':>14} {'MeanDistinct':>14} {'N':>5}"
    lines = [header, "-" * len(header)]
    for s in stats:
        lines.append(
            f"{s['condition']:<25} {s['mean_switches']:>14.2f} "
            f"{s['mean_distinct']:>14.2f} {s['n']:>5}"
        )
    return "\n".join(lines)

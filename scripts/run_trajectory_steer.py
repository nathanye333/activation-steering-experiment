#!/usr/bin/env python3
"""Stretch: trajectory-based steering vector (success vs fail)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_metrics, format_table  # noqa: E402
from harness.agent import build_task_prompt, load_prompt, load_run, save_run, run_agent, AgentConfig  # noqa: E402
from harness.tasks import get_task, load_tasks  # noqa: E402
from models.cloud import get_cloud_model  # noqa: E402
from scripts.run_common import add_common_args, get_tasks  # noqa: E402
from steering.extract import DEFAULT_LAYER, save_vector  # noqa: E402


def collect_trajectory_states(model, condition: str = "baseline") -> tuple[list[np.ndarray], list[np.ndarray]]:
    runs_dir = ROOT / "runs" / condition
    success_states: list[np.ndarray] = []
    fail_states: list[np.ndarray] = []

    for path in sorted(runs_dir.glob("*.jsonl")):
        run = load_run(path)
        if not run.iterations:
            continue
        task = get_task(run.task_id)
        prompt = build_task_prompt(task, load_prompt("baseline"))
        state = model.get_hidden_state(prompt)
        if run.final_success:
            success_states.append(state)
        else:
            fail_states.append(state)

    return success_states, fail_states


def main() -> None:
    parser = argparse.ArgumentParser(description="Stretch: trajectory steering")
    add_common_args(parser)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--source-condition", type=str, default="baseline")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    model = get_cloud_model(backend=args.backend)
    model.layer = args.layer

    success_states, fail_states = collect_trajectory_states(model, args.source_condition)
    if not success_states or not fail_states:
        print("Need both successful and failed trajectories. Run baseline first.")
        sys.exit(1)

    vector = np.mean(success_states, axis=0) - np.mean(fail_states, axis=0)
    path = save_vector(vector.astype(np.float32), "trajectory", layer=args.layer)
    print(f"Saved trajectory vector to {path} ({len(success_states)} success, {len(fail_states)} fail)")

    if args.extract_only:
        return

    tasks = get_tasks(args)
    model.set_steering(vector.astype(np.float32), alpha=1.0, layer=args.layer)
    for i, task in enumerate(tasks):
        print(f"[trajectory_steer] {i + 1}/{len(tasks)} {task.id}")
        config = AgentConfig(condition="trajectory_steer", system_prompt=load_prompt("baseline"))
        result = run_agent(task, model, config)
        save_run(result)

    print("\n" + format_table([compute_metrics("trajectory_steer")]))


if __name__ == "__main__":
    main()

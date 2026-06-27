"""Shared runner utilities for experiment phases."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.agent import AgentConfig, load_prompt, run_agent, save_run  # noqa: E402
from harness.tasks import load_tasks  # noqa: E402


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=["auto", "local", "mock", "cloud"], default="auto")
    parser.add_argument("--tasks", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--task-id", type=str, default=None, help="Run single task by id")


def get_tasks(args: argparse.Namespace):
    tasks = load_tasks()
    if args.task_id:
        tasks = [t for t in tasks if t.id == args.task_id]
    if args.tasks:
        tasks = tasks[: args.tasks]
    return tasks


def get_model_for_backend(backend: str):
    if backend == "cloud":
        from models.cloud import get_cloud_model

        return get_cloud_model(backend=os.environ.get("USE_MOCK_MODEL") and "mock" or "auto")
    from models.local import get_model

    return get_model(backend=backend if backend != "auto" else ("mock" if os.environ.get("USE_MOCK_MODEL") == "1" else "local"))


def run_condition(
    condition: str,
    tasks,
    model,
    *,
    system_prompt: str = "",
    prompt_mode: str = "fixed",
    alpha: float = 0.0,
    max_iterations: int = 5,
    max_tokens: int = 1024,
    on_alpha_change=None,
) -> list:
    results = []
    for i, task in enumerate(tasks):
        print(f"[{condition}] {i + 1}/{len(tasks)} {task.id}")
        if hasattr(model, "reset"):
            model.reset()
        config = AgentConfig(
            condition=condition,
            max_iterations=max_iterations,
            max_tokens=max_tokens,
            alpha=alpha,
            prompt_mode=prompt_mode,
            system_prompt=system_prompt,
        )
        result = run_agent(task, model, config, on_alpha_change=on_alpha_change)
        save_run(result)
        results.append(result)
        print(f"  success={result.final_success} iters={result.num_iterations}")
    return results

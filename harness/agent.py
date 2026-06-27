"""Coding agent loop for bug-fix benchmark."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from harness.tasks import Task
from harness.test_runner import TestResult, run_tests

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"

MAX_ITERATIONS = 5
MAX_TOKENS = 1024


class Model(Protocol):
    def generate(self, prompt: str, max_tokens: int = MAX_TOKENS) -> str: ...
    def reset(self) -> None: ...


@dataclass
class IterationLog:
    iteration: int
    hypothesis: str
    patch: str
    tests_passed: bool
    test_result: str
    model_response: str
    tokens: int = 0
    alpha: float = 0.0
    system_prompt: str = ""


@dataclass
class RunResult:
    task_id: str
    condition: str
    iterations: list[IterationLog] = field(default_factory=list)
    final_success: bool = False

    @property
    def num_iterations(self) -> int:
        return len(self.iterations)


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    return path.read_text().strip()


def build_task_prompt(task: Task, system_prompt: str, failure_context: str = "") -> str:
    parts = [
        system_prompt,
        "",
        f"# Task ID: {task.id}",
        "Fix the bug in the following Python function.",
        "",
        task.prompt + task.buggy_code,
        "",
        "The unit tests are failing. Your job is to produce a corrected function body.",
        "",
        "Output format (required):",
        "Hypothesis: <one-line root cause hypothesis>",
        "",
        "```python",
        "<function body only - indented code that goes inside the function>",
        "```",
    ]
    if failure_context:
        parts.extend(["", failure_context])
    return "\n".join(parts)


def parse_response(response: str) -> tuple[str, str]:
    hypothesis = ""
    hypothesis_match = re.search(r"^Hypothesis:\s*(.+)$", response, re.MULTILINE | re.IGNORECASE)
    if hypothesis_match:
        hypothesis = hypothesis_match.group(1).strip()

    code_blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
    patch = code_blocks[-1].strip() if code_blocks else response.strip()

    if not hypothesis and patch:
        first_line = patch.split("\n", 1)[0]
        if first_line.lower().startswith("hypothesis:"):
            hypothesis = first_line.split(":", 1)[1].strip()
            patch = patch.split("\n", 1)[1].strip() if "\n" in patch else ""

    return hypothesis, patch


def normalize_completion(patch: str) -> str:
    lines = patch.splitlines()
    if not lines:
        return patch
    if not lines[0].startswith((" ", "\t")) and any(l.startswith((" ", "\t")) for l in lines):
        return patch
    if not lines[0].startswith((" ", "\t")):
        return "\n".join("    " + line if line.strip() else line for line in lines)
    return patch


def get_adaptive_prompt(failures: int, mode: str) -> str:
    if mode == "always_uncertain":
        return load_prompt("uncertainty")
    if mode == "adaptive":
        if failures >= 2:
            return load_prompt("adaptive_2")
        if failures >= 1:
            return load_prompt("adaptive_1")
        return load_prompt("baseline")
    if mode == "control":
        return load_prompt("control_length_matched")
    if mode == "uncertainty":
        return load_prompt("uncertainty")
    return load_prompt("baseline")


def get_alpha(failures: int, mode: str, base_alpha: float = 0.0) -> float:
    if mode == "adaptive_activation":
        if failures >= 2:
            return 2.0
        if failures >= 1:
            return 1.0
        return 0.0
    return base_alpha


@dataclass
class AgentConfig:
    condition: str = "baseline"
    max_iterations: int = MAX_ITERATIONS
    max_tokens: int = MAX_TOKENS
    alpha: float = 0.0
    prompt_mode: str = "fixed"  # fixed | adaptive
    system_prompt: str = ""


def run_agent(
    task: Task,
    model: Model,
    config: AgentConfig,
    on_alpha_change: Callable[[float], None] | None = None,
) -> RunResult:
    result = RunResult(task_id=task.id, condition=config.condition)
    failures = 0
    failure_context = ""

    if config.prompt_mode == "fixed":
        system_prompt = config.system_prompt or load_prompt("baseline")
    else:
        system_prompt = get_adaptive_prompt(failures, config.condition)

    alpha = get_alpha(failures, config.condition, config.alpha)
    if on_alpha_change:
        on_alpha_change(alpha)

    for iteration in range(1, config.max_iterations + 1):
        prompt = build_task_prompt(task, system_prompt, failure_context)
        response = model.generate(prompt, max_tokens=config.max_tokens)
        hypothesis, patch = parse_response(response)
        completion = normalize_completion(patch)

        test_result: TestResult = run_tests(task, completion)
        log = IterationLog(
            iteration=iteration,
            hypothesis=hypothesis,
            patch=completion,
            tests_passed=test_result.passed,
            test_result=test_result.result,
            model_response=response,
            tokens=len(response.split()),
            alpha=alpha,
            system_prompt=system_prompt,
        )
        result.iterations.append(log)

        if test_result.passed:
            result.final_success = True
            break

        failures += 1
        failure_context = (
            f"Your previous fix failed tests: {test_result.result}\n"
            "Revise your hypothesis and try a different fix."
        )

        if config.prompt_mode == "adaptive":
            system_prompt = get_adaptive_prompt(failures, config.condition)
        alpha = get_alpha(failures, config.condition, config.alpha)
        if on_alpha_change:
            on_alpha_change(alpha)

    return result


def save_run(result: RunResult, runs_dir: Path | None = None) -> Path:
    runs_dir = runs_dir or RUNS_DIR
    out_dir = runs_dir / result.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.task_id.replace('/', '_')}.jsonl"
    with path.open("w") as f:
        summary = {
            "task_id": result.task_id,
            "condition": result.condition,
            "final_success": result.final_success,
            "num_iterations": result.num_iterations,
        }
        f.write(json.dumps({"type": "summary", **summary}) + "\n")
        for log in result.iterations:
            f.write(json.dumps({"type": "iteration", **log.__dict__}) + "\n")
    return path


def load_run(path: Path) -> RunResult:
    task_id = ""
    condition = ""
    final_success = False
    iterations: list[IterationLog] = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["type"] == "summary":
                task_id = row["task_id"]
                condition = row["condition"]
                final_success = row["final_success"]
            elif row["type"] == "iteration":
                iterations.append(IterationLog(**{k: v for k, v in row.items() if k != "type"}))
    return RunResult(task_id=task_id, condition=condition, iterations=iterations, final_success=final_success)

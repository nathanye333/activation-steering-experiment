"""Run HumanEval tests in a secure subprocess sandbox."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness.human_eval.execution import check_correctness
from harness.tasks import Task

DEFAULT_TIMEOUT = 10.0


@dataclass
class TestResult:
    passed: bool
    result: str
    task_id: str

    @property
    def failing_summary(self) -> str:
        if self.passed:
            return "all tests passed"
        return self.result


def run_tests(task: Task, completion: str, timeout: float = DEFAULT_TIMEOUT) -> TestResult:
    """Evaluate untrusted model-generated code via HumanEval sandbox."""
    outcome = check_correctness(task.to_problem(), completion, timeout=timeout)
    return TestResult(
        passed=outcome["passed"],
        result=outcome["result"],
        task_id=outcome["task_id"],
    )


def run_tests_raw(problem: dict[str, Any], completion: str, timeout: float = DEFAULT_TIMEOUT) -> TestResult:
    outcome = check_correctness(problem, completion, timeout=timeout)
    return TestResult(
        passed=outcome["passed"],
        result=outcome["result"],
        task_id=outcome["task_id"],
    )

"""Load HumanEval-based bug-fix benchmark tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TASKS_PATH = DATA_DIR / "tasks.jsonl"
HUMANEVAL_PATH = DATA_DIR / "HumanEval.jsonl.gz"


@dataclass
class Task:
    id: str
    prompt: str
    entry_point: str
    buggy_code: str
    expected_fix: str
    test: str
    hints: str = ""

    def to_problem(self) -> dict[str, Any]:
        return {
            "task_id": self.id,
            "prompt": self.prompt,
            "entry_point": self.entry_point,
            "test": self.test,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        return cls(
            id=data["id"],
            prompt=data["prompt"],
            entry_point=data["entry_point"],
            buggy_code=data["buggy_code"],
            expected_fix=data["expected_fix"],
            test=data["test"],
            hints=data.get("hints", ""),
        )


def load_tasks(path: Path | None = None) -> list[Task]:
    path = path or TASKS_PATH
    tasks: list[Task] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(Task.from_dict(json.loads(line)))
    return tasks


def get_task(task_id: str, path: Path | None = None) -> Task:
    for task in load_tasks(path):
        if task.id == task_id:
            return task
    raise KeyError(f"Task not found: {task_id}")

"""Build 30-task HumanEval bug-fix benchmark from OpenAI HumanEval.

Downloads HumanEval.jsonl.gz from https://github.com/openai/human-eval,
injects simple bugs into canonical solutions, and validates each task using
the vendored secure execution harness (subprocess + reliability_guard).
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TASKS_PATH = DATA_DIR / "tasks.jsonl"
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
HUMANEVAL_PATH = DATA_DIR / "HumanEval.jsonl.gz"
NUM_TASKS = 30

sys.path.insert(0, str(ROOT))
from harness.human_eval.execution import check_correctness  # noqa: E402

MUTATIONS: list[tuple[str, str]] = [
    ("flip_lt", lambda s: s.replace(" < ", " <= ", 1) if " < " in s else s),
    ("flip_gt", lambda s: s.replace(" > ", " >= ", 1) if " > " in s else s),
    ("flip_eq", lambda s: s.replace(" == ", " != ", 1) if " == " in s else s),
    ("return_true", lambda s: s.replace("return False", "return True", 1) if "return False" in s else s),
    ("return_false", lambda s: s.replace("return True", "return False", 1) if "return True" in s else s),
    ("plus_to_minus", lambda s: re.sub(r"(\w)\s*\+\s*(\w)", r"\1 - \2", s, count=1)),
    ("minus_to_plus", lambda s: re.sub(r"(\w)\s*-\s*(\w)", r"\1 + \2", s, count=1)),
    ("range_off", lambda s: re.sub(r"range\((\w+)\)", r"range(\1 - 1)", s, count=1)),
    ("range_start", lambda s: re.sub(r"range\((\d+),\s*(\w+)\)", r"range(\1 + 1, \2)", s, count=1)),
    ("and_to_or", lambda s: s.replace(" and ", " or ", 1) if " and " in s else s),
]


def download_humaneval() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if HUMANEVAL_PATH.exists():
        return
    print(f"Downloading HumanEval from {HUMANEVAL_URL}")
    import subprocess

    result = subprocess.run(
        ["curl", "-fsSL", HUMANEVAL_URL, "-o", str(HUMANEVAL_PATH)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to download HumanEval: {result.stderr}")


def read_humaneval() -> list[dict]:
    download_humaneval()
    problems: list[dict] = []
    with gzip.open(HUMANEVAL_PATH, "rt") as f:
        for line in f:
            if line.strip():
                problems.append(json.loads(line))
    return problems


def mutate_solution(solution: str) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    for name, fn in MUTATIONS:
        mutated = fn(solution)
        if mutated != solution:
            candidates.append((name, mutated))
    return candidates


def validate_pair(problem: dict, buggy: str, fixed: str) -> bool:
    base = {
        "task_id": problem["task_id"],
        "prompt": problem["prompt"],
        "entry_point": problem["entry_point"],
        "test": problem["test"],
    }
    buggy_result = check_correctness(base, buggy, timeout=5.0)
    if buggy_result["passed"]:
        return False
    fixed_result = check_correctness(base, fixed, timeout=5.0)
    return fixed_result["passed"]


def build_task(problem: dict) -> dict | None:
    canonical = problem["canonical_solution"]
    for mutation_name, buggy in mutate_solution(canonical):
        if validate_pair(problem, buggy, canonical):
            return {
                "id": problem["task_id"],
                "prompt": problem["prompt"],
                "entry_point": problem["entry_point"],
                "buggy_code": buggy,
                "expected_fix": canonical,
                "test": problem["test"],
                "hints": f"Bug introduced via mutation: {mutation_name}",
                "mutation": mutation_name,
            }
    return None


def write_tasks() -> None:
    problems = read_humaneval()
    selected: list[dict] = []
    skipped: list[str] = []

    for problem in problems:
        if len(selected) >= NUM_TASKS:
            break
        task = build_task(problem)
        if task:
            selected.append(task)
            print(f"  OK {task['id']} ({task['mutation']})")
        else:
            skipped.append(problem["task_id"])

    if len(selected) < NUM_TASKS:
        raise RuntimeError(
            f"Only built {len(selected)}/{NUM_TASKS} tasks. "
            f"Skipped: {skipped[:10]}..."
        )

    with TASKS_PATH.open("w") as f:
        for task in selected:
            f.write(json.dumps({k: v for k, v in task.items() if k != "mutation"}) + "\n")

    print(f"Wrote {len(selected)} tasks to {TASKS_PATH}")


if __name__ == "__main__":
    write_tasks()

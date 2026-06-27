#!/usr/bin/env python3
"""Verify HumanEval bug-fix tasks: buggy fails, fix passes (secure sandbox)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.human_eval.execution import check_correctness  # noqa: E402
from harness.tasks import load_tasks  # noqa: E402


def main() -> None:
    tasks = load_tasks()
    if not tasks:
        print("No tasks. Run: python3 scripts/build_tasks.py")
        sys.exit(1)

    failed = 0
    for task in tasks:
        problem = task.to_problem()
        buggy = check_correctness(problem, task.buggy_code, timeout=5.0)
        fixed = check_correctness(problem, task.expected_fix, timeout=5.0)
        ok = not buggy["passed"] and fixed["passed"]
        status = "OK" if ok else "FAIL"
        print(f"{status} {task.id}: buggy={buggy['result']} fixed={fixed['result']}")
        if not ok:
            failed += 1

    print(f"\n{len(tasks) - failed}/{len(tasks)} tasks valid")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

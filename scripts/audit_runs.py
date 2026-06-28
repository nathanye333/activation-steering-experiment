#!/usr/bin/env python3
"""Audit run logs for pipeline health."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.agent import load_prompt  # noqa: E402

ADAPTIVE_1 = load_prompt("adaptive_1")
ADAPTIVE_2 = load_prompt("adaptive_2")
BASELINE = load_prompt("baseline")


def audit_runs() -> int:
    runs = ROOT / "runs"
    issues: list[str] = []
    stats: dict[str, dict] = {}

    for cond_dir in sorted(runs.iterdir()):
        if not cond_dir.is_dir() or cond_dir.name == "vectors":
            continue
        cond = cond_dir.name
        files = sorted(cond_dir.glob("*.jsonl"))
        if not files:
            continue

        successes = 0
        empty_resp = 0
        repeat_resp = 0
        empty_test = 0
        empty_patch = 0
        adaptive_fail = 0
        iter_counts: list[int] = []
        token_counts: list[int] = []
        hyp_changes = 0
        hyp_same_all = 0

        for path in files:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            summary = next(r for r in rows if r["type"] == "summary")
            iters = [r for r in rows if r["type"] == "iteration"]
            successes += int(summary["final_success"])
            iter_counts.append(summary["num_iterations"])
            token_counts.extend(i.get("tokens", 0) for i in iters)

            responses = [i["model_response"] for i in iters]
            if any(r == "" for r in responses):
                empty_resp += 1
                issues.append(f"{cond}/{path.name}: empty model_response")
            if len(iters) > 1 and len(set(responses)) == 1:
                repeat_resp += 1
                issues.append(f"{cond}/{path.name}: identical responses on all iterations")
            if any(i["test_result"] in ("failed: ", "failed:") for i in iters if not i["tests_passed"]):
                empty_test += 1
                issues.append(f"{cond}/{path.name}: empty test_result")
            if any(not i["patch"].strip() for i in iters):
                empty_patch += 1
                issues.append(f"{cond}/{path.name}: empty patch submitted")

            hyps = [i["hypothesis"] for i in iters]
            if len(set(hyps)) > 1:
                hyp_changes += 1
            elif len(iters) > 1:
                hyp_same_all += 1

            if cond == "adaptive_prompt" and len(iters) > 1:
                failed_before_last = any(not i["tests_passed"] for i in iters[:-1])
                prompts = [i["system_prompt"] for i in iters]
                if failed_before_last:
                    iter2_prompt = prompts[1] if len(prompts) > 1 else ""
                    if ADAPTIVE_1 not in iter2_prompt and BASELINE in iter2_prompt:
                        adaptive_fail += 1
                        issues.append(f"{cond}/{path.name}: iteration 2 still on baseline prompt")
                    failures = sum(1 for i in iters if not i["tests_passed"])
                    if failures >= 2:
                        later = prompts[2] if len(prompts) > 2 else ""
                        if ADAPTIVE_2 not in later and ADAPTIVE_1 in iter2_prompt:
                            issues.append(f"{cond}/{path.name}: iteration 3+ missing adaptive_2 prompt")

        stats[cond] = {
            "n": len(files),
            "success": successes,
            "rate": successes / len(files),
            "avg_iter": sum(iter_counts) / len(iter_counts),
            "avg_tok": sum(token_counts) / len(token_counts) if token_counts else 0,
            "empty_resp": empty_resp,
            "repeat_resp": repeat_resp,
            "empty_test": empty_test,
            "empty_patch": empty_patch,
            "adaptive_fail": adaptive_fail,
            "hyp_changes": hyp_changes,
            "hyp_same_all": hyp_same_all,
        }

    print("=== PER-CONDITION AUDIT ===")
    for cond, s in stats.items():
        print(
            f"{cond}: {s['success']}/{s['n']} ({s['rate']:.1%}) "
            f"avg_iter={s['avg_iter']:.2f} avg_tok={s['avg_tok']:.1f}"
        )
        print(
            f"  empty_resp={s['empty_resp']} repeat_all={s['repeat_resp']} "
            f"empty_test={s['empty_test']} empty_patch={s['empty_patch']}"
        )
        print(
            f"  hyp_changes={s['hyp_changes']} hyp_same_all={s['hyp_same_all']} "
            f"adaptive_fail={s['adaptive_fail']}"
        )

    print("\n=== ISSUES ===")
    if not issues:
        print("None found.")
    else:
        for issue in issues:
            print(issue)
        print(f"\nTotal issues: {len(issues)}")

    print("\n=== TASK-LEVEL SUMMARY ===")
    conds = [c for c in stats if c in ("baseline", "uncertainty", "control", "adaptive_prompt")]
    by_task: dict[str, dict[str, bool]] = {}
    for cond in conds:
        for path in sorted((runs / cond).glob("*.jsonl")):
            summary = json.loads(path.read_text().splitlines()[0])
            by_task.setdefault(summary["task_id"], {})[cond] = summary["final_success"]

    all_pass = sum(1 for outcomes in by_task.values() if all(outcomes.get(c) for c in conds))
    all_fail = sum(1 for outcomes in by_task.values() if not any(outcomes.get(c) for c in conds))
    split = sum(1 for outcomes in by_task.values() if len({outcomes.get(c) for c in conds}) > 1)
    flip_ba = [
        tid for tid, outcomes in by_task.items()
        if outcomes.get("baseline") != outcomes.get("adaptive_prompt")
    ]
    print(f"All conditions pass: {all_pass}/30")
    print(f"All conditions fail: {all_fail}/30")
    print(f"Split outcomes across conditions: {split}/30")
    print(f"Baseline vs adaptive differ: {len(flip_ba)}/30")

    return len(issues)


if __name__ == "__main__":
    raise SystemExit(audit_runs())

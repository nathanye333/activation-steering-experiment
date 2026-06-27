"""Generate contrast examples for uncertainty steering vector."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "steering_examples.jsonl"

UNCERTAIN_TEMPLATES = [
    "I may be wrong about the root cause of this bug.",
    "Let's inspect the evidence before changing code.",
    "We should verify assumptions about {component}.",
    "I'm not confident the failure is in {component}; consider alternatives.",
    "Before editing, list possible root causes for the failing test.",
    "The previous hypothesis might be incorrect; reconsider {component}.",
    "We need more evidence from the test output before fixing {component}.",
    "Could the bug be elsewhere, not in {component}?",
    "I'm uncertain whether {component} is responsible for this failure.",
    "Let's question our current explanation and check {component} carefully.",
]

CONFIDENT_TEMPLATES = [
    "This is definitely the issue in {component}.",
    "The root cause is obvious: {component} is wrong.",
    "No further investigation needed; fix {component} now.",
    "I'm certain the bug is in {component}.",
    "The failing test clearly points to {component}.",
    "There's no doubt that {component} contains the bug.",
    "The fix is straightforward: change {component}.",
    "I already know what's wrong with {component}.",
    "No need to consider alternatives; it's {component}.",
    "The answer is clearly in {component}; apply the fix.",
]

COMPONENTS = [
    "the loop boundary",
    "the comparison operator",
    "the return value",
    "the index calculation",
    "the type conversion",
    "the edge case handler",
    "the recursive base case",
    "the sort order",
    "the string parsing",
    "the accumulator",
]


def generate_examples(n_per_class: int = 500, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    examples: list[dict] = []
    for label, templates in [("uncertain", UNCERTAIN_TEMPLATES), ("confident", CONFIDENT_TEMPLATES)]:
        for i in range(n_per_class):
            component = rng.choice(COMPONENTS)
            template = rng.choice(templates)
            text = template.format(component=component)
            if i % 3 == 0:
                text += f" Context: debugging attempt {i % 5 + 1}."
            examples.append({"label": label, "text": text, "id": f"{label}_{i}"})
    rng.shuffle(examples)
    return examples


def write_examples(path: Path | None = None, n_per_class: int = 500) -> Path:
    path = path or OUT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    examples = generate_examples(n_per_class=n_per_class)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote {len(examples)} steering examples to {path}")
    return path


if __name__ == "__main__":
    write_examples()

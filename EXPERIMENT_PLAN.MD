# Goal

Test:

> Does increasing an "uncertainty" feature after failures improve coding-agent performance?

You want to isolate **adaptive uncertainty** from everything else.

# Phase 1: Build a simple benchmark

Don't start with SWE-bench. It's huge and noisy.

Instead use:

* 20–50 Python bug-fixing tasks
* Each task has:

  * buggy code
  * unit tests
  * expected fix

Good sources:

* [HumanEvalFix Repository](https://github.com/amazon-science/humaneval-fix?utm_source=chatgpt.com)
* [SWE-bench](https://www.swebench.com?utm_source=chatgpt.com) (later)

Start with ~30 tasks.

---

# Phase 2: Create a coding harness

Agent loop:

```python
for step in range(5):
    read_code()
    propose_patch()
    run_tests()

    if tests_pass:
        stop()
```

Keep it intentionally simple.

Record:

* task id
* iteration number
* tests passed
* model response
* final success

---

# Phase 3: Establish baseline

Use a single model.

Examples:

* Qwen 3
* Llama 4
* DeepSeek

Run all tasks.

Measure:

```text
Success Rate
Average Iterations
Token Usage
```

Example:

| Metric         | Baseline |
| -------------- | -------- |
| Success        | 53%      |
| Avg Iterations | 2.7      |

---

# Phase 4: Create an uncertainty intervention

Don't do activation steering yet.

Use prompt steering first.

Baseline prompt:

```text
You are a software engineer.
Fix the bug.
```

Uncertainty prompt:

```text
You are a software engineer.

Assume your first hypothesis may be wrong.

Before proposing a fix:
- identify assumptions
- identify alternative root causes
- verify evidence from failing tests
```

Run benchmark again.

Compare.

---

# Phase 5: Adaptive uncertainty

This is the key experiment.

Initial prompt:

```text
Fix the bug normally.
```

After first failed attempt:

```text
Your previous hypothesis failed.

Increase skepticism.

List 3 possible root causes before editing code.
```

After second failed attempt:

```text
Two attempts have failed.

Strongly question your current explanation.

Generate an entirely different hypothesis.
```

Now compare:

| Condition            |
| -------------------- |
| Baseline             |
| Always uncertain     |
| Adaptive uncertainty |

This alone is publishable-quality evidence if the effect is strong.

---

# Phase 6: Real activation steering

Now move to TransformerLens.

Use a model like:

* Llama 3 8B
* Qwen 7B

Collect data.

## High uncertainty examples

```text
I may be wrong.

Let's inspect evidence.

We should verify assumptions.
```

Generate ~500 examples.

## High confidence examples

```text
This is definitely the issue.

The root cause is obvious.

No further investigation needed.
```

Generate ~500 examples.

---

# Phase 7: Extract steering vector

For a chosen layer:

```python
uncertain_mean = mean(activations_uncertain)
confident_mean = mean(activations_confident)

v = uncertain_mean - confident_mean
```

This is your uncertainty direction.

---

# Phase 8: Inject vector

At inference:

```python
hidden[layer] += alpha * v
```

Try:

```text
alpha = 0
alpha = 0.5
alpha = 1
alpha = 2
```

Measure coding performance.

---

# Phase 9: Adaptive activation steering

This is the novel experiment.

Initially:

```python
alpha = 0
```

After failed test:

```python
alpha = 1
```

After repeated failures:

```python
alpha = 2
```

So the model literally becomes more uncertain as evidence accumulates.

---

# Phase 10: Analyze behavior

The most important metric isn't pass rate.

Track:

### Hypothesis switching

Count:

```text
Attempt 1:
"Bug is in parser"

Attempt 2:
"Bug is in parser"

Attempt 3:
"Bug is in parser"
```

versus

```text
Attempt 1:
"Bug is in parser"

Attempt 2:
"Bug is in serializer"

Attempt 3:
"Bug is in caching layer"
```

A useful uncertainty intervention should increase productive hypothesis changes.

---

# Stronger version (closer to current interpretability research)

Instead of confidence vs uncertainty, train a steering vector on:

* successful debugging trajectories
* failed debugging trajectories

Compute:

[
v = \text{successful-debugger} - \text{failed-debugger}
]

Then inject that vector during coding.

That avoids anthropomorphizing the feature as "uncertainty" and directly tests:
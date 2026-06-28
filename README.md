# Activation Steering Experiment

Tests whether increasing an "uncertainty" feature after failures improves coding-agent performance, comparing prompt steering vs activation steering.

Benchmark: 30 bug-fix tasks from [OpenAI HumanEval](https://github.com/openai/human-eval) with injected mutations. Untrusted model code runs through a vendored HumanEval sandbox (`harness/human_eval/execution.py`). **This is not a full security sandbox** — use Docker/gVisor for production.

**Docs:** [HANDOFF.md](HANDOFF.md) (what was built, platform notes, gotchas) · [EXPERIMENT_PLAN.MD](EXPERIMENT_PLAN.MD) (research design)

---

## Results (prompt steering, phases 3–5)

**Completed:** June 2026 · **Platform:** Windows PC, 8GB VRAM · **Model:** Qwen2.5-Coder-7B-Instruct Q4_K_M · **Benchmark:** 30 HumanEval bug-fix tasks, 5 iterations max per task

Activation steering phases (7–9) were **not run** — see [Conclusion](#conclusion) below.

### Success rates

| Condition | Success | Avg iterations | Avg tokens | N |
|-----------|---------|----------------|------------|---|
| baseline | 63.3% | 3.00 | 53.1 | 30 |
| uncertainty | 70.0% | 2.87 | 53.7 | 30 |
| control | 53.3% | 3.33 | 72.2 | 30 |
| adaptive_prompt | 66.7% | 3.00 | 53.8 | 30 |

### Bootstrap 95% confidence intervals (success rate)

| Condition | Point estimate | 95% CI |
|-----------|----------------|--------|
| baseline | 63.3% | [46.7%, 80.0%] |
| uncertainty | 70.0% | [53.3%, 86.7%] |
| control | 53.3% | [36.7%, 70.0%] |
| adaptive_prompt | 66.7% | [50.0%, 83.3%] |

### Hypothesis switching

| Condition | Mean switches | Mean distinct hypotheses | N |
|-----------|---------------|--------------------------|---|
| baseline | 1.57 | 2.50 | 30 |
| uncertainty | 1.40 | 2.27 | 30 |
| control | 1.53 | 2.23 | 30 |
| adaptive_prompt | 1.40 | 2.37 | 30 |

### Key paired comparison (baseline vs adaptive_prompt)

```
Comparison: baseline vs adaptive_prompt
  baseline: 63.3% [46.7%, 80.0%]
  adaptive_prompt: 66.7% [50.0%, 83.3%]
  McNemar p=1.0000 (b=5, c=4)
```

- **b=5:** tasks baseline failed, adaptive passed  
- **c=4:** tasks adaptive failed, baseline passed  
- Net gain: +1 task for adaptive — not statistically significant

### Task-level patterns

| Pattern | Count |
|---------|-------|
| All four conditions pass | 10/30 |
| All four conditions fail | 2/30 |
| Conditions disagree | 18/30 |
| Baseline vs adaptive differ | 9/30 |

Reproduce analysis: `python scripts/run_phase10.py --conditions baseline,uncertainty,control,adaptive_prompt`

Audit run logs: `python scripts/audit_runs.py`

---

## Conclusion

**Research question:** Does increasing uncertainty — especially *after test failures* — help a coding agent fix bugs?

**Answer from prompt steering:** **No convincing effect** under this setup.

1. **Adaptive prompt ≈ baseline.** Escalating skepticism prompts after failures (adaptive_1, adaptive_2) produced 66.7% vs 63.3% success — a +3.4 pp difference that is **not statistically significant** (McNemar p=1.0). The Phase 5 decision gate: **CAUTION** — small positive effect, not enough to justify full cloud spend on activation steering.

2. **Uncertainty did not beat its control.** Always-on uncertainty (70.0%) matched no special intervention in practice; the length-matched control prompt (53.3%) actually performed **worse**, suggesting prompt wording alone is noisy and can harm performance.

3. **Hypothesis switching did not differentiate conditions.** Mean switches and distinct hypotheses were similar across all four conditions (~1.4–1.6 switches, ~2.2–2.5 distinct hypotheses per task). Adaptive prompting did not meaningfully increase exploration.

4. **The harness works; the intervention doesn't.** After fixing the agent loop (multi-turn history, failure feedback, adaptive prompt escalation), runs show real model outputs, meaningful test errors, and revision on many tasks. The null result reflects the intervention, not broken infrastructure.

**Recommendation:** Treat phases 3–5 as a **completed null study**. Run phase 10 for formal tables (`python scripts/run_phase10.py`). **Skip phases 7–9** (cloud activation steering) unless pursuing activation steering as a separate mechanistic question — the prompt-level evidence provides no prior for adaptive activation helping.

**Limitations:** N=30 tasks, single 7B quantized model, HumanEval mutations (not full SWE-bench), local Q4 vs would-be cloud fp16 for activation phases.

---

## Continuing on another machine

This repo was built on a **dev Mac**; mock runs in `runs/` are not real results. Your **experiment machine is Windows** — that works for local phases. Cloud phases (7–9) should run on a **Linux GPU instance** (RunPod, Lambda, etc.).

| Phase | Run where | OS |
|-------|-----------|-----|
| 3–5 (prompt steering) | Your Windows PC (8GB VRAM) | Windows |
| 6 (steering data) | Windows or cloud | Any |
| 7–9 (activation steering) | Rented cloud GPU | **Linux** |
| 10 (analysis) | Windows | Any |

---

### 1. Get the code

```bash
git clone <your-repo-url> activation-steering-experiment
cd activation-steering-experiment
```

Required data files (included in repo):

- `data/tasks.jsonl` — 30 bug-fix tasks
- `data/steering_examples.jsonl` — 1000 contrast examples
- `data/HumanEval.jsonl.gz` — source benchmark

If `data/tasks.jsonl` is missing:

```powershell
# Windows
python scripts/build_tasks.py
```

```bash
# Linux / macOS
python3 scripts/build_tasks.py
```

---

### 2. Clean dev-machine artifacts

```powershell
# Windows
Remove-Item -Recurse -Force runs -ErrorAction SilentlyContinue
Remove-Item -Force models\cache\*.gguf -ErrorAction SilentlyContinue
```

```bash
# Linux / macOS
rm -rf runs/ models/cache/*.gguf
```

---

### 3. Set up the environment

#### Windows (local phases 3–5)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Optional: GPU offload for llama-cpp (needs CUDA toolkit)
# $env:CMAKE_ARGS="-DLLAMA_CUDA=on"
# pip install llama-cpp-python --force-reinstall --no-cache-dir

python scripts/verify_tasks.py
```

`verify_tasks.py` must print **30/30 tasks valid** before proceeding.

#### Linux cloud GPU (phases 7–9)

SSH into your RunPod/Lambda instance, clone the same repo, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login    # if Qwen model requires auth
python3 scripts/verify_tasks.py
```

You can copy `runs/` from Windows to the cloud machine after phases 3–5, or re-run cloud-only phases there. Phase 7 re-extracts the steering vector on the cloud model regardless.

---

### 4. Run the experiment (in order)

#### Phases 3–5 — on your Windows PC

Model (Qwen2.5-Coder-7B Q4_K_M, ~5.5GB VRAM) downloads to `models/cache/` on first run.

```powershell
.venv\Scripts\activate

python scripts/run_phase3.py              # baseline
python scripts/run_phase4.py              # uncertainty + control
python scripts/run_phase5.py              # adaptive prompt + decision gate
```

Check the Phase 5 **decision gate** output. If adaptive prompt shows no improvement, consider skipping cloud phases ([HANDOFF.md](HANDOFF.md)).

#### Phase 6 — steering data (any machine)

```powershell
python scripts/run_phase6.py
```

On the cloud box before phase 7:

```bash
python3 scripts/run_phase6.py --verify-cloud
```

#### Phases 7–9 — Linux cloud GPU only

```bash
source .venv/bin/activate

python3 scripts/run_phase7.py --backend cloud    # extract vector (~30 min)
python3 scripts/run_phase8.py --backend cloud    # alpha sweep: 0, 0.5, 1, 2
python3 scripts/run_phase9.py --backend cloud    # adaptive activation steering
```

Copy `runs/` back to Windows if you want analysis locally, or run phase 10 on the cloud box.

#### Phase 10 — analysis

```powershell
# Windows
python scripts/run_phase10.py
Get-Content runs\analysis_summary.txt
```

```bash
# Linux / macOS
python3 scripts/run_phase10.py
cat runs/analysis_summary.txt
```

#### Stretch (optional, if Phase 9 shows signal)

```bash
python3 scripts/run_trajectory_steer.py --backend cloud
python3 scripts/run_phase10.py
```

---

### 5. Useful flags

```powershell
# Windows — smoke test one task
python scripts/run_phase3.py --task-id HumanEval/0

# Limit tasks while debugging
python scripts/run_phase3.py --tasks 3

# Pipeline test without GPU (not real results)
$env:USE_MOCK_MODEL=1
python scripts/run_phase3.py --backend mock --tasks 3
```

```bash
# Linux / macOS equivalents
python3 scripts/run_phase3.py --task-id HumanEval/0
export USE_MOCK_MODEL=1
python3 scripts/run_phase3.py --backend mock --tasks 3
```

---

### 6. Where results live

| Output | Location |
|--------|----------|
| Per-task logs | `runs/<condition>/HumanEval_*.jsonl` |
| Steering vector | `runs/vectors/uncertainty_layer16.npy` |
| Final summary | `runs/analysis_summary.json`, `runs/analysis_summary.txt` |

---

### 7. Estimated time and cost

| Step | Wall time (rough) | Cost |
|------|-------------------|------|
| Phases 3–5 (30 tasks × 3 conditions) | 2–6 hours | $0 |
| Phase 7 vector extraction | ~30 min | ~$0.50 GPU |
| Phases 8–9 | 4–8 hours GPU | ~$3–10 |
| Phase 10 | seconds | $0 |

Sandbox subprocess overhead adds significant time on all platforms.

---

## Quick reference setup

```powershell
# Windows
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python scripts/verify_tasks.py
```

```bash
# Linux / macOS
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python3 scripts/verify_tasks.py
```

---

## Project layout

- `data/` — HumanEval source, `tasks.jsonl`, steering examples
- `harness/` — agent loop, secure sandbox, task loader
- `models/` — local GGUF (`llama-cpp-python`) and cloud fp16 (`nnsight`)
- `steering/` — vector extraction and injection
- `prompts/` — baseline, uncertainty, control, adaptive prompts
- `analysis/` — metrics, bootstrap CIs, hypothesis switching
- `scripts/` — phase runners
- `runs/` — per-condition logs (gitignored)

## Key metrics

- Success rate (bootstrap 95% CI)
- Average iterations to pass
- Hypothesis switching (distinct hypotheses per task)
- McNemar paired test across conditions

## Research plan

[EXPERIMENT_PLAN.MD](EXPERIMENT_PLAN.MD)

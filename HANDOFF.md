# Handoff: Activation Steering Experiment

This document describes what was built on the **dev machine (macOS)**, what was **not** run for real, and how to pick up on your **experiment machine**.

**Typical setup:** Windows PC with 8GB VRAM for local phases (3–5) + a **Linux** cloud GPU instance for activation steering (7–9). macOS and Linux also work locally.

See also: [EXPERIMENT_PLAN.MD](EXPERIMENT_PLAN.MD) (research plan) and [README.md](README.md) (step-by-step run instructions).

---

## What this repo does

Tests whether **adaptive uncertainty** improves a coding agent on bug-fix tasks:

1. **Prompt steering** (Phases 3–5): static, always-on, and failure-triggered uncertainty prompts
2. **Activation steering** (Phases 6–9): inject an uncertainty direction in hidden states, including adaptive alpha after test failures
3. **Analysis** (Phase 10): success rate, iterations, hypothesis switching, bootstrap CIs, McNemar test

**Core question:** Does increasing uncertainty *after failures* help the agent revise hypotheses and pass tests?

---

## Platform support

| Phase | Windows (local) | macOS / Linux (local) | Linux cloud GPU |
|-------|-----------------|----------------------|-----------------|
| 3–5 prompt steering | Yes (8GB VRAM) | Yes | Optional |
| 6 steering data | Yes (CPU) | Yes | Yes |
| 7–9 activation steering | Not recommended | Possible if ≥16GB VRAM | **Recommended** |
| 10 analysis | Yes | Yes | Yes |

**Windows notes (implemented):**
- Sandbox uses `multiprocessing` `spawn` + outer `Process.join(timeout=...)` — no `SIGALRM` (Unix-only)
- Activate venv: `.venv\Scripts\activate`
- Run scripts: `python scripts/run_phase3.py` (not `python3`)
- Set env vars: `$env:USE_MOCK_MODEL=1` (PowerShell) or `set USE_MOCK_MODEL=1` (cmd)
- `llama-cpp-python` GPU on Windows requires a CUDA build; CPU-only works but is very slow
- Cloud phases (7–9) should run on a **Linux** RunPod/Lambda instance regardless of local OS

**macOS notes:**
- `reliability_guard` memory limits are skipped on Darwin (`RLIMIT_AS` errors); subprocess isolation still works

---

## What was built (complete)

### Benchmark (Phase 1)

- **Source:** [OpenAI HumanEval](https://github.com/openai/human-eval) (`data/HumanEval.jsonl.gz`)
- **30 bug-fix tasks** in `data/tasks.jsonl`, created by injecting mutations into canonical solutions
- **Validation:** `scripts/build_tasks.py` + `scripts/verify_tasks.py`
- **Security:** Vendored HumanEval sandbox in `harness/human_eval/execution.py` (subprocess + `reliability_guard` + timeout). **Not a full security boundary** — see OpenAI's disclaimer in that file.

### Agent harness (Phase 2)

| File | Purpose |
|------|---------|
| `harness/agent.py` | 5-iteration loop: prompt → patch → sandboxed test → log |
| `harness/test_runner.py` | Wrapper around HumanEval `check_correctness` |
| `harness/tasks.py` | Load tasks from `data/tasks.jsonl` |
| `prompts/*.txt` | baseline, uncertainty, control, adaptive_1, adaptive_2 |

**Structured output:** Each attempt starts with `Hypothesis: <one line>` then a fenced Python function body.

**Logs:** `runs/<condition>/<task_id>.jsonl`

### Models

| File | Backend | When to use |
|------|---------|-------------|
| `models/local.py` | Qwen2.5-Coder-7B-Instruct Q4_K_M via `llama-cpp-python` | Phases 3–5 (8GB VRAM) |
| `models/cloud.py` | Same model fp16 via `nnsight` hooks | Phases 7–9 (Linux cloud ~16GB) |
| Both | Mock models with `USE_MOCK_MODEL=1` | Pipeline testing only |

Local model auto-downloads to `models/cache/` on first run.

### Steering, analysis, scripts

See [README.md](README.md) project layout. All phase scripts accept `--tasks N`, `--task-id HumanEval/0`, `--backend mock|local|cloud`, `--max-iterations 5`.

---

## What was run on the dev machine (NOT real results)

The dev machine ran **`USE_MOCK_MODEL=1` dry-runs** only. These logs are **invalid experiment data**:

- Partial mock runs under `runs/` (some conditions complete, alpha_1 partial, rest unfinished)
- Mock vector in `runs/vectors/` (random hidden states, not a real model)

**Delete before real runs:**

```bash
# Linux / macOS
rm -rf runs/ models/cache/*.gguf
```

```powershell
# Windows
Remove-Item -Recurse -Force runs
Remove-Item -Force models\cache\*.gguf -ErrorAction SilentlyContinue
```

---

## Known issues / gotchas

1. **Windows sandbox:** No `SIGALRM`; timeouts rely on killing the sandbox subprocess. Verified path uses `spawn` multiprocessing.
2. **macOS sandbox:** Memory rlimits skipped on Darwin; subprocess isolation still works.
3. **HumanEval download:** `build_tasks.py` falls back to `curl` if Python SSL fails (curl is on Windows 10+).
4. **Cloud model API:** `models/cloud.py` uses `nnsight` — adjust hook syntax if your library version differs.
5. **Decision gates:**
   - After Phase 5: if adaptive prompt shows no improvement, reconsider cloud spend
   - After Phase 8: if alpha sweep shows no effect on hypothesis switching, try another layer before Phase 9
6. **Cross-half comparison:** Local Q4 vs cloud fp16 is a confound; `alpha_0` on cloud is the apples-to-apples prompt baseline.
7. **Time:** Each iteration spawns a sandbox subprocess (~1–3s). Full runs take hours.

---

## Files to commit vs regenerate

**Commit:**

- Source: `harness/`, `models/`, `steering/`, `analysis/`, `scripts/`, `prompts/`
- Data: `data/tasks.jsonl`, `data/steering_examples.jsonl`, `data/HumanEval.jsonl.gz`
- Docs: `requirements.txt`, `README.md`, `HANDOFF.md`, `EXPERIMENT_PLAN.MD`, `.gitignore`

**Do not commit (gitignored):**

- `runs/`, `models/cache/*.gguf`, `runs/vectors/*.npy`, `.venv/`

---

## Experiment conditions

| Condition | Description |
|-----------|-------------|
| `baseline` | "Fix the bug." |
| `uncertainty` | Always-on skepticism prompt |
| `control` | Length-matched non-uncertainty prompt |
| `adaptive_prompt` | Escalating prompts after 1 and 2 failures |
| `alpha_0` | Cloud fp16 baseline, no steering |
| `alpha_0p5`, `alpha_1`, `alpha_2` | Fixed steering strength |
| `adaptive_activation` | alpha 0 → 1 → 2 after failures |
| `trajectory_steer` | Stretch: success−fail trajectory vector |

---

## Expected hardware and cost

| Phase | Where | Hardware | Est. cost |
|-------|-------|----------|-----------|
| 3–5 | Local (Windows OK) | 8GB VRAM, Q4 7B | $0 |
| 6 | Local or cloud | CPU | $0 |
| 7–9 | **Linux cloud** | L4/A10G fp16 ~16GB | ~$3–10 |
| 10 | Local | CPU | $0 |

---

## Architecture

```
Task (HumanEval bug-fix)
    ↓
Agent loop (harness/agent.py)
    ↓ prompt + optional steering alpha
LocalModel (Q4) or CloudModel (fp16 + nnsight)
    ↓ Hypothesis + patch
check_correctness (subprocess sandbox)
    ↓
runs/<condition>/<task>.jsonl
    ↓
analysis/ → runs/analysis_summary.txt
```

---

## Next steps on your experiment machine

1. Clone/copy repo; delete `runs/` and cached GGUF weights
2. Follow **[Continuing on another machine](README.md#continuing-on-another-machine)** in README.md
3. Run `verify_tasks.py` — must show **30/30 valid** before any phase runs
4. Run phases 3 → 5 locally (Windows), then 7 → 9 on Linux cloud, then 10
5. Respect decision gates after Phase 5 and Phase 8

Built: June 2026. Dev machine: macOS, mock validation only.

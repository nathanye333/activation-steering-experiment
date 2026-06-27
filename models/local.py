"""Local inference via llama-cpp-python (Q4 GGUF, fits 8GB VRAM)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "cache" / "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"
DEFAULT_MODEL_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
DEFAULT_MODEL_FILE = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"


class LocalModel:
    def __init__(
        self,
        model_path: str | Path | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self._llm = None

    def _ensure_model(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path.exists():
            self._download_model()
        from llama_cpp import Llama

        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )

    def _download_model(self) -> None:
        from huggingface_hub import hf_hub_download

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DEFAULT_MODEL_FILE} from {DEFAULT_MODEL_REPO}...")
        downloaded = hf_hub_download(
            repo_id=DEFAULT_MODEL_REPO,
            filename=DEFAULT_MODEL_FILE,
            local_dir=str(self.model_path.parent),
        )
        downloaded_path = Path(downloaded)
        if downloaded_path != self.model_path and downloaded_path.exists():
            downloaded_path.rename(self.model_path)

    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        self._ensure_model()
        assert self._llm is not None
        out = self._llm(
            prompt,
            max_tokens=max_tokens,
            temperature=0.2,
            stop=["```\n\n", "\n\n\n"],
        )
        text = out["choices"][0]["text"]
        if "```python" in prompt and "```" not in text:
            text = text.rstrip() + "\n```"
        return text

    def reset(self) -> None:
        pass


class TaskAwareMockModel:
    """Mock that returns expected fixes for pipeline verification."""

    def __init__(self, tasks_by_prompt: dict[str, str] | None = None) -> None:
        self._calls: dict[str, int] = {}

    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        import re

        from harness.tasks import get_task, load_tasks

        match = re.search(r"# Task ID: (.+)", prompt)
        if match:
            task = get_task(match.group(1).strip())
        else:
            task = load_tasks()[0]

        key = task.id
        self._calls[key] = self._calls.get(key, 0) + 1
        call_num = self._calls[key]
        if call_num == 1:
            body = task.buggy_code
            hyp = "initial guess based on code inspection"
        else:
            body = task.expected_fix
            hyp = f"revised hypothesis after failure {call_num - 1}"
        return f"Hypothesis: {hyp}\n```python\n{body}```"

    def reset(self) -> None:
        pass


def get_model(backend: str = "auto", **kwargs) -> LocalModel | TaskAwareMockModel:
    if backend == "mock":
        return TaskAwareMockModel(**kwargs)
    if backend == "local":
        return LocalModel(**kwargs)
    if os.environ.get("USE_MOCK_MODEL") == "1":
        return TaskAwareMockModel(**kwargs)
    try:
        return LocalModel(**kwargs)
    except Exception:
        print("Warning: falling back to TaskAwareMockModel (set USE_MOCK_MODEL=1 explicitly)")
        return TaskAwareMockModel(**kwargs)

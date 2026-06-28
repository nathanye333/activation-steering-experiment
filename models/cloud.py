"""Cloud fp16 inference with nnsight activation hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_LAYER = 16


class CloudModel:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        layer: int = DEFAULT_LAYER,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = layer
        self.alpha = 0.0
        self.steering_vector: np.ndarray | None = None
        self._model = None
        self._tokenizer = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from nnsight import LanguageModel

        self._model = LanguageModel(self.model_id, device_map=self.device, torch_dtype=torch.float16)
        self._tokenizer = self._model.tokenizer

    def set_steering(self, vector: np.ndarray, alpha: float = 0.0, layer: int | None = None) -> None:
        self.steering_vector = vector.astype(np.float32)
        self.alpha = alpha
        if layer is not None:
            self.layer = layer

    def reset(self) -> None:
        self.alpha = 0.0

    def _get_layer_module(self):
        self._ensure_model()
        assert self._model is not None
        layers = self._model.model.layers
        return layers[self.layer]

    def get_hidden_state(self, text: str) -> np.ndarray:
        self._ensure_model()
        assert self._model is not None and self._tokenizer is not None
        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)
        with self._model.trace(text) as tracer:
            with tracer.invoke(**inputs):
                hidden = self._get_layer_module().output[0][:, -1, :].save()
        return hidden.value.detach().cpu().float().numpy().squeeze()

    def _format_chat(self, prompt: str = "", messages: list[dict[str, str]] | None = None) -> str:
        assert self._tokenizer is not None
        if messages is not None:
            chat_messages = messages
        else:
            marker = "\n\n# Task ID:"
            if marker in prompt:
                system, user = prompt.split(marker, 1)
                chat_messages = [
                    {"role": "system", "content": system.strip()},
                    {"role": "user", "content": ("# Task ID:" + user).strip()},
                ]
            else:
                chat_messages = [{"role": "user", "content": prompt}]
        return self._tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True
        )

    def _decode_new_tokens(self, tokens: torch.Tensor, messages: list[dict[str, str]]) -> str:
        assert self._tokenizer is not None
        chat_prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self._tokenizer(chat_prompt, return_tensors="pt").input_ids
        new_ids = tokens[0, prompt_ids.shape[-1] :]
        return self._tokenizer.decode(new_ids, skip_special_tokens=True)

    def generate(
        self,
        prompt: str = "",
        max_tokens: int = 1024,
        *,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        self._ensure_model()
        assert self._model is not None and self._tokenizer is not None
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        chat_prompt = self._format_chat(messages=messages)

        if self.alpha == 0.0 or self.steering_vector is None:
            with self._model.generate(chat_prompt, max_new_tokens=max_tokens, do_sample=False) as tracer:
                out = self._model.generator.output.save()
            tokens = out.value
            if isinstance(tokens, torch.Tensor):
                return self._decode_new_tokens(tokens, messages)
            return str(tokens)

        vector = torch.tensor(self.steering_vector, device=self.device, dtype=torch.float16)
        layer_mod = self._get_layer_module()

        with self._model.generate(chat_prompt, max_new_tokens=max_tokens, do_sample=False) as tracer:
            layer_mod.output[0][:, -1, :] += self.alpha * vector
            out = self._model.generator.output.save()
        tokens = out.value
        return self._decode_new_tokens(tokens, messages)


class MockCloudModel:
    """Mock cloud model for dry-run without GPU."""

    hidden_dim = 3584

    def __init__(self, **kwargs: Any) -> None:
        self.alpha = 0.0
        self.steering_vector: np.ndarray | None = None
        self.layer = DEFAULT_LAYER
        self._local = None

    def _get_local(self):
        if self._local is None:
            from models.local import TaskAwareMockModel
            self._local = TaskAwareMockModel()
        return self._local

    def set_steering(self, vector: np.ndarray, alpha: float = 0.0, layer: int | None = None) -> None:
        self.steering_vector = vector
        self.alpha = alpha
        if layer is not None:
            self.layer = layer

    def reset(self) -> None:
        self.alpha = 0.0

    def get_hidden_state(self, text: str) -> np.ndarray:
        seed = hash(text) % (2**32)
        rng = np.random.default_rng(seed)
        base = rng.standard_normal(self.hidden_dim).astype(np.float32)
        if "may be wrong" in text.lower() or "uncertain" in text.lower():
            base += 0.5
        if "definitely" in text.lower() or "obvious" in text.lower():
            base -= 0.5
        return base

    def generate(
        self,
        prompt: str = "",
        max_tokens: int = 1024,
        *,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        return self._get_local().generate(prompt, max_tokens, messages=messages)


def get_cloud_model(backend: str = "auto", **kwargs: Any) -> CloudModel | MockCloudModel:
    import os

    if backend == "mock" or os.environ.get("USE_MOCK_MODEL") == "1":
        return MockCloudModel(**kwargs)
    if not torch.cuda.is_available():
        print("Warning: CUDA unavailable, using MockCloudModel")
        return MockCloudModel(**kwargs)
    return CloudModel(**kwargs)

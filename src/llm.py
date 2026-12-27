"""Local LLM client for Ollama (strictly local inference, no cloud APIs)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List

import requests

from config import (
    DEFAULT_LLM_MODEL,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    SYSTEM_PROMPT,
)


@dataclass
class LLMStatus:
    """Health status of the local Ollama server and target model."""

    server_running: bool
    model_available: bool
    selected_model: str
    installed_models: List[str]
    error: str = ""


class OllamaClient:
    """Minimal HTTP client wrapping Ollama's local /api/tags and /api/generate."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        num_ctx: int = LLM_NUM_CTX,
        timeout: int = LLM_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout

    def check_status(self) -> LLMStatus:
        """Check if Ollama is reachable and whether the requested model is pulled."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            available = any(
                name == self.model or name.startswith(f"{self.model}:")
                for name in models
            )
            return LLMStatus(
                server_running=True,
                model_available=available,
                selected_model=self.model,
                installed_models=models,
            )
        except Exception as exc:
            return LLMStatus(
                server_running=False,
                model_available=False,
                selected_model=self.model,
                installed_models=[],
                error=str(exc),
            )

    def warmup(self) -> float:
        """Load the model into memory and return warm-up duration in seconds."""
        start = time.perf_counter()
        self.generate(prompt="Reply with OK.", system_prompt="Reply briefly.")
        return time.perf_counter() - start

    def generate(
        self,
        prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> Dict[str, Any]:
        """Run a single local completion request via Ollama."""
        payload = {
            "model": self.model,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        start = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        elapsed = time.perf_counter() - start
        body = resp.json()
        return {
            "response": body.get("response", "").strip(),
            "elapsed_seconds": elapsed,
            "eval_count": body.get("eval_count", 0),
        }

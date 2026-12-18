"""HTTP client for a locally running Ollama server."""

import json
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import requests


DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3:latest"


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(RuntimeError):
    """Raised when a request to Ollama exceeds its timeout."""


class OllamaAPIError(RuntimeError):
    """Raised when Ollama reports an error in a streaming response."""


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float = 0.7
    context_length: int = 2048
    max_tokens: int = 128
    top_k: Optional[int] = None
    top_p: Optional[float] = None

    def to_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self.context_length,
            "num_predict": self.max_tokens,
        }
        if self.top_k is not None:
            options["top_k"] = self.top_k
        if self.top_p is not None:
            options["top_p"] = self.top_p
        return options


class OllamaClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 180,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                timeout=self.timeout,
                **kwargs,
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Start it in a separate terminal with `ollama serve`."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"Ollama did not respond within {self.timeout} seconds."
            ) from exc

        response.raise_for_status()
        return response

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/tags").json()
        return payload["models"]

    def list_running_models(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/ps").json()
        return payload["models"]

    def has_model(self, model: str) -> bool:
        return any(item.get("name") == model for item in self.list_models())

    def generate(
        self,
        prompt: str,
        model: str = DEFAULT_MODEL,
        settings: GenerationSettings = GenerationSettings(),
    ) -> dict[str, Any]:
        response = self._request(
            "POST",
            "/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": settings.to_options(),
            },
        )
        return response.json()

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_MODEL,
        settings: GenerationSettings = GenerationSettings(),
    ) -> dict[str, Any]:
        response = self._request(
            "POST",
            "/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": settings.to_options(),
            },
        )
        return response.json()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_MODEL,
        settings: GenerationSettings = GenerationSettings(),
    ) -> Iterator[dict[str, Any]]:
        response = self._request(
            "POST",
            "/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": settings.to_options(),
            },
            stream=True,
        )
        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                item = json.loads(line)
                if "error" in item:
                    raise OllamaAPIError(item["error"])
                yield item
        finally:
            response.close()

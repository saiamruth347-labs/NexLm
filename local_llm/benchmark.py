"""Run one real Ollama request and save the server-reported measurements."""

import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Optional

import psutil

from local_llm.client import DEFAULT_MODEL, GenerationSettings, OllamaClient


def nanoseconds_to_seconds(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return value / 1_000_000_000


def _rate(count: Optional[int], duration_ns: Optional[int]) -> Optional[float]:
    if count is None or duration_ns in (None, 0):
        return None
    return count / nanoseconds_to_seconds(duration_ns)


def run_benchmark(
    prompt: str = "Explain what a neural network is in one sentence.",
    client: Optional[OllamaClient] = None,
    output_path: Path = Path("results/benchmark.json"),
) -> dict[str, Any]:
    client = client or OllamaClient()
    available_ram_before = psutil.virtual_memory().available
    cpu_samples: list[float] = []
    stop_sampling = threading.Event()

    def sample_cpu() -> None:
        while not stop_sampling.is_set():
            cpu_samples.append(psutil.cpu_percent(interval=0.5))

    cpu_monitor = threading.Thread(target=sample_cpu, daemon=True)
    cpu_monitor.start()
    started = time.perf_counter()
    try:
        result = client.generate(
            prompt,
            model=DEFAULT_MODEL,
            settings=GenerationSettings(),
        )
        request_duration = time.perf_counter() - started
    finally:
        stop_sampling.set()
        cpu_monitor.join()

    prompt_tokens = result.get("prompt_eval_count")
    generated_tokens = result.get("eval_count")
    prompt_duration_ns = result.get("prompt_eval_duration")
    generation_duration_ns = result.get("eval_duration")

    metrics = {
        "model": result.get("model", DEFAULT_MODEL),
        "prompt": prompt,
        "response": result["response"],
        "request_duration_seconds": request_duration,
        "load_duration_seconds": nanoseconds_to_seconds(
            result.get("load_duration")
        ),
        "prompt_token_count": prompt_tokens,
        "generated_token_count": generated_tokens,
        "prompt_processing_tokens_per_second": _rate(
            prompt_tokens, prompt_duration_ns
        ),
        "generation_tokens_per_second": _rate(
            generated_tokens, generation_duration_ns
        ),
        "generation_duration_seconds": nanoseconds_to_seconds(
            generation_duration_ns
        ),
        "system_cpu_percent_avg_during_request": (
            statistics.mean(cpu_samples) if cpu_samples else None
        ),
        "system_cpu_percent_peak_during_request": (
            max(cpu_samples) if cpu_samples else None
        ),
        "available_ram_before_bytes": available_ram_before,
        "available_ram_after_bytes": psutil.virtual_memory().available,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2))

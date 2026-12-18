"""Report the local Python, hardware, and Ollama environment."""

import sys

import psutil
import requests

from local_llm.client import (
    DEFAULT_MODEL,
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
)


def main() -> int:
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    print("NexLM environment check")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical")
    print(f"RAM: {memory.total / (1024 ** 3):.1f} GB total, {memory.available / (1024 ** 3):.1f} GB available")
    print(f"Disk: {disk.free / (1024 ** 3):.1f} GB free on current drive")

    try:
        models = OllamaClient().list_models()
    except (
        OllamaAPIError,
        OllamaConnectionError,
        OllamaTimeoutError,
        requests.HTTPError,
    ) as exc:
        print(f"Ollama: UNAVAILABLE ({exc})")
        return 1

    names = [item["name"] for item in models]
    print(f"Ollama: CONNECTED ({len(names)} model(s) installed)")
    for name in names:
        print(f"  - {name}")
    if DEFAULT_MODEL not in names:
        print(f"Required model {DEFAULT_MODEL!r} is not installed.")
        return 1
    print(f"Required model: {DEFAULT_MODEL} is available")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

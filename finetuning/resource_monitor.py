"""Low-overhead process and system resource sampling."""

import statistics
import threading
from typing import Optional

import psutil


def memory_snapshot() -> dict[str, float]:
    return {
        "available_ram_gb": psutil.virtual_memory().available / (1024**3),
        "process_rss_gb": psutil.Process().memory_info().rss / (1024**3),
    }


class ResourceMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.cpu_samples: list[float] = []
        self.available_samples: list[int] = []
        self.rss_samples: list[int] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.started = False

    def _record_memory(self) -> None:
        self.available_samples.append(psutil.virtual_memory().available)
        self.rss_samples.append(self.process.memory_info().rss)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            self.cpu_samples.append(psutil.cpu_percent(interval=0.5))
            self._record_memory()

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Resource monitor can only be started once.")
        psutil.cpu_percent(interval=None)
        self._record_memory()
        self.started = True
        self.thread.start()

    def available_ram_gb(self) -> float:
        return psutil.virtual_memory().available / (1024**3)

    def stop(self) -> dict[str, Optional[float]]:
        if self.started and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join()
        self._record_memory()
        return {
            "system_cpu_avg_percent": (
                statistics.mean(self.cpu_samples) if self.cpu_samples else None
            ),
            "system_cpu_peak_percent": (
                max(self.cpu_samples) if self.cpu_samples else None
            ),
            "process_peak_rss_gb": max(self.rss_samples) / (1024**3),
            "system_available_ram_min_gb": min(self.available_samples) / (1024**3),
        }

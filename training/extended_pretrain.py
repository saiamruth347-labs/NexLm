"""Reproducible, resource-monitored TinyGPT training with resumable checkpoints."""

import argparse
import json
import math
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib
import psutil
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model.config import GPTConfig
from model.gpt import GPT
from tokenizer.character_tokenizer import CharacterTokenizer
from training.prepare_dataset import make_windows, split_text
from training.pretrain import _batch


FIXED_PROMPTS = (
    "Learning about language models begins",
    "A neural network learns by",
)


class ResourceMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.cpu_samples: list[float] = []
        self.available_samples: list[int] = []
        self.rss_samples: list[int] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _record_memory(self) -> None:
        self.available_samples.append(psutil.virtual_memory().available)
        self.rss_samples.append(self.process.memory_info().rss)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            self.cpu_samples.append(psutil.cpu_percent(interval=0.5))
            self._record_memory()

    def start(self) -> None:
        psutil.cpu_percent(interval=None)
        self._record_memory()
        self.thread.start()

    def stop(self) -> dict[str, Optional[float]]:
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
            "process_peak_rss_mb": max(self.rss_samples) / (1024**2),
            "system_available_ram_min_mb": min(self.available_samples) / (1024**2),
        }


def _validation_loss(model: GPT, token_ids: torch.Tensor) -> float:
    dataset = make_windows(
        token_ids.tolist(),
        context_length=model.config.context_length,
        stride=model.config.context_length,
    )
    model.eval()
    losses = []
    with torch.no_grad():
        for inputs, targets in DataLoader(dataset, batch_size=32):
            _, loss = model(inputs, targets)
            losses.append(loss.item())
    model.train()
    return statistics.mean(losses)


def _generate_samples(
    model: GPT,
    tokenizer: CharacterTokenizer,
    prompts: tuple[str, ...] = FIXED_PROMPTS,
) -> list[dict[str, Any]]:
    was_training = model.training
    model.eval()
    samples = []
    for prompt in prompts:
        encoded = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        started = time.perf_counter()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            generated = model.generate(
                encoded,
                max_new_tokens=48,
                temperature=0.8,
                top_k=20,
            )
        elapsed = time.perf_counter() - started
        samples.append(
            {
                "prompt": prompt,
                "text": tokenizer.decode(generated[0].tolist()),
                "generated_tokens": generated.size(1) - encoded.size(1),
                "elapsed_seconds": elapsed,
                "tokens_per_second": (
                    (generated.size(1) - encoded.size(1)) / elapsed
                    if elapsed
                    else None
                ),
                "temperature": 0.8,
                "top_k": 20,
                "seed": 1234,
            }
        )
    if was_training:
        model.train()
    return samples


def _save_losses(
    output_dir: Path,
    training_losses: list[float],
    validation_steps: list[int],
    validation_losses: list[float],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "training_loss.png"
    plt.figure()
    plt.plot(range(1, len(training_losses) + 1), training_losses)
    plt.xlabel("Training step")
    plt.ylabel("Training cross-entropy loss")
    plt.tight_layout()
    plt.savefig(train_path)
    plt.close()

    validation_path = output_dir / "validation_loss.png"
    plt.figure()
    plt.plot(validation_steps, validation_losses, marker="o")
    plt.xlabel("Training step")
    plt.ylabel("Validation cross-entropy loss")
    plt.tight_layout()
    plt.savefig(validation_path)
    plt.close()
    return train_path, validation_path


def run_extended_training(
    total_steps: int,
    output_dir: Path = Path("checkpoints/tinygpt-extended"),
    results_dir: Path = Path("results/tinygpt-extended"),
    corpus_path: Path = Path("data/corpus.txt"),
    resume_from: Optional[Path] = None,
) -> dict[str, Any]:
    if total_steps < 1:
        raise ValueError("total_steps must be positive.")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    monitor = ResourceMonitor()
    monitor.start()
    started = time.perf_counter()

    text = corpus_path.read_text(encoding="utf-8")
    train_text, validation_text = split_text(text)
    template = torch.load(
        Path("checkpoints/tinygpt-smoke/model.pt"),
        map_location="cpu",
        weights_only=True,
    )
    config = GPTConfig(**template["config"])
    tokenizer = CharacterTokenizer(vocabulary=template["vocabulary"])
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    validation_ids = torch.tensor(
        tokenizer.encode(validation_text), dtype=torch.long
    )

    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    training_losses: list[float] = []
    validation_steps: list[int] = []
    validation_losses: list[float] = []
    start_step = 0
    prior_elapsed_seconds = 0.0
    prior_resource_usage: dict[str, Optional[float]] = {}

    if resume_from is not None:
        checkpoint = torch.load(
            resume_from,
            map_location="cpu",
            weights_only=True,
        )
        if "optimizer_state" not in checkpoint or "rng_state" not in checkpoint:
            raise ValueError(
                "This checkpoint cannot resume an exact training run; "
                "start a new run instead."
            )
        if checkpoint["config"] != template["config"]:
            raise ValueError("Resume checkpoint configuration does not match.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        training_losses = checkpoint["training_losses"]
        validation_steps = checkpoint["validation_steps"]
        validation_losses = checkpoint["validation_losses"]
        start_step = checkpoint["completed_steps"]
        prior_elapsed_seconds = checkpoint.get("cumulative_elapsed_seconds", 0.0)
        prior_resource_usage = checkpoint.get("cumulative_resource_usage", {})
        if not prior_elapsed_seconds:
            previous_metrics_path = results_dir / f"step-{start_step}.json"
            if previous_metrics_path.is_file():
                previous_metrics = json.loads(
                    previous_metrics_path.read_text(encoding="utf-8")
                )
                prior_elapsed_seconds = previous_metrics.get(
                    "cumulative_elapsed_seconds",
                    previous_metrics.get("elapsed_seconds", 0.0),
                )
                prior_resource_usage = previous_metrics.get(
                    "cumulative_resource_usage",
                    {
                        key: previous_metrics[key]
                        for key in (
                            "system_cpu_avg_percent",
                            "system_cpu_peak_percent",
                            "process_peak_rss_mb",
                            "system_available_ram_min_mb",
                        )
                        if key in previous_metrics
                    },
                )
        torch.set_rng_state(checkpoint["rng_state"])
        if total_steps <= start_step:
            raise ValueError("total_steps must exceed the checkpoint step.")

    model.train()
    batch_size = 2
    for step in range(start_step, total_steps):
        inputs, targets = _batch(
            train_ids, batch_size, config.context_length
        )
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        training_losses.append(loss.item())

        completed = step + 1
        if completed % 20 == 0 or completed == total_steps:
            validation_loss = _validation_loss(model, validation_ids)
            validation_steps.append(completed)
            validation_losses.append(validation_loss)
            print(
                f"Step {completed}/{total_steps}: "
                f"train_loss={loss.item():.4f}, validation_loss={validation_loss:.4f}"
            )

    validation_loss = _validation_loss(model, validation_ids)
    if not validation_steps or validation_steps[-1] != total_steps:
        validation_steps.append(total_steps)
        validation_losses.append(validation_loss)

    samples = _generate_samples(model, tokenizer)
    memory = monitor.stop()
    segment_elapsed = time.perf_counter() - started
    cumulative_elapsed = prior_elapsed_seconds + segment_elapsed
    if prior_resource_usage:
        previous_elapsed = max(prior_elapsed_seconds, 0.0)
        total_elapsed = previous_elapsed + segment_elapsed
        cumulative_resource_usage = {
            "system_cpu_avg_percent": (
                (
                    prior_resource_usage["system_cpu_avg_percent"] * previous_elapsed
                    + memory["system_cpu_avg_percent"] * segment_elapsed
                )
                / total_elapsed
                if total_elapsed
                and prior_resource_usage.get("system_cpu_avg_percent") is not None
                and memory.get("system_cpu_avg_percent") is not None
                else memory["system_cpu_avg_percent"]
            ),
            "system_cpu_peak_percent": max(
                prior_resource_usage.get("system_cpu_peak_percent") or 0.0,
                memory.get("system_cpu_peak_percent") or 0.0,
            ),
            "process_peak_rss_mb": max(
                prior_resource_usage.get("process_peak_rss_mb") or 0.0,
                memory["process_peak_rss_mb"],
            ),
            "system_available_ram_min_mb": min(
                prior_resource_usage.get("system_available_ram_min_mb")
                or memory["system_available_ram_min_mb"],
                memory["system_available_ram_min_mb"],
            ),
        }
    else:
        cumulative_resource_usage = memory
    output_dir.mkdir(parents=True, exist_ok=True)
    milestone_results_dir = results_dir / f"step-{total_steps}"
    checkpoint_path = output_dir / f"step-{total_steps}.pt"
    checkpoint_payload = {
        "config": template["config"],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "vocabulary": tokenizer.vocabulary,
        "completed_steps": total_steps,
        "training_losses": training_losses,
        "validation_steps": validation_steps,
        "validation_losses": validation_losses,
        "rng_state": torch.get_rng_state(),
        "seed": 42,
        "learning_rate": 0.0003,
        "cumulative_elapsed_seconds": cumulative_elapsed,
        "cumulative_resource_usage": cumulative_resource_usage,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    tokenizer.save(output_dir / "tokenizer.json")
    train_plot, validation_plot = _save_losses(
        milestone_results_dir,
        training_losses,
        validation_steps,
        validation_losses,
    )
    summary = {
        "model": "TinyGPT",
        "parameters": model.parameter_count(),
        "vocabulary_size": config.vocab_size,
        "completed_steps": total_steps,
        "training_loss": training_losses[-1],
        "validation_loss": validation_loss,
        "perplexity": math.exp(validation_loss),
        "elapsed_seconds": cumulative_elapsed,
        "segment_elapsed_seconds": segment_elapsed,
        "training_started_from_step": start_step,
        "checkpoint": str(checkpoint_path),
        "training_loss_graph": str(train_plot),
        "validation_loss_graph": str(validation_plot),
        "samples": samples,
        **cumulative_resource_usage,
        "segment_resource_usage": memory,
        "cumulative_resource_usage": cumulative_resource_usage,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"step-{total_steps}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/tinygpt-extended"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/tinygpt-extended"),
    )
    args = parser.parse_args()
    summary = run_extended_training(
        total_steps=args.steps,
        resume_from=args.resume,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Train, save, reload, and sample from a small character-level GPT."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import torch
from torch.nn import functional as functional
from tqdm import trange

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model.config import GPTConfig
from model.gpt import GPT
from tokenizer.character_tokenizer import CharacterTokenizer
from training.prepare_dataset import split_text


def _batch(token_ids: torch.Tensor, batch_size: int, context_length: int):
    max_start = token_ids.numel() - context_length - 1
    if max_start < 0:
        raise ValueError("Each text partition must exceed the context length.")
    starts = torch.randint(max_start + 1, (batch_size,))
    inputs = torch.stack(
        [token_ids[start : start + context_length] for start in starts]
    )
    targets = torch.stack(
        [token_ids[start + 1 : start + context_length + 1] for start in starts]
    )
    return inputs, targets


def _evaluate(
    model: GPT,
    token_ids: torch.Tensor,
    batch_size: int,
    context_length: int,
) -> float:
    model.eval()
    with torch.no_grad():
        inputs, targets = _batch(token_ids, batch_size, context_length)
        _, loss = model(inputs, targets)
    model.train()
    return loss.item()


def run_training(
    steps: int = 20,
    smoke_test: bool = True,
    corpus_path: Path = Path("data/corpus.txt"),
    checkpoint_root: Path = Path("checkpoints"),
    results_dir: Path = Path("results"),
) -> dict[str, Any]:
    if steps < 1:
        raise ValueError("steps must be positive.")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    text = corpus_path.read_text(encoding="utf-8")
    train_text, validation_text = split_text(text)
    tokenizer = CharacterTokenizer(text)
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    validation_ids = torch.tensor(
        tokenizer.encode(validation_text), dtype=torch.long
    )
    if smoke_test:
        config = GPTConfig(
            vocab_size=tokenizer.vocabulary_size,
            context_length=32,
            embedding_dim=64,
            num_heads=4,
            num_layers=2,
            dropout=0.1,
        )
        batch_size = 2
    else:
        config = GPTConfig(
            vocab_size=tokenizer.vocabulary_size,
            context_length=128,
            embedding_dim=128,
            num_heads=4,
            num_layers=4,
            feedforward_dim=512,
            dropout=0.1,
        )
        batch_size = 4

    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    losses: list[float] = []
    report_every = max(1, steps // 5)
    model.train()
    for step in trange(steps, desc="TinyGPT CPU training"):
        inputs, targets = _batch(train_ids, batch_size, config.context_length)
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % report_every == 0 or step + 1 == steps:
            validation_loss = _evaluate(
                model, validation_ids, batch_size, config.context_length
            )
            print(
                f"Step {step + 1}/{steps}: train_loss={loss.item():.4f}, "
                f"validation_loss={validation_loss:.4f}"
            )

    run_name = "tinygpt-smoke" if smoke_test else "tinygpt"
    run_dir = checkpoint_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "model.pt"
    checkpoint = {
        "config": asdict(config),
        "model_state": model.state_dict(),
        "vocabulary": tokenizer.vocabulary,
        "steps": steps,
        "train_loss": losses[-1],
        "validation_loss": validation_loss,
    }
    torch.save(checkpoint, checkpoint_path)
    tokenizer.save(run_dir / "tokenizer.json")
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2),
        encoding="utf-8",
    )

    reloaded_checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    reloaded_model = GPT(GPTConfig(**reloaded_checkpoint["config"]))
    reloaded_model.load_state_dict(reloaded_checkpoint["model_state"])
    reloaded_model.eval()
    start = torch.tensor([tokenizer.encode(train_text[:1])], dtype=torch.long)
    sample_ids = reloaded_model.generate(
        start,
        max_new_tokens=24,
        temperature=0.8,
        top_k=20,
    )[0].tolist()
    sample = tokenizer.decode(sample_ids)

    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / f"{run_name}_loss.png"
    plt.plot(losses)
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    summary = {
        "steps": steps,
        "parameters": model.parameter_count(),
        "train_loss": losses[-1],
        "validation_loss": validation_loss,
        "perplexity": math.exp(validation_loss),
        "checkpoint": str(checkpoint_path),
        "loss_plot": str(plot_path),
        "sample": sample,
    }
    print("Checkpoint reload: SUCCESS")
    print(f"Generated sample: {sample!r}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.txt"))
    args = parser.parse_args()
    steps = 20 if args.smoke_test else args.steps
    summary = run_training(steps=steps, smoke_test=args.smoke_test, corpus_path=args.corpus)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

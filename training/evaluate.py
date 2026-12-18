"""Evaluate a checkpoint on the validation partition of the local corpus."""

import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.config import GPTConfig
from model.gpt import GPT
from tokenizer.character_tokenizer import CharacterTokenizer
from training.prepare_dataset import make_windows, split_text


def evaluate_checkpoint(
    checkpoint_path: Path,
    corpus_path: Path = Path("data/corpus.txt"),
) -> dict[str, float]:
    torch.set_num_threads(4)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    tokenizer = CharacterTokenizer(vocabulary=checkpoint["vocabulary"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    text = corpus_path.read_text(encoding="utf-8")
    _, validation_text = split_text(text)
    dataset = make_windows(tokenizer.encode(validation_text), config.context_length)
    losses = []
    with torch.no_grad():
        for inputs, targets in DataLoader(dataset, batch_size=32):
            _, loss = model(inputs, targets)
            losses.append(loss.item())
    mean_loss = sum(losses) / len(losses)
    return {"validation_loss": mean_loss, "perplexity": math.exp(mean_loss)}


def main() -> None:
    checkpoint_path = Path("checkpoints/tinygpt-smoke/model.pt")
    result = evaluate_checkpoint(checkpoint_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

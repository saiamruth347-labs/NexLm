"""Split text first, then create next-token windows without crossing partitions."""

from typing import Sequence

import torch
from torch.utils.data import TensorDataset

from tokenizer.character_tokenizer import CharacterTokenizer


def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if len(text) < 2:
        raise ValueError("Text must contain at least two characters.")
    split_at = int(len(text) * (1.0 - validation_fraction))
    split_at = min(max(split_at, 1), len(text) - 1)
    return text[:split_at], text[split_at:]


def make_windows(
    token_ids: Sequence[int],
    context_length: int,
    stride: int = 1,
) -> TensorDataset:
    if context_length < 1 or stride < 1:
        raise ValueError("context_length and stride must be positive.")
    if len(token_ids) <= context_length:
        raise ValueError("Partition needs at least context_length + 1 tokens.")
    starts = range(0, len(token_ids) - context_length, stride)
    inputs = [token_ids[start : start + context_length] for start in starts]
    targets = [
        token_ids[start + 1 : start + context_length + 1] for start in starts
    ]
    return TensorDataset(
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def prepare_splits(
    text: str,
    tokenizer: CharacterTokenizer,
    context_length: int,
    validation_fraction: float = 0.1,
    stride: int = 1,
) -> tuple[TensorDataset, TensorDataset]:
    train_text, validation_text = split_text(text, validation_fraction)
    train_ids = tokenizer.encode(train_text)
    validation_ids = tokenizer.encode(validation_text)
    return (
        make_windows(train_ids, context_length, stride),
        make_windows(validation_ids, context_length, stride),
    )

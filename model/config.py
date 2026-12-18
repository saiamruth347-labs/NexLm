from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 32
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: Optional[int] = None
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if self.context_length < 1:
            raise ValueError("context_length must be positive.")
        if self.embedding_dim < 1 or self.num_heads < 1:
            raise ValueError("embedding_dim and num_heads must be positive.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive.")
        if self.feedforward_dim is not None and self.feedforward_dim < 1:
            raise ValueError("feedforward_dim must be positive when provided.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

    @property
    def resolved_feedforward_dim(self) -> int:
        return self.feedforward_dim or 4 * self.embedding_dim

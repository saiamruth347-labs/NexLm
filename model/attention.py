import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embedding_dim = inputs.shape
        if sequence_length > self.causal_mask.size(0):
            raise ValueError("Input sequence exceeds the configured context length.")

        def split_heads(projection: nn.Linear) -> torch.Tensor:
            projected = projection(inputs)
            projected = projected.view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            )
            return projected.transpose(1, 2)

        query = split_heads(self.query)
        key = split_heads(self.key)
        value = split_heads(self.value)
        scores = query @ key.transpose(-2, -1) / (self.head_dim ** 0.5)
        mask = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = self.attention_dropout(torch.softmax(scores, dim=-1))
        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size, sequence_length, embedding_dim)
        return self.output_dropout(self.output(attended))

import torch
from torch import nn

from model.attention import MultiHeadSelfAttention
from model.config import GPTConfig
from model.feedforward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = MultiHeadSelfAttention(
            config.embedding_dim,
            config.num_heads,
            config.context_length,
            config.dropout,
        )
        self.feedforward_norm = nn.LayerNorm(config.embedding_dim)
        self.feedforward = FeedForward(
            config.embedding_dim,
            config.resolved_feedforward_dim,
            config.dropout,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs))
        return inputs + self.feedforward(self.feedforward_norm(inputs))

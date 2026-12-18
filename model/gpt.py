from typing import Optional

import torch
from torch import nn
from torch.nn import functional as functional

from model.config import GPTConfig
from model.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(
            config.context_length, config.embedding_dim
        )
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.num_layers))
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.language_head = nn.Linear(
            config.embedding_dim, config.vocab_size, bias=False
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence).")
        batch_size, sequence_length = token_ids.shape
        if sequence_length > self.config.context_length:
            raise ValueError("Input sequence exceeds the configured context length.")

        positions = torch.arange(sequence_length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.final_norm(self.blocks(hidden))
        logits = self.language_head(hidden)

        loss = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError("targets must have the same shape as token_ids.")
            loss = functional.cross_entropy(
                logits.reshape(batch_size * sequence_length, -1),
                targets.reshape(batch_size * sequence_length),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive when provided.")

        generated = token_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.context_length :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                count = min(top_k, next_logits.size(-1))
                top_values, top_indices = torch.topk(
                    next_logits, count, dim=-1
                )
                filtered_logits = torch.full_like(next_logits, float("-inf"))
                next_logits = filtered_logits.scatter(1, top_indices, top_values)
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_token), dim=1)
        return generated

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

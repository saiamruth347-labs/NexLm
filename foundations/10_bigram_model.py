from pathlib import Path

import torch
from torch import nn


class BigramLanguageModel(nn.Module):
    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.next_token = nn.Embedding(vocabulary_size, vocabulary_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.next_token(token_ids)


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(4)
    text = Path("data/corpus.txt").read_text(encoding="utf-8")
    vocabulary = sorted(set(text))
    token_to_id = {character: index for index, character in enumerate(vocabulary)}
    token_ids = torch.tensor(
        [token_to_id[character] for character in text],
        dtype=torch.long,
    )
    inputs, targets = token_ids[:-1], token_ids[1:]
    model = BigramLanguageModel(len(vocabulary))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

    for _ in range(100):
        loss = nn.functional.cross_entropy(model(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Next-character training loss: {loss.item():.4f}")
    start = token_ids[:1].unsqueeze(0)
    generated = []
    with torch.no_grad():
        for _ in range(80):
            logits = model(start[:, -1])
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            start = torch.cat((start, next_id), dim=1)
            generated.append(next_id.item())
    print("Sample continuation:", "".join(vocabulary[index] for index in generated))


if __name__ == "__main__":
    main()

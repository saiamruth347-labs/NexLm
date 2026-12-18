import torch
from torch import nn


def main() -> None:
    vocabulary = {"cat": 0, "sat": 1, "mat": 2}
    embedding = nn.Embedding(num_embeddings=len(vocabulary), embedding_dim=4)
    token_ids = torch.tensor([vocabulary["cat"], vocabulary["sat"]])
    vectors = embedding(token_ids)
    print("Token IDs:", token_ids.tolist())
    print("Embedding shape:", tuple(vectors.shape))
    print("Token vectors:\n", vectors.detach())


if __name__ == "__main__":
    main()
